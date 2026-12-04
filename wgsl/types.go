package wgsl

import (
	"fmt"
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/ir"
)

// vecOf maps a matrix with one row or one column, which WGSL has no type for, to the vector or scalar
// that stands for it (as the SPIR-V back end does); every other type maps to itself.
func (e *emitter) vecOf(t *ir.Type) *ir.Type {
	if t.Kind != ir.KMatrix {
		return t
	}
	switch {
	case t.Rows == 1 && t.Cols == 1:
		return t.Elem
	case t.Rows == 1:
		return e.ts.Vector(t.Elem, t.Cols)
	case t.Cols == 1:
		return e.ts.Vector(t.Elem, t.Rows)
	}
	return t
}

func spaceName(s ir.Space) string {
	switch s {
	case ir.SpaceFunction:
		return "function"
	case ir.SpacePrivate:
		return "private"
	case ir.SpaceWorkgroup:
		return "workgroup"
	case ir.SpaceStorage:
		return "storage"
	}
	return "function"
}

// tname returns the WGSL spelling of a type as it appears in registers, function-scope, private and
// workgroup memory. Laid-out types are written by their plain twin; buffer memory has no WGSL type
// (it is raw words, see buf.go).
func (e *emitter) tname(t *ir.Type) string {
	t = e.vecOf(t)
	if s, ok := e.tnames[t]; ok {
		return s
	}
	var s string
	switch t.Kind {
	case ir.KBool:
		s = "bool"
	case ir.KInt:
		switch {
		case t.Width == 32 && t.Signed:
			s = "i32"
		case t.Width == 32:
			s = "u32"
		default:
			s = "u" + strconv.Itoa(t.Width) // refused before emission; keeps the text well-formed
		}
	case ir.KFloat:
		switch {
		case t.Width == 32:
			s = "f32"
		case t.Width == 16 && !t.BF16:
			s = "f16"
			e.f16 = true
		default:
			s = "f" + strconv.Itoa(t.Width)
		}
	case ir.KVector:
		s = "vec" + strconv.Itoa(t.N) + "<" + e.tname(t.Elem) + ">"
	case ir.KMatrix:
		s = "mat" + strconv.Itoa(t.Rows) + "x" + strconv.Itoa(t.Cols) + "<" + e.tname(t.Elem) + ">"
	case ir.KArray:
		if t.N == 0 {
			s = "array<" + e.tname(t.Elem.Plain()) + ">"
		} else {
			s = "array<" + e.tname(t.Elem.Plain()) + ", " + strconv.Itoa(t.N) + ">"
		}
	case ir.KStruct:
		s = e.structName(t.Plain())
	case ir.KPointer:
		if k := t.Elem.Kind; k == ir.KImage || k == ir.KSampler {
			s = e.handleType(t.Elem, false, accessNone)
		} else {
			s = "ptr<" + spaceName(t.Space) + ", " + e.tname(t.Elem.Plain()) + ">"
		}
	case ir.KImage, ir.KSampler:
		s = e.handleType(t, false, accessNone)
	default:
		s = "void"
	}
	// types with a laid-out twin are cached under the twin that was asked for
	e.tnames[t] = s
	return s
}

// structName declares a plain struct type on first use and returns its name.
func (e *emitter) structName(t *ir.Type) string {
	if n, ok := e.snames[t]; ok {
		return n
	}
	var name string
	if e.opt.DropNames || t.Name == "" {
		name = e.names.fresh("S" + strconv.Itoa(e.structSeq))
	} else {
		name = e.names.unique(t.Name)
	}
	e.structSeq++
	e.snames[t] = name
	mn := newNamer()
	var names []string
	var lines []string
	for i, f := range t.Fields {
		var n string
		if e.opt.DropNames || f.Name == "" {
			n = mn.fresh("m" + strconv.Itoa(i))
		} else {
			n = mn.unique(f.Name)
		}
		names = append(names, n)
		lines = append(lines, "  "+n+": "+e.tname(f.Type.Plain())+",")
	}
	if len(t.Fields) == 0 {
		names = append(names, "osh_pad")
		lines = append(lines, "  osh_pad: u32,")
	}
	e.members[t] = names
	e.structs = append(e.structs, "struct "+name+" {\n"+strings.Join(lines, "\n")+"\n}")
	return name
}

// memberName returns the WGSL name of field i of a struct type.
func (e *emitter) memberName(t *ir.Type, i int) string {
	t = t.Plain()
	e.structName(t)
	return e.members[t][i]
}

// zero returns the zero value of a type.
func (e *emitter) zero(t *ir.Type) string { return e.tname(t) + "()" }

// scalarLit writes a scalar constant of type t given its bits.
func (e *emitter) scalarLit(t *ir.Type, bits uint64) string {
	switch t.Kind {
	case ir.KBool:
		if bits != 0 {
			return "true"
		}
		return "false"
	case ir.KInt:
		if t.Signed {
			v := int64(int32(uint32(bits)))
			if v == -2147483648 {
				return "(-2147483647i - 1i)"
			}
			return strconv.FormatInt(v, 10) + "i"
		}
		return strconv.FormatUint(uint64(uint32(bits)), 10) + "u"
	case ir.KFloat:
		if t.Width == 16 && !t.BF16 {
			e.f16 = true
			text, special, w := f16Literal(uint16(bits))
			if special {
				return "f16(bitcast<f32>(" + e.bitsConst(w) + "))"
			}
			return text
		}
		text, special := f32Literal(uint32(bits))
		if special {
			return "bitcast<f32>(" + e.bitsConst(uint32(bits)) + ")"
		}
		return text
	}
	return "0"
}

// bitsConst returns the name of a private u32 holding bits, declared on first use.
func (e *emitter) bitsConst(b uint32) string {
	if n, ok := e.constBits[b]; ok {
		return n
	}
	n := e.names.fresh(fmt.Sprintf("const_bits_%08x", b))
	e.constBits[b] = n
	e.bitsOrder = append(e.bitsOrder, b)
	return n
}

// constExpr writes a constant as an expression.
func (e *emitter) constExpr(c *ir.Const) string {
	t := e.vecOf(c.Ty)
	switch c.Kind {
	case ir.ConstNull, ir.ConstUndef:
		return e.zero(c.Ty)
	case ir.ConstScalar:
		return e.scalarLit(c.Ty, c.Bits)
	}
	if c.Ty.Kind == ir.KMatrix && t != c.Ty {
		// a one-row or one-column matrix is a vector (or scalar): its rows are the vector's components
		switch {
		case c.Ty.Rows == 1 && len(c.Elems) == 1:
			return e.constExpr(c.Elems[0])
		}
		parts := make([]string, len(c.Elems))
		for i, x := range c.Elems {
			parts[i] = e.constExpr(x)
		}
		return e.tname(t) + "(" + strings.Join(parts, ", ") + ")"
	}
	parts := make([]string, len(c.Elems))
	for i, x := range c.Elems {
		parts[i] = e.constExpr(x)
	}
	if t.Kind == ir.KStruct && len(parts) == 0 {
		parts = []string{"0u"}
	}
	return e.tname(c.Ty) + "(" + strings.Join(parts, ", ") + ")"
}
