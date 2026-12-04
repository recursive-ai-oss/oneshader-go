package msl

import (
	"fmt"
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/ir"
)

// ptrv describes a pointer-valued IR value as an MSL lvalue expression.
type ptrv struct {
	x      string
	t      *ir.Type // pointee
	sp     ir.Space
	mem    bool // x is in buffer form
	rm     bool // matrix major-ness in force for t when mem
	ms     int  // matrix stride in force for t when mem
	desc   bool // x is a descriptor array of buffers
	argBuf bool // x is an argument buffer of descriptors (unbounded array)
	// cmBase is set for one row of a column-major matrix in a buffer: the row is not contiguous, so x is
	// empty and the row is cmRow of every stored column of cmBase (a matrix of type cmMat).
	cmBase, cmRow string
	cmMat         *ir.Type
}

const maxNesting = 512

type fn struct {
	u       *unit
	f       *ir.Func
	fi      *funcInfo
	entry   *ir.EntryPoint
	buf     *strings.Builder
	ind     int
	names   map[ir.Value]string
	ptrs    map[ir.Value]ptrv
	decls   []string
	lastPos ir.Pos
	depth   int
	pd      *postdom
	preds   map[*ir.Block]int
	cstack  []*construct
	labels  int
	io      *entryIO
	pnames  map[*ir.Param]string
	steps   int
	selNest int
}

func (u *unit) newFn(f *ir.Func, fi *funcInfo) *fn {
	return &fn{u: u, f: f, fi: fi, names: map[ir.Value]string{}, ptrs: map[ir.Value]ptrv{}, pnames: map[*ir.Param]string{}}
}

func (f *fn) ln(format string, a ...any) {
	if f.u.err != nil {
		return
	}
	if f.buf.Len() > f.u.e.max {
		f.u.fail(CodeInvalid, ir.Pos{}, "output exceeds %d bytes", f.u.e.max)
		return
	}
	f.buf.WriteString(strings.Repeat("    ", f.ind))
	if len(a) == 0 {
		f.buf.WriteString(format)
	} else {
		fmt.Fprintf(f.buf, format, a...)
	}
	f.buf.WriteByte('\n')
}

// capture runs g with output going to a fresh buffer and returns what it wrote.
func (f *fn) capture(g func()) string {
	old := f.buf
	var sb strings.Builder
	f.buf = &sb
	g()
	f.buf = old
	return sb.String()
}

// directive writes a preprocessor line at column 0.
func (f *fn) directive(s string) {
	f.buf.WriteString(s)
	f.buf.WriteByte('\n')
}

func (f *fn) linePos(p ir.Pos) {
	if !f.u.e.opt.DebugLines || p.Line == 0 || p == f.lastPos {
		return
	}
	f.lastPos = p
	file := p.File
	if f.u.e.opt.FileName != nil {
		file = f.u.e.opt.FileName(file)
	}
	f.directive("#line " + strconv.Itoa(p.Line) + " \"" + strings.NewReplacer("\\", "\\\\", "\"", "\\\"").Replace(file) + "\"")
}

func (f *fn) newName(hint string) string {
	if f.u.e.opt.StripNames || hint == "" {
		return f.u.nm.fresh("v", "v")
	}
	return f.u.nm.fresh(hint, "v")
}

// declare hoists a variable for an instruction result and returns its name.
func (f *fn) declare(in *ir.Inst) string {
	if n, ok := f.names[in]; ok {
		return n
	}
	n := f.newName(in.Name)
	f.names[in] = n
	f.decls = append(f.decls, f.u.vt(in.Ty)+" "+n+";")
	return n
}

// temp hoists an anonymous variable of type t.
func (f *fn) temp(t *ir.Type) string {
	n := f.u.nm.fresh("t", "t")
	f.decls = append(f.decls, f.u.vt(t)+" "+n+";")
	return n
}

func (f *fn) pname(p *ir.Param) string {
	if n, ok := f.pnames[p]; ok {
		return n
	}
	base := p.Name
	if f.u.e.opt.StripNames {
		base = "p"
	}
	n := f.u.nm.fresh(base, "p")
	f.pnames[p] = n
	return n
}

// specName is the file-scope name a specialization constant is read through.
func (u *unit) specName(s *ir.SpecConst) string { return u.e.specs[s] + "_value" }

func (f *fn) val(v ir.Value) string {
	switch x := v.(type) {
	case *ir.Const:
		return f.u.constant(x)
	case *ir.SpecConst:
		f.u.specs[x] = true
		return f.u.specName(x)
	case *ir.Param:
		return f.pname(x)
	case *ir.Inst:
		return f.declare(x)
	case *ir.Global:
		f.u.fail(CodeInternal, f.u.curPos, "global %s used as a value", x.Name)
		return "0"
	}
	f.u.fail(CodeInternal, f.u.curPos, "unknown operand")
	return "0"
}

// stable returns an expression for v that is safe to use after phi variables change: a phi's variable
// is copied to a fresh temporary at the point of use.
func (f *fn) stable(v ir.Value) string {
	if in, ok := v.(*ir.Inst); ok && in.Op == ir.OpPhi {
		t := f.temp(in.Ty)
		f.ln("%s = %s;", t, f.val(in))
		return t
	}
	return f.val(v)
}

func (f *fn) ptr(v ir.Value) ptrv {
	switch x := v.(type) {
	case *ir.Global:
		return f.globalPtr(x)
	case *ir.Param:
		return ptrv{x: f.pname(x), t: x.Ty.Elem, sp: x.Ty.Space}
	case *ir.Inst:
		if p, ok := f.ptrs[x]; ok {
			return p
		}
	}
	f.u.fail(CodeInternal, f.u.curPos, "pointer operand used before it is defined")
	return ptrv{x: "0", t: f.u.e.m.Types.I32}
}

func (f *fn) globalPtr(g *ir.Global) ptrv {
	p := ptrv{x: f.u.gnames[g], t: g.Pointee, sp: g.Space}
	switch g.Space {
	case ir.SpaceUniform, ir.SpaceStorage, ir.SpacePushConstant:
		p.mem = true
		if g.Pointee.Kind == ir.KArray {
			if slot := f.u.e.slots[g]; slot != nil && slot.ArgumentBuffer {
				p.argBuf = true
			} else {
				p.desc = true
			}
		}
	case ir.SpaceUniformConstant:
		if g.Pointee.Kind == ir.KArray {
			if slot := f.u.e.slots[g]; slot != nil && slot.ArgumentBuffer {
				p.argBuf = true
			}
		}
	}
	return p
}

// constIndex returns the value of a constant index operand.
func constIndex(v ir.Value) (int, bool) {
	c, ok := v.(*ir.Const)
	if !ok || c.Kind != ir.ConstScalar {
		return 0, false
	}
	return int(int32(c.Bits)), true
}

// chain applies the indices of an OpAccessChain to a pointer.
func (f *fn) chain(base ptrv, idx []ir.Value, pos ir.Pos) ptrv {
	p := base
	for _, iv := range idx {
		switch p.t.Kind {
		case ir.KStruct:
			k, ok := constIndex(iv)
			if !ok || k < 0 || k >= len(p.t.Fields) {
				f.u.fail(CodeInternal, pos, "struct index is not a valid constant")
				return p
			}
			fl := p.t.Fields[k]
			p.x += "." + memberName(fl.Name, k, f.u.e.opt.StripNames)
			if p.mem {
				p.rm, p.ms = fl.RowMajor, fl.MatrixStride
			}
			p.t = fl.Type
		case ir.KArray:
			i := f.stable(iv)
			switch {
			case p.argBuf:
				p.x = p.x + "[" + i + "].v"
				p.argBuf = false
				if p.mem {
					p.x = "(*" + p.x + ")"
				}
			case p.desc:
				p.x = "(*" + p.x + "[" + i + "])"
				p.desc = false
			default:
				p.x += "[" + i + "]"
				if p.mem && f.u.wrapped(p.t.Elem, p.t.Stride, p.rm, p.ms) {
					p.x += ".v"
				}
			}
			p.t = p.t.Elem
		case ir.KVector:
			if p.cmBase != "" {
				p.x = f.cmElem(p, f.stable(iv))
				p.cmBase, p.cmRow, p.cmMat = "", "", nil
			} else {
				p.x += "[" + f.stable(iv) + "]"
			}
			p.t = p.t.Elem
		case ir.KMatrix:
			if degenerate(p.t) {
				if p.t.Rows == 1 {
					p.t = f.u.e.m.Types.RowType(p.t) // the single row is the whole vector
					continue
				}
				p.x += "[" + f.stable(iv) + "]"
				p.t = p.t.Elem
				continue
			}
			if p.mem && !p.rm {
				p.cmBase, p.cmRow, p.cmMat = p.x, f.stable(iv), p.t
				p.x = ""
				p.t = f.u.e.m.Types.RowType(p.t)
				continue
			}
			i := f.stable(iv)
			p.x += "[" + i + "]"
			if p.mem && f.u.wrapped(f.u.e.m.Types.RowType(p.t), p.ms, p.rm, p.ms) {
				p.x += ".v"
			}
			p.t = f.u.e.m.Types.RowType(p.t)
		case ir.KCoop:
			// A thread's elements of a cooperative matrix: two per 8x8 tile (Metal's thread_elements).
			i := f.stable(iv)
			p.x += ".t[(" + i + ") / 2u].thread_elements()[(" + i + ") % 2u]"
			p.t = p.t.Elem
		default:
			f.u.fail(CodeInternal, pos, "cannot index %s", p.t)
			return p
		}
	}
	return p
}

// cmColumn is the stored column c of a column-major matrix in a buffer.
func (f *fn) cmColumn(p ptrv, c string) string {
	s := p.cmBase + "[" + c + "]"
	if f.u.wrapped(lineType(f.u, p.cmMat, false), p.ms, false, p.ms) {
		s += ".v"
	}
	return s
}

// cmElem is element c of the row a column-major row pointer designates.
func (f *fn) cmElem(p ptrv, c string) string { return f.cmColumn(p, c) + "[" + p.cmRow + "]" }

// loadCMRow assigns a whole row of a column-major buffer matrix to dst.
func (f *fn) loadCMRow(dst string, p ptrv) {
	for c := 0; c < p.t.N; c++ {
		f.ln("%s[%d] = %s;", dst, c, f.cmElem(p, strconv.Itoa(c)))
	}
}

// storeCMRow stores the row value src into a column-major buffer matrix.
func (f *fn) storeCMRow(p ptrv, src string) {
	for c := 0; c < p.t.N; c++ {
		f.ln("%s = %s[%d];", f.cmElem(p, strconv.Itoa(c)), paren(src), c)
	}
}

// elemSpace is the MSL address-space keyword for a pointer space.
func spaceKeyword(sp ir.Space) string {
	switch sp {
	case ir.SpaceStorage:
		return "device"
	case ir.SpaceUniform, ir.SpacePushConstant:
		return "constant"
	case ir.SpaceWorkgroup:
		return "threadgroup"
	}
	return "thread"
}

// loadMem writes statements assigning the value-form dst from the buffer-form lvalue src.
func (f *fn) loadMem(dst, src string, t *ir.Type, rm bool, ms int) {
	u := f.u
	if degenerate(t) {
		t = u.mapMat(t)
	}
	switch t.Kind {
	case ir.KBool:
		f.ln("%s = (%s != 0u);", dst, src)
	case ir.KInt, ir.KFloat:
		f.ln("%s = %s;", dst, src)
	case ir.KVector:
		if t.Elem.Kind == ir.KBool {
			f.ln("%s = (uint%d(%s) != 0u);", dst, t.N, src)
		} else {
			f.ln("%s = %s(%s);", dst, u.vt(t), src)
		}
	case ir.KMatrix:
		lines := t.Cols
		if rm {
			lines = t.Rows
		}
		w := u.wrapped(lineType(u, t, rm), ms, rm, ms)
		line := func(i int) string {
			s := src + "[" + strconv.Itoa(i) + "]"
			if w {
				s += ".v"
			}
			return s
		}
		if rm {
			rowT := u.e.m.Types.RowType(t)
			for r := 0; r < lines; r++ {
				f.ln("%s[%d] = %s(%s);", dst, r, u.vt(rowT), line(r))
			}
		} else {
			for r := 0; r < t.Rows; r++ {
				for c := 0; c < t.Cols; c++ {
					f.ln("%s[%d][%d] = %s[%d];", dst, r, c, line(c), r)
				}
			}
		}
	case ir.KArray:
		if t.N == 0 {
			u.unsupported(u.curPos, "a runtime-sized array cannot be loaded whole")
			return
		}
		i := "i" + strconv.Itoa(u.nextTmp())
		f.ln("for (uint %s = 0; %s < %d; %s++) {", i, i, t.N, i)
		f.ind++
		es := src + "[" + i + "]"
		if u.wrapped(t.Elem, t.Stride, rm, ms) {
			es += ".v"
		}
		f.loadMem(dst+"["+i+"]", es, t.Elem, rm, ms)
		f.ind--
		f.ln("}")
	case ir.KStruct:
		for i, fl := range t.Fields {
			mn := memberName(fl.Name, i, u.e.opt.StripNames)
			f.loadMem(dst+"."+mn, src+"."+mn, fl.Type, fl.RowMajor, fl.MatrixStride)
		}
	default:
		u.unsupported(u.curPos, "cannot load %s from a buffer", t)
	}
}

// lineType is the vector type of one stored line of a matrix.
func lineType(u *unit, t *ir.Type, rm bool) *ir.Type {
	if rm {
		return u.e.m.Types.RowType(t)
	}
	return u.e.m.Types.Vector(t.Elem, t.Rows)
}

// storeMem writes statements storing the value-form expression src into the buffer-form lvalue dst.
func (f *fn) storeMem(dst, src string, t *ir.Type, rm bool, ms int) {
	u := f.u
	if degenerate(t) {
		t = u.mapMat(t)
	}
	switch t.Kind {
	case ir.KBool:
		f.ln("%s = uint(%s);", dst, src)
	case ir.KInt, ir.KFloat:
		f.ln("%s = %s;", dst, src)
	case ir.KVector:
		s := u.memScalar(t.Elem)
		f.ln("%s = packed_%s%d(%s);", dst, s.base, t.N, vecAs(u, t, src))
	case ir.KMatrix:
		lines := t.Cols
		if rm {
			lines = t.Rows
		}
		w := u.wrapped(lineType(u, t, rm), ms, rm, ms)
		line := func(i int) string {
			s := dst + "[" + strconv.Itoa(i) + "]"
			if w {
				s += ".v"
			}
			return s
		}
		s := u.memScalar(t.Elem)
		if rm {
			for r := 0; r < lines; r++ {
				f.ln("%s = packed_%s%d(%s[%d]);", line(r), s.base, t.Cols, src, r)
			}
		} else {
			for r := 0; r < t.Rows; r++ {
				for c := 0; c < t.Cols; c++ {
					f.ln("%s[%d] = %s[%d][%d];", line(c), r, src, r, c)
				}
			}
		}
	case ir.KArray:
		if t.N == 0 {
			u.unsupported(u.curPos, "a runtime-sized array cannot be stored whole")
			return
		}
		i := "i" + strconv.Itoa(u.nextTmp())
		f.ln("for (uint %s = 0; %s < %d; %s++) {", i, i, t.N, i)
		f.ind++
		es := dst + "[" + i + "]"
		if u.wrapped(t.Elem, t.Stride, rm, ms) {
			es += ".v"
		}
		f.storeMem(es, src+"["+i+"]", t.Elem, rm, ms)
		f.ind--
		f.ln("}")
	case ir.KStruct:
		for i, fl := range t.Fields {
			mn := memberName(fl.Name, i, u.e.opt.StripNames)
			f.storeMem(dst+"."+mn, src+"."+mn, fl.Type, fl.RowMajor, fl.MatrixStride)
		}
	default:
		u.unsupported(u.curPos, "cannot store %s into a buffer", t)
	}
}

// vecAs converts a bool vector expression to the uint vector its buffer form holds.
func vecAs(u *unit, t *ir.Type, src string) string {
	if t.Elem.Kind == ir.KBool {
		return "uint" + strconv.Itoa(t.N) + "(" + src + ")"
	}
	return src
}
