package msl

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/ir"
)

// unit holds the state for emitting one entry point's source file.
type unit struct {
	e     *emitter
	entry *ir.EntryPoint
	nm    *namer
	err   *Error

	// sections, in file order
	consts  strings.Builder // function constants
	structs strings.Builder // struct, wrapper and coop types, dependencies first
	asserts strings.Builder // layout checks
	helpers strings.Builder // generated helper functions
	funcs   strings.Builder // user functions and the entry function

	valNames  map[*ir.Type]string
	memNames  map[*ir.Type]string
	memAlign  map[*ir.Type]int
	wrapNames map[string]string
	coopNames map[*ir.Type]string
	helperSet map[string]bool
	errs      []*Error
	bf16      bool
	v31       bool // the source needs language version 3.1 (64-bit atomics)
	tmp       int

	info     map[*ir.Func]*funcInfo
	gnames   map[*ir.Global]string
	access   map[*ir.Global]imgAccess
	fnName   map[*ir.Func]string
	specs    map[*ir.SpecConst]bool
	curPos   ir.Pos
	curFn    string
	curFnPos ir.Pos // where the function being emitted starts: the place of a refusal the IR has no position for
	bufElems map[*ir.Global][]string
}

func newUnit(e *emitter, en *ir.EntryPoint) *unit {
	u := &unit{e: e, entry: en, nm: newNamer(),
		valNames: map[*ir.Type]string{}, memNames: map[*ir.Type]string{}, memAlign: map[*ir.Type]int{},
		wrapNames: map[string]string{}, coopNames: map[*ir.Type]string{}, helperSet: map[string]bool{},
		info: map[*ir.Func]*funcInfo{}, gnames: map[*ir.Global]string{}, access: map[*ir.Global]imgAccess{},
		fnName: map[*ir.Func]string{}, specs: map[*ir.SpecConst]bool{}, bufElems: map[*ir.Global][]string{}}
	return u
}

// fail records a failure. Refusals (a construct Metal cannot express) and resource limits are collected so a
// shader gets every one reported; other failures stop the unit at once.
func (u *unit) fail(code diag.Code, pos ir.Pos, format string, a ...any) {
	if pos.Line == 0 {
		pos = u.curFnPos
	}
	e := &Error{Code: code, Func: u.curFn, Pos: pos, Msg: fmt.Sprintf(format, a...)}
	for _, o := range u.errs {
		if o.Code == code && o.Msg == e.Msg {
			return // one report per cause, at its first place
		}
	}
	if len(u.errs) < maxErrors {
		u.errs = append(u.errs, e)
	}
	if code != CodeUnsupported && code != CodeResourceLimit && u.err == nil {
		u.err = e
	}
}

// maxErrors bounds the failures one unit collects.
const maxErrors = 32

// failure returns the unit's failure, nil when it has none; the first failure carries all of them.
func (u *unit) failure() *Error {
	if len(u.errs) == 0 {
		return nil
	}
	first := *u.errs[0]
	first.all = u.errs
	return &first
}

func (u *unit) unsupported(pos ir.Pos, format string, a ...any) {
	u.fail(CodeUnsupported, pos, format, a...)
}

func (u *unit) nextTmp() int { u.tmp++; return u.tmp }

// scalarName is the MSL name of a scalar type.
func (u *unit) scalarName(t *ir.Type) string {
	switch t.Kind {
	case ir.KBool:
		return "bool"
	case ir.KInt:
		switch t.Width {
		case 8:
			if t.Signed {
				return "char"
			}
			return "uchar"
		case 16:
			if t.Signed {
				return "short"
			}
			return "ushort"
		case 32:
			if t.Signed {
				return "int"
			}
			return "uint"
		}
		if t.Signed {
			return "long"
		}
		return "ulong"
	case ir.KFloat:
		switch t.Width {
		case 16:
			if t.BF16 {
				u.bf16 = true
				return "bfloat"
			}
			return "half"
		case 32:
			return "float"
		}
		u.unsupported(u.curPos, "double is not available in Metal; use float")
		return "float"
	}
	return "void"
}

// vt is the MSL name of a value-form type.
func (u *unit) vt(t *ir.Type) string {
	switch t.Kind {
	case ir.KVoid:
		return "void"
	case ir.KBool, ir.KInt, ir.KFloat:
		return u.scalarName(t)
	case ir.KVector:
		return u.scalarName(t.Elem) + strconv.Itoa(t.N)
	case ir.KMatrix:
		if degenerate(t) {
			return u.vt(u.mapMat(t))
		}
		if t.Elem.Kind != ir.KFloat || t.Elem.Width == 64 {
			u.unsupported(u.curPos, "Metal has only float and half matrices, not %s", t)
			return "float2x2"
		}
		return fmt.Sprintf("%s%dx%d", u.scalarName(t.Elem), t.Rows, t.Cols)
	case ir.KArray:
		if t.N == 0 {
			u.unsupported(u.curPos, "a runtime-sized array cannot be a value in Metal")
			return "array<float, 1>"
		}
		return fmt.Sprintf("array<%s, %d>", u.vt(t.Elem), t.N)
	case ir.KStruct:
		return u.valStruct(t.Plain())
	case ir.KCoop:
		return u.coopStruct(t)
	}
	u.unsupported(u.curPos, "type %s has no value form in MSL", t)
	return "int"
}

func (u *unit) structBase(t *ir.Type) string {
	if u.e.opt.DropNames {
		return "S"
	}
	return t.Name
}

// valStruct declares the plain struct of t and returns its name.
func (u *unit) valStruct(t *ir.Type) string {
	if n, ok := u.valNames[t]; ok {
		return n
	}
	name := u.nm.fresh(u.structBase(t), "Struct")
	u.valNames[t] = name
	var body strings.Builder
	for i, f := range t.Fields {
		fmt.Fprintf(&body, "    %s %s;\n", u.vt(f.Type), memberName(f.Name, i, u.e.opt.DropNames))
	}
	if len(t.Fields) == 0 {
		body.WriteString("    uchar unused;\n")
	}
	fmt.Fprintf(&u.structs, "struct %s {\n%s};\n", name, body.String())
	return name
}

// memT is the buffer-form type of a laid-out type: a base type name, C array dimensions after the
// declarator, and its size and alignment in bytes.
type memT struct {
	base        string
	dims        []int
	size, align int
}

func (m memT) decl(name string) string {
	var sb strings.Builder
	sb.WriteString(m.base + " " + name)
	for _, d := range m.dims {
		sb.WriteString("[" + strconv.Itoa(d) + "]")
	}
	return sb.String()
}

func (u *unit) memScalar(t *ir.Type) memT {
	switch t.Kind {
	case ir.KBool:
		return memT{"uint", nil, 4, 4}
	case ir.KInt:
		return memT{u.scalarName(t), nil, t.Width / 8, t.Width / 8}
	case ir.KFloat:
		if t.Width == 64 {
			u.unsupported(u.curPos, "double is not available in Metal; use float")
			return memT{"float", nil, 4, 4}
		}
		return memT{u.scalarName(t), nil, t.Width / 8, t.Width / 8}
	}
	u.fail(CodeInternal, u.curPos, "no buffer form for %s", t)
	return memT{"uint", nil, 4, 4}
}

// mem returns the buffer form of t. rm and ms are the matrix major-ness and stride in force for matrices
// inside t.
func (u *unit) mem(t *ir.Type, rm bool, ms int) memT {
	switch t.Kind {
	case ir.KBool, ir.KInt, ir.KFloat:
		return u.memScalar(t)
	case ir.KVector:
		s := u.memScalar(t.Elem)
		if (t.Elem.Kind == ir.KInt && t.Elem.Width == 64) || t.Elem.BF16 {
			u.unsupported(u.curPos, "Metal has no packed vectors of 64-bit integers in buffers; use scalars")
		}
		return memT{"packed_" + s.base + strconv.Itoa(t.N), nil, s.size * t.N, s.align}
	case ir.KArray:
		e := u.mem(t.Elem, rm, ms)
		return u.stridedArray(e, t.N, t.Stride)
	case ir.KMatrix:
		if degenerate(t) {
			return u.mem(u.mapMat(t), rm, ms)
		}
		lines, k := t.Cols, t.Rows
		if rm {
			lines, k = t.Rows, t.Cols
		}
		if t.Elem.Kind != ir.KFloat || t.Elem.Width == 64 {
			u.unsupported(u.curPos, "Metal has only float and half matrices, not %s", t)
		}
		s := u.memScalar(t.Elem)
		line := memT{"packed_" + s.base + strconv.Itoa(k), nil, s.size * k, s.align}
		return u.stridedArray(line, lines, ms)
	case ir.KStruct:
		if !t.Layout {
			u.fail(CodeInternal, u.curPos, "struct %s has no explicit layout", t.Name)
		}
		name := u.memStruct(t)
		return memT{name, nil, t.Size, u.memAlign[t]}
	}
	u.unsupported(u.curPos, "type %s cannot live in a buffer", t)
	return memT{"uint", nil, 4, 4}
}

// stridedArray makes n elements of e spaced stride bytes apart, padding each element when the stride is
// wider than the element. n == 0 is a runtime-sized array, declared with one element.
func (u *unit) stridedArray(e memT, n, stride int) memT {
	dim := n
	if n == 0 {
		dim = 1
	}
	if stride == 0 || stride == e.size {
		return memT{e.base, append([]int{dim}, e.dims...), dim * e.size, e.align}
	}
	if stride < e.size {
		u.fail(CodeInternal, u.curPos, "array stride %d is smaller than its element (%d bytes)", stride, e.size)
		stride = e.size
	}
	w := u.wrapper(e, stride)
	return memT{w, []int{dim}, dim * stride, e.align}
}

// wrapped reports whether the elements of an array of elem with this stride are wrapped in a padding
// struct (so element access ends in ".v").
func (u *unit) wrapped(elem *ir.Type, stride int, rm bool, ms int) bool {
	if stride == 0 {
		return false
	}
	return u.mem(elem, rm, ms).size != stride
}

func (u *unit) wrapper(e memT, stride int) string {
	key := fmt.Sprintf("%s%v|%d", e.base, e.dims, stride)
	if n, ok := u.wrapNames[key]; ok {
		return n
	}
	name := u.nm.fresh("Strided"+strconv.Itoa(stride), "Strided")
	u.wrapNames[key] = name
	fmt.Fprintf(&u.structs, "struct %s {\n    %s;\n    uchar pad_[%d];\n};\n", name, e.decl("v"), stride-e.size)
	fmt.Fprintf(&u.asserts, "static_assert(sizeof(%s) == %d, \"padded element size\");\n", name, stride)
	return name
}

// memStruct declares the buffer-form struct of a laid-out struct type and returns its name.
func (u *unit) memStruct(t *ir.Type) string {
	if n, ok := u.memNames[t]; ok {
		return n
	}
	name := u.nm.fresh(u.structBase(t)+"_mem", "Struct_mem")
	u.memNames[t] = name
	type mf struct {
		idx int
		off int
	}
	order := make([]mf, len(t.Fields))
	for i, f := range t.Fields {
		order[i] = mf{i, f.Offset}
	}
	sort.SliceStable(order, func(a, b int) bool { return order[a].off < order[b].off })
	var body strings.Builder
	type chk struct {
		name string
		off  int
	}
	var checks []chk
	cur, align, pads := 0, 1, 0
	hasRuntime := false
	for _, o := range order {
		f := t.Fields[o.idx]
		if f.Offset < cur {
			u.unsupported(u.curPos, "members of %s overlap at byte %d", t.Name, f.Offset)
			break
		}
		mt := u.mem(f.Type, f.RowMajor, f.MatrixStride)
		if f.Type.Kind == ir.KArray && f.Type.N == 0 {
			hasRuntime = true
		}
		if f.Offset > cur {
			fmt.Fprintf(&body, "    uchar pad_%d[%d];\n", pads, f.Offset-cur)
			pads++
		}
		mn := memberName(f.Name, o.idx, u.e.opt.DropNames)
		fmt.Fprintf(&body, "    %s;\n", mt.decl(mn))
		checks = append(checks, chk{mn, f.Offset})
		cur = f.Offset + mt.size
		if mt.align > align {
			align = mt.align
		}
	}
	if !hasRuntime && t.Size > cur {
		fmt.Fprintf(&body, "    uchar pad_%d[%d];\n", pads, t.Size-cur)
	}
	if len(t.Fields) == 0 && t.Size == 0 {
		body.WriteString("    uchar _unused;\n")
	}
	u.memAlign[t] = align
	fmt.Fprintf(&u.structs, "struct %s {\n%s};\n", name, body.String())
	if !hasRuntime && t.Size > 0 {
		fmt.Fprintf(&u.asserts, "static_assert(sizeof(%s) == %d, \"%s size\");\n", name, t.Size, name)
	}
	for _, c := range checks {
		fmt.Fprintf(&u.asserts, "static_assert(__builtin_offsetof(%s, %s) == %d, \"%s.%s offset\");\n", name, c.name, c.off, name, c.name)
	}
	return name
}

// coopStruct declares the struct of 8x8 tiles that stands for a cooperative matrix.
func (u *unit) coopStruct(t *ir.Type) string {
	if n, ok := u.coopNames[t]; ok {
		return n
	}
	if t.Rows%8 != 0 || t.Cols%8 != 0 || t.Elem.Kind != ir.KFloat || t.Elem.Width == 64 {
		u.unsupported(u.curPos, "Metal cooperative matrices are float, half or bfloat with rows and columns that are multiples of 8, not %s", t)
	}
	elem := u.scalarName(t.Elem)
	use := [...]string{"A", "B", "Acc"}[t.Use]
	name := u.nm.fresh(fmt.Sprintf("CoopMatrix_%s_%dx%d_%s", elem, t.Rows, t.Cols, use), "CoopMatrix")
	u.coopNames[t] = name
	fmt.Fprintf(&u.structs, "struct %s {\n    simdgroup_matrix<%s, 8, 8> t[%d];\n};\n", name, elem, t.Rows/8*(t.Cols/8))
	return name
}

// constLit writes a scalar constant of type t.
func (u *unit) scalarLit(t *ir.Type, bits uint64) string {
	switch t.Kind {
	case ir.KBool:
		if bits != 0 {
			return "true"
		}
		return "false"
	case ir.KInt:
		return intLit(t, bits)
	case ir.KFloat:
		return u.floatLit(t, bits)
	}
	return "0"
}

func intLit(t *ir.Type, bits uint64) string {
	if t.Signed {
		var v int64
		switch t.Width {
		case 8:
			v = int64(int8(bits))
		case 16:
			v = int64(int16(bits))
		case 32:
			v = int64(int32(bits))
		default:
			v = int64(bits)
		}
		var s string
		switch {
		case t.Width == 64 && v == -1<<63:
			return "(-9223372036854775807L - 1)"
		case t.Width == 32 && v == -1<<31:
			return "(-2147483647 - 1)"
		}
		s = strconv.FormatInt(v, 10)
		switch t.Width {
		case 8:
			s = "char(" + s + ")"
		case 16:
			s = "short(" + s + ")"
		case 64:
			s += "L"
		}
		if v < 0 && t.Width >= 32 {
			s = "(" + s + ")"
		}
		return s
	}
	s := strconv.FormatUint(bits, 10)
	switch t.Width {
	case 8:
		return "uchar(" + s + ")"
	case 16:
		return "ushort(" + s + ")"
	case 32:
		return s + "u"
	}
	return s + "UL"
}

// degenerate reports a matrix with one row or one column; MSL has none, so it is a vector (or scalar).
func degenerate(t *ir.Type) bool { return t.Kind == ir.KMatrix && (t.Rows == 1 || t.Cols == 1) }

// mapMat is the type that stands for a degenerate matrix.
func (u *unit) mapMat(t *ir.Type) *ir.Type {
	ts := u.e.m.Types
	switch {
	case t.Rows == 1 && t.Cols == 1:
		return t.Elem
	case t.Rows == 1:
		return ts.Vector(t.Elem, t.Cols)
	}
	return ts.Vector(t.Elem, t.Rows)
}
