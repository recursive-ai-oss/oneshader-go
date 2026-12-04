package dxil

import (
	"math"
	"strconv"
)

// This file is the small slice of LLVM IR the DXIL subset needs: types, constants, globals, functions,
// instructions and metadata. The lowering builds it, the bitcode writer serializes it.

type tkind uint8

const (
	tVoid tkind = iota
	tInt
	tHalf
	tFloat
	tDouble
	tPtr
	tArray
	tStruct
	tFunc
	tLabel
	tMeta
)

type ltype struct {
	k      tkind
	w      int // integer width
	elem   *ltype
	n      int
	as     int
	fields []*ltype
	name   string
	ret    *ltype
	params []*ltype
	id     int
}

func (t *ltype) isFloat() bool { return t.k == tHalf || t.k == tFloat || t.k == tDouble }
func (t *ltype) isInt() bool   { return t.k == tInt }

// typeTab interns types. Types are numbered in creation order, children before parents.
type typeTab struct {
	m   map[string]*ltype
	all []*ltype

	void, i1, i8, i16, i32, i64, half, f32, f64, label, meta *ltype
}

func newTypeTab() *typeTab {
	t := &typeTab{m: map[string]*ltype{}}
	t.void = t.intern("void", &ltype{k: tVoid})
	t.i1 = t.intn(1)
	t.i8 = t.intn(8)
	t.i16 = t.intn(16)
	t.i32 = t.intn(32)
	t.i64 = t.intn(64)
	t.half = t.intern("half", &ltype{k: tHalf})
	t.f32 = t.intern("float", &ltype{k: tFloat})
	t.f64 = t.intern("double", &ltype{k: tDouble})
	t.label = t.intern("label", &ltype{k: tLabel})
	t.meta = t.intern("metadata", &ltype{k: tMeta})
	return t
}

func (t *typeTab) intern(key string, x *ltype) *ltype {
	if o, ok := t.m[key]; ok {
		return o
	}
	x.id = len(t.all)
	t.all = append(t.all, x)
	t.m[key] = x
	return x
}

func (t *typeTab) intn(w int) *ltype {
	return t.intern("i"+strconv.Itoa(w), &ltype{k: tInt, w: w})
}

func (t *typeTab) ptr(e *ltype, as int) *ltype {
	return t.intern("p"+strconv.Itoa(as)+"."+strconv.Itoa(e.id), &ltype{k: tPtr, elem: e, as: as})
}

func (t *typeTab) array(e *ltype, n int) *ltype {
	return t.intern("a"+strconv.Itoa(n)+"."+strconv.Itoa(e.id), &ltype{k: tArray, elem: e, n: n})
}

// named returns the named struct with these fields; a name stands for one shape.
func (t *typeTab) named(name string, fields ...*ltype) *ltype {
	return t.intern("s:"+name, &ltype{k: tStruct, name: name, fields: fields})
}

// anon returns the literal struct type with these fields.
func (t *typeTab) anon(fields ...*ltype) *ltype {
	key := "S"
	for _, f := range fields {
		key += "," + strconv.Itoa(f.id)
	}
	return t.intern(key, &ltype{k: tStruct, fields: fields})
}

func (t *typeTab) fn(ret *ltype, params ...*ltype) *ltype {
	key := "f" + strconv.Itoa(ret.id)
	for _, p := range params {
		key += "," + strconv.Itoa(p.id)
	}
	return t.intern(key, &ltype{k: tFunc, ret: ret, params: params})
}

// lval is an operand.
type lval interface{ lt() *ltype }

type constKind uint8

const (
	cInt constKind = iota
	cFloat
	cNull
	cUndef
	cAgg
)

type lconst struct {
	t     *ltype
	k     constKind
	bits  uint64
	elems []*lconst
}

func (c *lconst) lt() *ltype { return c.t }

type lglobal struct {
	name     string
	t        *ltype // value type
	pt       *ltype
	as       int
	init     *lconst
	isConst  bool
	internal bool
	align    int
	id       int
}

func (g *lglobal) lt() *ltype { return g.pt }

type larg struct {
	t  *ltype
	id int
}

func (a *larg) lt() *ltype { return a.t }

type lfunc struct {
	name   string
	ft     *ltype
	pt     *ltype
	proto  bool
	attr   int // attribute set number, 0 none
	blocks []*lblock
	args   []*larg
	id     int
}

func (f *lfunc) lt() *ltype { return f.pt }

type lblock struct {
	insts []*linst
	idx   int
}

type opk uint8

const (
	kBin opk = iota
	kCast
	kGEP
	kSelect
	kCmp
	kRet
	kBr
	kSwitch
	kPhi
	kAlloca
	kLoad
	kStore
	kCall
	kExtractVal
	kUnreachable
	kAtomicRMW
	kCmpXchg
)

// linst is one instruction. sub holds the binary opcode, cast opcode, predicate, or atomic operation;
// ops are the operands (a call's callee is separate); a phi's ops pair with blocks.
type linst struct {
	k      opk
	t      *ltype
	sub    int
	ops    []lval
	blocks []*lblock
	cases  []*lconst
	callee *lfunc
	idx    []int
	align  int
	flags  int
	id     int // value number inside the function, -1 when it defines none
}

func (i *linst) lt() *ltype { return i.t }

// Binary opcodes in bitcode numbering; floating-point division and remainder reuse the signed codes.
const (
	bAdd, bSub, bMul, bUDiv, bSDiv, bURem, bSRem, bShl, bLShr, bAShr, bAnd, bOr, bXor = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
)

// Cast opcodes.
const (
	cTrunc, cZExt, cSExt, cFPToUI, cFPToSI, cUIToFP, cSIToFP, cFPTrunc, cFPExt, cBitcast = 0, 1, 2, 3, 4, 5, 6, 7, 8, 11
)

// Comparison predicates.
const (
	pFOEQ, pFOGT, pFOGE, pFOLT, pFOLE, pFONE, pFORD, pFUNO, pFUEQ, pFUGT, pFUGE, pFULT, pFULE, pFUNE = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14
	pEQ, pNE, pUGT, pUGE, pULT, pULE, pSGT, pSGE, pSLT, pSLE                                         = 32, 33, 34, 35, 36, 37, 38, 39, 40, 41
)

// Metadata.
type mdnode interface{ isMD() }

type mdStr string
type mdVal struct{ v lval }
type mdTuple struct{ ops []mdnode }

func (mdStr) isMD()    {}
func (mdVal) isMD()    {}
func (*mdTuple) isMD() {}

// nilMD is a null operand in a tuple.
var nilMD mdnode

type namedMD struct {
	name string
	ops  []*mdTuple
}

// lmodule is the module being built.
type lmodule struct {
	tt      *typeTab
	globals []*lglobal
	funcs   []*lfunc
	named   []*namedMD
	attrs   [][]attr // attribute sets, index+1 = number used by functions and calls
	consts  map[string]*lconst
	decls   map[string]*lfunc
}

// attr is one function attribute: an enum kind, or a string key with optional value.
type attr struct {
	kind int
	key  string
	val  string
}

func newLModule() *lmodule {
	return &lmodule{tt: newTypeTab(), consts: map[string]*lconst{}, decls: map[string]*lfunc{}}
}

func (m *lmodule) ci(t *ltype, bits uint64) *lconst {
	if t.w < 64 {
		bits &= 1<<uint(t.w) - 1
	}
	key := "i" + strconv.Itoa(t.id) + ":" + strconv.FormatUint(bits, 16)
	if c, ok := m.consts[key]; ok {
		return c
	}
	c := &lconst{t: t, k: cInt, bits: bits}
	m.consts[key] = c
	return c
}

func (m *lmodule) i32(v int) *lconst { return m.ci(m.tt.i32, uint64(uint32(int32(v)))) }
func (m *lmodule) i8(v int) *lconst  { return m.ci(m.tt.i8, uint64(v)) }
func (m *lmodule) i1(b bool) *lconst {
	if b {
		return m.ci(m.tt.i1, 1)
	}
	return m.ci(m.tt.i1, 0)
}

// cf makes a floating-point constant from IEEE bits of the type's width.
func (m *lmodule) cf(t *ltype, bits uint64) *lconst {
	key := "f" + strconv.Itoa(t.id) + ":" + strconv.FormatUint(bits, 16)
	if c, ok := m.consts[key]; ok {
		return c
	}
	c := &lconst{t: t, k: cFloat, bits: bits}
	m.consts[key] = c
	return c
}

func (m *lmodule) f32(v float32) *lconst { return m.cf(m.tt.f32, uint64(math.Float32bits(v))) }

func (m *lmodule) undef(t *ltype) *lconst {
	key := "u" + strconv.Itoa(t.id)
	if c, ok := m.consts[key]; ok {
		return c
	}
	c := &lconst{t: t, k: cUndef}
	m.consts[key] = c
	return c
}

func (m *lmodule) null(t *ltype) *lconst {
	key := "n" + strconv.Itoa(t.id)
	if c, ok := m.consts[key]; ok {
		return c
	}
	c := &lconst{t: t, k: cNull}
	m.consts[key] = c
	return c
}

func (m *lmodule) agg(t *ltype, elems []*lconst) *lconst {
	return &lconst{t: t, k: cAgg, elems: elems}
}

func (m *lmodule) addGlobal(name string, t *ltype, as int) *lglobal {
	g := &lglobal{name: name, t: t, as: as, pt: m.tt.ptr(t, as), align: 4}
	m.globals = append(m.globals, g)
	return g
}

func (m *lmodule) addFunc(name string, ft *ltype, proto bool) *lfunc {
	f := &lfunc{name: name, ft: ft, proto: proto, pt: m.tt.ptr(ft, 0)}
	for _, p := range ft.params {
		f.args = append(f.args, &larg{t: p})
	}
	m.funcs = append(m.funcs, f)
	return f
}

// attrSet returns the number of the attribute set, adding it when new.
func (m *lmodule) attrSet(as ...attr) int {
	for i, s := range m.attrs {
		if len(s) == len(as) {
			same := true
			for j := range s {
				if s[j] != as[j] {
					same = false
				}
			}
			if same {
				return i + 1
			}
		}
	}
	m.attrs = append(m.attrs, as)
	return len(m.attrs)
}
