package dxil

import (
	"fmt"
	"sort"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/ir/opt"
)

const (
	maxLeaves = 1 << 16 // scalars in one value or memory object
	maxInsts  = 1 << 22
)

// Memory classes: one flattened LLVM array per scalar type a memory object holds.
const (
	clsI32 = iota
	clsF32
	clsI16
	clsF16
	clsI64
	clsF64
	nCls
)

// memObj is local, private or groupshared memory split into one array per scalar class.
type memObj struct {
	ty   *ir.Type
	ptr  [nCls]lval
	size [nCls]int
}

type dynTerm struct {
	idx    lval // i32
	stride int64
	elem   *ir.Type
}

// place is what a pointer value denotes: a memory object or a resource, a type, and the part of it chosen
// so far by access chains.
type place struct {
	g   *ir.Global
	obj *memObj
	ty  *ir.Type
	mem *ir.Member // layout of the matrix type being walked, if any
	// vstride is nonzero for a row of a column-major matrix in a buffer: its elements are vstride bytes apart.
	vstride int64
	boff    int64
	dyn     []dynTerm
	foff    [nCls]int64
	arr     lval // descriptor array index
	desc    bool // still on the descriptor array of a resource
	nonU    bool // the descriptor index is not uniform across the wave
}

type fx struct {
	b      *lbuild
	m      *ir.Module
	e      *ir.EntryPoint
	f      *ir.Func
	o      Options
	lf     *lfunc
	cur    *lblock
	blocks map[*ir.Block]*lblock
	vals   map[ir.Value][]lval
	pl     map[ir.Value]*place
	objs   map[ir.Value]*memObj
	errs   []*Error
	leafM  map[*ir.Type][]*ir.Type
	allocs []*linst
	phis   []phiFix
	si     *shaderInfo
	insts  int
	pos    ir.Pos

	handles     map[*ir.Global]lval
	res         []*resInfo
	resOf       map[*ir.Global]*resInfo
	sigIn       map[*ir.Global]*sigBind
	regs        map[*ir.Global]*regRange
	sigOut      map[*ir.Global]*sigBind
	outList     []*sigBind
	flags       uint64
	needSM      int
	wideUAVLoad bool // a typed unordered-access load beyond r32f, r32i and r32u
	distTotal   int  // clip plus cull distance components of this stage direction
}

type phiFix struct {
	in  *ir.Inst
	phi []*linst
}

func (x *fx) fail(code diag.Code, format string, a ...any) {
	if len(x.errs) >= 32 {
		return
	}
	x.errs = append(x.errs, &Error{Code: code, Func: x.e.Name, Pos: x.pos, Msg: fmt.Sprintf(format, a...)})
}

// need records that a feature requires shader model 6.minor. When Options.ShaderModel fixes a lower model the
// shader cannot be emitted, and the error names the feature.
func (x *fx) need(minor int, feature string) {
	x.needSM = max(x.needSM, minor)
	if x.o.ShaderModel > 0 && x.o.ShaderModel < minor {
		x.fail(CodeInvalid, "%s needs shader model 6.%d; Options.ShaderModel is 6.%d (use 0 to pick the lowest model that fits)", feature, minor, x.o.ShaderModel)
	}
}

func (x *fx) unsupported(format string, a ...any) { x.fail(CodeUnsupported, format, a...) }

func emitEntry(src *ir.Module, e *ir.EntryPoint, o Options) (data []byte, binds []Binding, errs []*Error) {
	if err := ir.Verify(src); err != nil {
		return nil, nil, []*Error{{Code: CodeInvalid, Func: e.Name, Msg: err.Error()}}
	}
	enc, err := ir.Encode(src)
	if err != nil {
		return nil, nil, []*Error{{Code: CodeInternal, Func: e.Name, Msg: err.Error()}}
	}
	m, err := ir.Decode(enc)
	if err != nil {
		return nil, nil, []*Error{{Code: CodeInternal, Func: e.Name, Msg: err.Error()}}
	}
	if _, err := opt.Run(m, opt.Options{Level: opt.Full, MaxInlineInsts: 1 << 20, MaxFuncInsts: 1 << 20}); err != nil {
		return nil, nil, []*Error{{Code: CodeInternal, Func: e.Name, Msg: err.Error()}}
	}
	var ent *ir.EntryPoint
	for _, c := range m.Entries {
		if c.Name == e.Name {
			ent = c
		}
	}
	if ent == nil {
		return nil, nil, []*Error{{Code: CodeInternal, Func: e.Name, Msg: "entry point lost in optimization"}}
	}
	x := &fx{b: newLBuild(), m: m, e: ent, f: ent.Func, o: o, blocks: map[*ir.Block]*lblock{}, vals: map[ir.Value][]lval{},
		pl: map[ir.Value]*place{}, objs: map[ir.Value]*memObj{}, leafM: map[*ir.Type][]*ir.Type{},
		handles: map[*ir.Global]lval{}, resOf: map[*ir.Global]*resInfo{}}
	defer func() {
		if r := recover(); r != nil {
			data, binds, errs = nil, nil, []*Error{{Code: CodeInternal, Func: e.Name, Msg: fmt.Sprintf("internal error: %v", r)}}
		}
	}()
	data = x.run()
	for _, ri := range x.res {
		binds = append(binds, Binding{Name: ri.g.Name, Space: ri.space, Register: ri.lower})
	}
	return data, binds, x.errs
}

// leaves lists the scalar types a value of type t is made of, in the order the lowering flattens it:
// vector components, matrix elements row by row, array elements and struct members in order.
func (x *fx) leaves(t *ir.Type) []*ir.Type {
	if l, ok := x.leafM[t]; ok {
		return l
	}
	var l []*ir.Type
	switch t.Kind {
	case ir.KBool, ir.KInt, ir.KFloat:
		l = []*ir.Type{t}
	case ir.KVector:
		for i := 0; i < t.N; i++ {
			l = append(l, t.Elem)
		}
	case ir.KMatrix:
		for i := 0; i < t.Rows*t.Cols; i++ {
			l = append(l, t.Elem)
		}
	case ir.KArray:
		if t.N == 0 || t.N*len(x.leaves(t.Elem)) > maxLeaves {
			x.unsupported("array of %d elements of %s is too large to flatten", t.N, t.Elem)
			break
		}
		el := x.leaves(t.Elem)
		for i := 0; i < t.N; i++ {
			l = append(l, el...)
		}
	case ir.KStruct:
		for _, f := range t.Fields {
			l = append(l, x.leaves(f.Type)...)
			if len(l) > maxLeaves {
				x.unsupported("struct %s is too large to flatten", t.Name)
				l = nil
				break
			}
		}
	case ir.KCoop:
		x.unsupported("cooperative matrices have no portable DXIL form: shader model 6.6 has no cooperative matrix type or instruction (%s); compile this shader for SPIR-V or MSL", t)
	default:
		x.unsupported("a value of type %s", t)
	}
	x.leafM[t] = l
	return l
}

// lty is the LLVM type of a scalar leaf as an SSA value (bool is i1).
func (x *fx) lty(t *ir.Type) *ltype {
	tt := x.b.tt
	switch t.Kind {
	case ir.KBool:
		return tt.i1
	case ir.KInt:
		switch t.Width {
		case 16:
			x.need16()
			return tt.i16
		case 32:
			return tt.i32
		case 64:
			x.flags |= 1 << 20
			return tt.i64
		}
		x.unsupported("%d-bit integers (DXIL has 16, 32 and 64 bit integers)", t.Width)
		return tt.i32
	case ir.KFloat:
		switch {
		case t.BF16:
			x.unsupported("bfloat16")
		case t.Width == 16:
			x.need16()
			return tt.half
		case t.Width == 64:
			x.flags |= 1 << 2
			return tt.f64
		}
		return tt.f32
	}
	x.unsupported("scalar type %s", t)
	return tt.i32
}

func (x *fx) need16() {
	x.flags |= 1<<5 | 1<<23
	x.need(2, "16-bit types")
	if !x.o.Enable16BitTypes {
		x.unsupported("16-bit types need Options.Enable16BitTypes (shader model 6.2)")
	}
}

// classOf is the memory class of a leaf.
func (x *fx) classOf(t *ir.Type) int {
	switch t.Kind {
	case ir.KBool:
		return clsI32
	case ir.KInt:
		switch t.Width {
		case 16:
			x.need16()
			return clsI16
		case 64:
			x.flags |= 1 << 20
			return clsI64
		}
		return clsI32
	case ir.KFloat:
		switch t.Width {
		case 16:
			x.need16()
			return clsF16
		case 64:
			x.flags |= 1 << 2
			return clsF64
		}
		return clsF32
	}
	return clsI32
}

func (x *fx) clsTy(c int) *ltype {
	tt := x.b.tt
	return [nCls]*ltype{tt.i32, tt.f32, tt.i16, tt.half, tt.i64, tt.f64}[c]
}

// counts returns how many leaves of each class a type holds.
func (x *fx) counts(t *ir.Type) (n [nCls]int) {
	for _, l := range x.leaves(t) {
		n[x.classOf(l)]++
	}
	return
}

// ---- instruction building ----

func (x *fx) add(in *linst) *linst {
	if x.insts++; x.insts > maxInsts {
		panic("instruction limit exceeded")
	}
	in.id = -1
	x.cur.insts = append(x.cur.insts, in)
	return in
}

func (x *fx) bin(op int, a, b lval) lval {
	if op == bSDiv && a.lt().k == tDouble {
		x.flags |= 1 << 6 // double division is a 11.1 double extension
	}
	return x.add(&linst{k: kBin, t: a.lt(), sub: op, ops: []lval{a, b}})
}

// fmfFast is LLVM 3.7's bitcode encoding of the `fast` fast-math flags: unsafe algebra with no NaNs, no infinities, no signed
// zeros and reciprocals allowed.
const fmfFast = 1<<0 | 1<<1 | 1<<2 | 1<<3 | 1<<4

// fbin emits a binary operation. The DXIL spec ("Precise qualifier") has every non-precise floating-point add, sub, mul, div and
// rem carry the `fast` flags, which lets the driver refactor and fuse them; a precise one carries none, and the driver must
// evaluate it as written (a multiply feeding an add stays two roundings). Integer operations take no flags.
func (x *fx) fbin(op int, a, b lval, precise bool) lval {
	r := x.bin(op, a, b)
	if !precise && a.lt().isFloat() {
		r.(*linst).flags = fmfFast
	}
	return r
}

func (x *fx) cast(op int, to *ltype, a lval) lval {
	if (op >= cFPToUI && op <= cSIToFP) && (to.k == tDouble || a.lt().k == tDouble) {
		x.flags |= 1 << 6 // integer/double conversions are 11.1 double extensions
	}
	return x.add(&linst{k: kCast, t: to, sub: op, ops: []lval{a}})
}

func (x *fx) cmp(pred int, a, b lval) lval {
	return x.add(&linst{k: kCmp, t: x.b.tt.i1, sub: pred, ops: []lval{a, b}})
}

func (x *fx) sel(c, a, b lval) lval {
	return x.add(&linst{k: kSelect, t: a.lt(), ops: []lval{c, a, b}})
}

func (x *fx) call(f *lfunc, args ...lval) *linst {
	return x.add(&linst{k: kCall, t: f.ft.ret, callee: f, ops: args})
}

func (x *fx) i32(v int) *lconst { return x.b.m.i32(v) }

func (x *fx) extract(v lval, i int) lval {
	return x.add(&linst{k: kExtractVal, t: v.lt().fields[i], ops: []lval{v}, idx: []int{i}})
}

func (x *fx) zero(t *ltype) *lconst {
	switch t.k {
	case tInt:
		return x.b.m.ci(t, 0)
	case tHalf, tFloat, tDouble:
		return x.b.m.cf(t, 0)
	}
	return x.b.m.null(t)
}

// dxop emits a dx.op call: the class names the declaration, overload the type its name carries.
func (x *fx) dxop(code int, class string, overload, ret *ltype, cls int, args ...lval) *linst {
	ps := make([]*ltype, len(args))
	for i, a := range args {
		ps[i] = a.lt()
	}
	f := x.b.decl(class, overload, ret, cls, ps...)
	return x.call(f, append([]lval{x.i32(code)}, args...)...)
}

// ---- driver ----

func (x *fx) run() []byte {
	x.si = &shaderInfo{major: 6, entry: x.e.Name, waveMax: 0xFFFFFFFF}
	switch x.e.Stage {
	case ir.StageVertex:
		x.si.kind = kindVertex
	case ir.StageFragment:
		x.si.kind = kindPixel
	default:
		x.si.kind = kindCompute
		x.si.threads = [3]uint32{uint32(x.e.WorkgroupSize[0]), uint32(x.e.WorkgroupSize[1]), uint32(x.e.WorkgroupSize[2])}
	}
	if len(x.f.Params) != 0 {
		x.unsupported("an entry point with parameters")
		return nil
	}
	x.scanWide()
	x.scanGlobals()
	if len(x.errs) > 0 {
		return nil
	}
	ft := x.b.tt.fn(x.b.tt.void)
	x.lf = x.b.m.addFunc(x.e.Name, ft, false)
	order := x.rpo()
	for _, b := range order {
		x.blocks[b] = &lblock{}
	}
	for _, b := range order {
		x.lf.blocks = append(x.lf.blocks, x.blocks[b])
	}
	x.cur = x.blocks[order[0]]
	x.prologue()
	for i, b := range order {
		if i > 0 {
			x.cur = x.blocks[b]
		}
		x.lowerBlock(b)
		if len(x.errs) > 0 {
			return nil
		}
	}
	x.fixPhis()
	if len(x.errs) > 0 {
		return nil
	}
	// allocas go first in the entry block
	entry := x.lf.blocks[0]
	entry.insts = append(append([]*linst{}, x.allocs...), entry.insts...)
	return x.finish()
}

// rpo lists the blocks reachable from the entry in reverse postorder, so every definition precedes its
// uses even when the IR lists blocks in another order.
func (x *fx) rpo() []*ir.Block {
	seen := map[*ir.Block]bool{}
	var post []*ir.Block
	type fr struct {
		b *ir.Block
		i int
	}
	st := []fr{{x.f.Blocks[0], 0}}
	seen[x.f.Blocks[0]] = true
	for len(st) > 0 {
		t := &st[len(st)-1]
		succ := t.b.Successors()
		if t.i < len(succ) {
			s := succ[t.i]
			t.i++
			if !seen[s] {
				seen[s] = true
				st = append(st, fr{s, 0})
			}
			continue
		}
		post = append(post, t.b)
		st = st[:len(st)-1]
	}
	for i, j := 0, len(post)-1; i < j; i, j = i+1, j-1 {
		post[i], post[j] = post[j], post[i]
	}
	return post
}

func (x *fx) fixPhis() {
	for _, p := range x.phis {
		in := p.in
		for k, lp := range p.phi {
			for i, a := range in.Args {
				pred := x.blocks[in.Targets[i]]
				if pred == nil {
					continue // unreachable predecessor
				}
				vs := x.get(a)
				if k >= len(vs) {
					x.fail(CodeInternal, "phi operand shape")
					return
				}
				lp.ops = append(lp.ops, vs[k])
				lp.blocks = append(lp.blocks, pred)
			}
		}
	}
}

// scanGlobals finds the globals the entry point's instructions use, in a stable order.
func (x *fx) scanGlobals() {
	seen := map[*ir.Global]bool{}
	var used []*ir.Global
	for _, b := range x.f.Blocks {
		for _, in := range b.Insts {
			for _, a := range in.Args {
				if g, ok := a.(*ir.Global); ok && !seen[g] {
					seen[g] = true
					used = append(used, g)
				}
			}
		}
	}
	idx := map[*ir.Global]int{}
	for i, g := range x.m.Globals {
		idx[g] = i
	}
	sort.SliceStable(used, func(a, b int) bool { return idx[used[a]] < idx[used[b]] })
	x.setupGlobals(used)
}

// scanWide raises the shader model to 6.6 when the entry point does 64-bit atomics, before any handle exists:
// 6.6 changes how handles are made.
func (x *fx) scanWide() {
	for _, b := range x.f.Blocks {
		for _, in := range b.Insts {
			switch in.Op {
			case ir.OpAtomic, ir.OpAtomicCompEx:
				if t := in.Args[0].Type(); in.WideAtomic() || t.Kind == ir.KPointer && t.Elem != nil && isWide(t.Elem) {
					x.need(6, "64-bit atomic operations")
				}
			}
		}
	}
}

func isWide(t *ir.Type) bool {
	switch t.Kind {
	case ir.KInt:
		return t.Width == 64
	case ir.KVector, ir.KArray:
		return t.Elem != nil && isWide(t.Elem)
	}
	return false
}
