package ir

import (
	"errors"
	"fmt"
	"strings"
)

// Limits bound what Verify will look at, so a hostile module cannot make it allocate or run without
// bound. A zero field means its default.
type Limits struct {
	MaxGlobals  int // default 1<<16
	MaxFuncs    int // default 1<<16
	MaxBlocks   int // blocks in one function, default 1<<20
	MaxInsts    int // instructions in the module, default 1<<23
	MaxOperands int // operands, targets or immediates on one instruction, default 1<<16
	MaxErrors   int // errors kept before Verify stops, default 100
}

func (l Limits) withDefaults() Limits {
	d := func(v *int, def int) {
		if *v <= 0 {
			*v = def
		}
	}
	d(&l.MaxGlobals, 1<<16)
	d(&l.MaxFuncs, 1<<16)
	d(&l.MaxBlocks, 1<<20)
	d(&l.MaxInsts, 1<<23)
	d(&l.MaxOperands, 1<<16)
	d(&l.MaxErrors, 100)
	return l
}

// ErrTooLarge is wrapped by the error Verify returns when a module exceeds its Limits.
var ErrTooLarge = errors.New("ir: module exceeds verifier limits")

// Error is one verification failure. Func is empty for module-level problems; Block and Inst are -1
// when not applicable.
type Error struct {
	Func  string
	Block int
	Inst  int
	Pos   Pos
	Msg   string
}

// Error implements error: it describes what went wrong.
func (e Error) Error() string {
	var sb strings.Builder
	if e.Pos.Line != 0 {
		sb.WriteString(e.Pos.String() + ": ")
	}
	if e.Func != "" {
		sb.WriteString("@" + e.Func)
		if e.Block >= 0 {
			fmt.Fprintf(&sb, " bb%d", e.Block)
			if e.Inst >= 0 {
				fmt.Fprintf(&sb, " #%d", e.Inst)
			}
		}
		sb.WriteString(": ")
	}
	sb.WriteString(e.Msg)
	return sb.String()
}

// VerifyError lists every problem Verify found, in module order.
type VerifyError struct {
	Errors    []Error
	Truncated bool // more problems were found than kept
}

// Error implements error: it describes what went wrong.
func (e *VerifyError) Error() string {
	var sb strings.Builder
	for i, x := range e.Errors {
		if i > 0 {
			sb.WriteString("\n")
		}
		sb.WriteString(x.Error())
	}
	if e.Truncated {
		sb.WriteString("\n(further errors omitted)")
	}
	return sb.String()
}

// Unwrap lets errors.Is(err, ErrTooLarge) work.
func (e *VerifyError) Unwrap() error {
	for _, x := range e.Errors {
		if x.Msg == ErrTooLarge.Error() {
			return ErrTooLarge
		}
	}
	return nil
}

type verifier struct {
	m    *Module
	lim  Limits
	errs []Error
	over bool
	fn   *Func
	gset map[*Global]bool
	sset map[*SpecConst]bool
	fset map[*Func]bool
	blk  int
	ins  int
}

func (v *verifier) report(msg string, args ...any) {
	if len(v.errs) >= v.lim.MaxErrors {
		v.over = true
		return
	}
	e := Error{Block: -1, Inst: -1, Msg: fmt.Sprintf(msg, args...)}
	if v.fn != nil {
		e.Func, e.Block, e.Inst = v.fn.Name, v.blk, v.ins
		if v.blk >= 0 && v.blk < len(v.fn.Blocks) && v.fn.Blocks[v.blk] != nil && v.ins >= 0 && v.ins < len(v.fn.Blocks[v.blk].Insts) {
			if in := v.fn.Blocks[v.blk].Insts[v.ins]; in != nil {
				e.Pos = in.Pos
			}
		}
	}
	v.errs = append(v.errs, e)
}

// Verify checks m with default Limits. It returns nil or a *VerifyError, and never panics.
func Verify(m *Module) error { return VerifyWith(m, Limits{}) }

// VerifyWith is Verify with explicit limits.
//
// It checks, in order: the module's tables (names, specialization constants, globals and their
// layouts, entry points); then per function the block shape (one terminator, last; phis first; allocas
// in the entry block), operand ownership, every instruction's type against Module.Infer, dominance of
// definitions over uses for reachable blocks, phi predecessor sets, return types, the structure
// markers (selection, loop), block order (a block follows its dominator) and recursion.
func VerifyWith(m *Module, lim Limits) error {
	lim = lim.withDefaults()
	v := &verifier{m: m, lim: lim}
	if m == nil || m.Types == nil {
		v.report("module has no type table")
		return v.result()
	}
	if len(m.Globals) > lim.MaxGlobals || len(m.Funcs) > lim.MaxFuncs {
		v.report("%s", ErrTooLarge.Error())
		return v.result()
	}
	total := 0
	for _, f := range m.Funcs {
		if f == nil || len(f.Blocks) > lim.MaxBlocks {
			v.report("%s", ErrTooLarge.Error())
			return v.result()
		}
		for _, b := range f.Blocks {
			if b == nil {
				v.report("function @%s has a nil block", f.Name)
				return v.result()
			}
			total += len(b.Insts)
			if total > lim.MaxInsts || len(b.Insts) > lim.MaxInsts {
				v.report("%s", ErrTooLarge.Error())
				return v.result()
			}
		}
	}
	v.gset, v.sset, v.fset = map[*Global]bool{}, map[*SpecConst]bool{}, map[*Func]bool{}
	for _, g := range m.Globals {
		v.gset[g] = true
	}
	for _, s := range m.Specs {
		v.sset[s] = true
	}
	for _, f := range m.Funcs {
		v.fset[f] = true
	}
	v.module()
	for _, f := range m.Funcs {
		v.function(f)
	}
	v.fn = nil
	v.recursion()
	return v.result()
}

func (v *verifier) result() error {
	if len(v.errs) == 0 {
		return nil
	}
	return &VerifyError{Errors: v.errs, Truncated: v.over}
}

func (v *verifier) owns(t *Type) bool { return v.m.Types.Owns(t) }

func (v *verifier) module() {
	m := v.m
	names := map[string]bool{}
	for i, g := range m.Globals {
		if g == nil {
			v.report("global %d is nil", i)
			continue
		}
		v.global(g)
		if g.Name == "" || names[g.Name] {
			v.report("global name %q is empty or repeated", g.Name)
		}
		names[g.Name] = true
	}
	fnames := map[string]bool{}
	inMod := map[*Func]bool{}
	for _, f := range m.Funcs {
		if f.Name == "" || fnames[f.Name] {
			v.report("function name %q is empty or repeated", f.Name)
		}
		fnames[f.Name] = true
		inMod[f] = true
	}
	ids := map[uint32]bool{}
	for _, s := range m.Specs {
		if s == nil || !v.owns(s.Ty) || !s.Ty.IsScalar() || s.Ty.Width > 32 && s.Ty.Kind != KBool {
			v.report("specialization constant must be a bool or 8..32-bit scalar of this module")
			continue
		}
		if ids[s.ID] {
			v.report("specialization constant id %d repeats", s.ID)
		}
		ids[s.ID] = true
	}
	en := map[string]bool{}
	for _, e := range m.Entries {
		if e == nil || e.Func == nil || !inMod[e.Func] {
			v.report("entry point refers to a function outside the module")
			continue
		}
		if e.Name == "" || en[e.Name] {
			v.report("entry point name %q is empty or repeated", e.Name)
		}
		en[e.Name] = true
		if e.Stage >= numStages || e.Depth >= numDepthModes {
			v.report("entry point %q has an unknown stage or depth mode", e.Name)
		}
		if e.Func.Ret.Kind != KVoid || len(e.Func.Params) != 0 {
			v.report("entry point %q must be a void function without parameters", e.Name)
		}
		if e.Stage == StageCompute {
			for _, d := range e.WorkgroupSize {
				if d < 1 || d > 1<<16 {
					v.report("entry point %q workgroup size must be 1..65536 per axis", e.Name)
					break
				}
			}
		}
	}
}

func stripDescriptorArrays(t *Type) *Type {
	for t.Kind == KArray {
		t = t.Elem
	}
	return t
}

func (v *verifier) global(g *Global) {
	if !v.owns(g.Pointee) || g.Ptr != v.m.Types.Pointer(g.Space, g.Pointee) {
		v.report("global @%s has a type from another table or a stale pointer type", g.Name)
		return
	}
	core := stripDescriptorArrays(g.Pointee)
	resource := g.Space == SpaceUniform || g.Space == SpaceStorage || g.Space == SpaceUniformConstant
	switch g.Space {
	case SpaceUniform, SpaceStorage, SpacePushConstant:
		if core.Kind != KStruct {
			v.report("global @%s in the %s space must hold a struct, has %s", g.Name, g.Space, g.Pointee)
		} else if !core.Layout {
			v.report("global @%s in the %s space needs an explicitly laid-out struct", g.Name, g.Space)
		}
		if g.Space == SpacePushConstant && g.Pointee.Kind != KStruct {
			v.report("push constant @%s must be a struct, not an array", g.Name)
		}
	case SpaceUniformConstant:
		if core.Kind != KImage && core.Kind != KSampler {
			v.report("global @%s in the handle space must be an image or sampler (or an array of them), has %s", g.Name, g.Pointee)
		}
	default:
		if g.Pointee.HasLayout() {
			v.report("global @%s in the %s space cannot have an explicit layout", g.Name, g.Space)
		}
	}
	if resource && (g.Set < 0 || g.Binding < 0) {
		v.report("resource @%s needs a set and a binding", g.Name)
	}
	if !resource && (g.Set >= 0 || g.Binding >= 0) {
		v.report("global @%s in the %s space cannot have a set or binding", g.Name, g.Space)
	}
	if g.Space == SpaceInput || g.Space == SpaceOutput {
		if (g.Location >= 0) == (g.BuiltIn != BuiltInNone) {
			v.report("stage variable @%s needs exactly one of a location or a built-in", g.Name)
		}
	} else if g.Location >= 0 || g.BuiltIn != BuiltInNone {
		v.report("global @%s in the %s space cannot have a location or built-in", g.Name, g.Space)
	}
	if g.BuiltIn >= numBuiltIns {
		v.report("global @%s has an unknown built-in", g.Name)
	}
	if g.Init != nil {
		if g.Space != SpacePrivate && g.Space != SpaceOutput {
			v.report("only private and output globals may have an initializer (@%s)", g.Name)
		} else if g.Init.Ty != g.Pointee {
			v.report("initializer of @%s has type %s, global holds %s", g.Name, g.Init.Ty, g.Pointee)
		} else {
			v.constant(g.Init, 0, new(int))
		}
	}
	v.layoutOf(g.Pointee, g.Name, 0)
}

// layoutOf checks the explicit layout inside t: offsets ascend without overlap, strides are at least
// the element size, matrices in a laid-out struct have a matrix stride, runtime arrays come last.
func (v *verifier) layoutOf(t *Type, who string, depth int) {
	if depth > MaxTypeDepth {
		return
	}
	switch t.Kind {
	case KArray:
		if t.Stride > 0 {
			if es := t.Elem.ByteSize(); es > t.Stride && es != 0 {
				v.report("array stride %d in @%s is smaller than its element (%d bytes)", t.Stride, who, es)
			}
		}
		v.layoutOf(t.Elem, who, depth+1)
	case KStruct:
		end := 0
		for i, f := range t.Fields {
			if f.Type.Kind == KArray && f.Type.N == 0 && i != len(t.Fields)-1 {
				v.report("runtime array member %q of %s must be last", f.Name, t.Name)
			}
			if t.Layout {
				if f.Offset < 0 {
					v.report("member %q of laid-out struct %s has no offset", f.Name, t.Name)
				} else if f.Offset < end {
					v.report("member %q of %s at offset %d overlaps the previous member (ends at %d)", f.Name, t.Name, f.Offset, end)
				}
				if f.Offset >= 0 {
					if sz := f.Type.ByteSize(); sz > 0 {
						end = f.Offset + sz
					} else {
						end = f.Offset
					}
				}
				if m := stripDescriptorArrays(f.Type); m.Kind == KMatrix && f.MatrixStride <= 0 {
					v.report("matrix member %q of %s needs a matrix stride", f.Name, t.Name)
				}
			}
			v.layoutOf(f.Type, who, depth+1)
		}
		if t.Layout && t.Size > 0 && end > t.Size {
			v.report("struct %s of @%s is %d bytes but its members reach %d", t.Name, who, t.Size, end)
		}
	}
}

func (v *verifier) constant(c *Const, depth int, budget *int) {
	if c == nil || !v.owns(c.Ty) {
		v.report("constant has a missing type or one from another table")
		return
	}
	*budget++
	if *budget > 1<<20 || depth > MaxTypeDepth+1 {
		v.report("constant is too large or deeply nested")
		return
	}
	t := c.Ty
	switch c.Kind {
	case ConstScalar:
		if !t.IsScalar() {
			v.report("scalar constant of non-scalar type %s", t)
		} else if c.Bits != maskBits(t, c.Bits) {
			v.report("constant bits %#x do not fit %s", c.Bits, t)
		}
	case ConstNull, ConstUndef:
		switch t.Kind {
		case KVoid, KPointer, KImage, KSampler:
			v.report("no null or undefined value of type %s", t)
		}
	case ConstComposite:
		var want []*Type
		switch t.Kind {
		case KVector:
			for i := 0; i < t.N; i++ {
				want = append(want, t.Elem)
			}
		case KMatrix:
			r := v.m.Types.RowType(t)
			for i := 0; i < t.Rows; i++ {
				want = append(want, r)
			}
		case KArray:
			if t.N == 0 || t.N > 1<<16 {
				v.report("constant array must have 1..65536 elements")
				return
			}
			for i := 0; i < t.N; i++ {
				want = append(want, t.Elem)
			}
		case KStruct:
			for _, f := range t.Fields {
				want = append(want, f.Type)
			}
		default:
			v.report("composite constant of type %s", t)
			return
		}
		if len(c.Elems) != len(want) {
			v.report("composite constant of %s has %d elements, wants %d", t, len(c.Elems), len(want))
			return
		}
		for i, e := range c.Elems {
			if e == nil || e.Ty != want[i] {
				v.report("composite constant element %d has the wrong type", i)
				return
			}
			v.constant(e, depth+1, budget)
		}
	default:
		v.report("unknown constant kind")
	}
}

func (v *verifier) function(f *Func) {
	v.fn, v.blk, v.ins = f, -1, -1
	m := v.m
	if !v.owns(f.Ret) {
		v.report("return type from another table")
		return
	}
	if f.Mod != m {
		v.report("function belongs to another module")
	}
	for i, p := range f.Params {
		if p == nil || !v.owns(p.Ty) || p.Ty.Kind == KVoid || p.Ty.Kind == KImage || p.Ty.Kind == KSampler ||
			p.Ty.Kind == KPointer && p.Ty.Space != SpaceFunction && p.Ty.Space != SpaceUniformConstant && p.Ty.Space != SpaceStorage || p.Index != i {
			v.report("parameter %d is nil, has a bad type (pointers must be in the function space) or a wrong index", i)
			return
		}
	}
	if len(f.Blocks) == 0 {
		v.report("function has no blocks")
		return
	}
	c := buildCFG(f)
	// instruction positions for in-block ordering
	pos := map[*Inst]int{}
	for bi, b := range f.Blocks {
		if b.Func != f {
			v.blk = bi
			v.report("block belongs to another function")
		}
		for ii, in := range b.Insts {
			if in == nil {
				v.blk, v.ins = bi, ii
				v.report("nil instruction")
				return
			}
			pos[in] = ii
		}
	}
	headers := map[*Block]*Block{}
	for bi, b := range f.Blocks {
		v.blk, v.ins = bi, -1
		v.shape(f, b, bi, c, pos)
		v.structure(f, b, bi, c, headers)
		// a block follows its dominator
		if c.order[bi] >= 0 && bi != 0 && c.idom[bi] > bi {
			v.report("block appears before its dominator bb%d", c.idom[bi])
		}
	}
	v.blk, v.ins = -1, -1
}

func (v *verifier) shape(f *Func, b *Block, bi int, c *cfg, pos map[*Inst]int) {
	m := v.m
	if len(b.Insts) == 0 {
		v.report("block is empty")
		return
	}
	for ii, in := range b.Insts {
		v.ins = ii
		if in.Block != b {
			v.report("instruction's parent link is wrong")
		}
		last := ii == len(b.Insts)-1
		if in.Op == OpInvalid || in.Op >= numOps {
			v.report("invalid opcode")
			continue
		}
		if in.Op.IsTerminator() != last {
			if last {
				v.report("block does not end in a terminator")
			} else {
				v.report("terminator %s is not last in its block", in.Op)
			}
		}
		if len(in.Args) > v.lim.MaxOperands || len(in.Targets) > v.lim.MaxOperands || len(in.Imm) > v.lim.MaxOperands {
			v.report("%s", ErrTooLarge.Error())
			continue
		}
		if in.Op == OpPhi {
			for _, p := range b.Insts[:ii] {
				if p.Op != OpPhi {
					v.report("phi after a non-phi instruction")
					break
				}
			}
			if bi == 0 {
				v.report("entry block cannot have phis")
			}
		}
		if in.Op == OpAlloca && bi != 0 {
			v.report("alloca outside the entry block")
		}
		if in.Ty == nil || !v.owns(in.Ty) && in.Ty != m.Types.Invalid {
			v.report("result type is missing or from another table")
			continue
		}
		okOperands := true
		for ai, a := range in.Args {
			if !v.operand(f, b, bi, ii, a, pos, c, in, ai) {
				okOperands = false
			}
		}
		for _, t := range in.Targets {
			switch {
			case t == nil || t.Func != f:
				v.report("branch target is missing or in another function")
				okOperands = false
			case t == f.Blocks[0] && in.Op != OpPhi:
				v.report("branch to the entry block")
				okOperands = false
			}
		}
		if in.Callee != nil && in.Op != OpCall {
			v.report("only call has a callee")
		}
		if in.Op == OpCall && !v.calleeInModule(in.Callee) {
			v.report("callee is not in this module")
			okOperands = false
		}
		if !okOperands {
			continue
		}
		want, err := m.Infer(in)
		if err != nil {
			v.report("%v", err)
			continue
		}
		if in.Ty != want {
			v.report("%s has type %s, expected %s", in.Op, in.Ty, want)
		}
		if in.Op == OpRet {
			switch {
			case f.Ret.Kind == KVoid && len(in.Args) != 0:
				v.report("void function returns a value")
			case f.Ret.Kind != KVoid && (len(in.Args) != 1 || in.Args[0].Type() != f.Ret):
				v.report("return value does not match the return type %s", f.Ret)
			}
		}
		if in.Op == OpPhi && c.order[bi] >= 0 {
			v.phiPreds(b, bi, in, c)
		}
	}
}

func (v *verifier) calleeInModule(c *Func) bool {
	return c != nil && v.fset[c]
}

func (v *verifier) phiPreds(b *Block, bi int, in *Inst, c *cfg) {
	want := map[*Block]bool{}
	for _, p := range c.preds[bi] {
		want[b.Func.Blocks[p]] = true
	}
	got := map[*Block]bool{}
	for _, t := range in.Targets {
		if got[t] {
			v.report("phi names predecessor %s twice", t.Name)
		}
		got[t] = true
		if !want[t] {
			v.report("phi names %s, which does not branch here", t.Name)
		}
	}
	for t := range want {
		if !got[t] {
			v.report("phi lacks an incoming value from predecessor %s", t.Name)
			break
		}
	}
}

func (v *verifier) operand(f *Func, b *Block, bi, ii int, a Value, pos map[*Inst]int, c *cfg, user *Inst, ai int) bool {
	switch x := a.(type) {
	case nil:
		v.report("operand %d is nil", ai)
	case *Const:
		if x == nil || !v.owns(x.Ty) {
			v.report("constant operand %d is nil or has a type from another table", ai)
			return false
		}
		v.constant(x, 0, new(int))
		return true
	case *SpecConst:
		if v.sset[x] {
			return true
		}
		v.report("operand %d is a specialization constant outside the module", ai)
	case *Param:
		if x != nil && x.Index >= 0 && x.Index < len(f.Params) && f.Params[x.Index] == x {
			return true
		}
		v.report("operand %d is a parameter of another function", ai)
	case *Global:
		if v.gset[x] {
			return true
		}
		v.report("operand %d is a global outside the module", ai)
	case *Inst:
		if x == nil || x.Block == nil || x.Block.Func != f {
			v.report("operand %d is an instruction of another function", ai)
			return false
		}
		di, ok := c.index[x.Block]
		if !ok {
			v.report("operand %d belongs to a block outside the function", ai)
			return false
		}
		if p, ok := pos[x]; !ok || x.Block.Insts[p] != x {
			v.report("operand %d is not in its block", ai)
			return false
		}
		if !x.HasValue() {
			v.report("operand %d is an instruction without a value", ai)
			return false
		}
		if c.order[bi] < 0 || c.order[di] < 0 {
			return true // unreachable code is not checked for dominance
		}
		if user.Op == OpPhi {
			if ai < len(user.Targets) {
				pb, ok := c.index[user.Targets[ai]]
				if ok && c.order[pb] >= 0 && !c.dominates(di, pb) {
					v.report("phi incoming %d is not available at the end of %s", ai, user.Targets[ai].Name)
					return false
				}
			}
			return true
		}
		if di == bi {
			if pos[x] >= ii {
				v.report("operand %d is used before its definition", ai)
				return false
			}
		} else if !c.dominates(di, bi) {
			v.report("operand %d does not dominate its use", ai)
			return false
		}
		return true
	default:
		v.report("operand %d has an unknown kind", ai)
	}
	return false
}

func (v *verifier) structure(f *Func, b *Block, bi int, c *cfg, headers map[*Block]*Block) {
	v.ins = -1
	t := b.Terminator()
	if b.Hint >= numHints {
		v.report("unknown control hint")
	}
	if b.Structure == StructNone {
		if b.Merge != nil || b.Continue != nil {
			v.report("a block that heads no construct names a merge or continue block")
		}
		return
	}
	in := func(x *Block) bool { return x != nil && x.Func == f }
	if !in(b.Merge) || b.Merge == b || b.Merge == f.Blocks[0] {
		v.report("construct needs a merge block in this function, other than the header and the entry")
		return
	}
	if o, dup := headers[b.Merge]; dup {
		v.report("block %s is already the merge or continue block of %s", b.Merge.Name, o.Name)
	}
	headers[b.Merge] = b
	switch b.Structure {
	case StructSelection:
		if b.Continue != nil {
			v.report("a selection has no continue block")
		}
		if t == nil || (t.Op != OpCondBr && t.Op != OpSwitch) {
			v.report("a selection header must end in condbr or switch")
		}
	case StructLoop:
		if !in(b.Continue) || b.Continue == b || b.Continue == b.Merge {
			v.report("a loop needs a continue block in this function, distinct from header and merge")
			return
		}
		if t == nil || t.Op != OpBr {
			v.report("a loop header must end in br")
		}
		if ct := b.Continue.Terminator(); ct == nil || ct.Op != OpBr || len(ct.Targets) != 1 || ct.Targets[0] != b {
			v.report("the continue block %s must end in a branch back to the header", b.Continue.Name)
		}
		if h, dup := headers[b.Continue]; dup {
			v.report("block %s is already the merge or continue block of %s", b.Continue.Name, h.Name)
		}
		headers[b.Continue] = b
	default:
		v.report("unknown structure")
		return
	}
	if c.order[bi] >= 0 {
		for _, x := range []*Block{b.Merge, b.Continue} {
			if x == nil {
				continue
			}
			xi := c.index[x]
			if c.order[xi] >= 0 && !c.dominates(bi, xi) {
				v.report("header does not dominate %s", x.Name)
			}
		}
	}
}

// recursion reports call cycles; passes and back ends assume the call graph is acyclic.
func (v *verifier) recursion() {
	state := map[*Func]uint8{} // 1 = on stack, 2 = done
	type fr struct {
		f    *Func
		next int
		cal  []*Func
	}
	callees := func(f *Func) []*Func {
		var out []*Func
		seen := map[*Func]bool{}
		for _, b := range f.Blocks {
			for _, in := range b.Insts {
				if in != nil && in.Op == OpCall && in.Callee != nil && !seen[in.Callee] {
					seen[in.Callee] = true
					out = append(out, in.Callee)
				}
			}
		}
		return out
	}
	for _, root := range v.m.Funcs {
		if state[root] != 0 {
			continue
		}
		stack := []fr{{root, 0, callees(root)}}
		state[root] = 1
		for len(stack) > 0 {
			top := &stack[len(stack)-1]
			if top.next < len(top.cal) {
				c := top.cal[top.next]
				top.next++
				switch state[c] {
				case 1:
					v.report("recursive call: @%s calls @%s", top.f.Name, c.Name)
				case 0:
					state[c] = 1
					stack = append(stack, fr{c, 0, callees(c)})
				}
				continue
			}
			state[top.f] = 2
			stack = stack[:len(stack)-1]
		}
	}
}
