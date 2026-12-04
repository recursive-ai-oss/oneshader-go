package opt

import (
	"recursiveai.org/go/oneshader/ir"
)

// fctx holds the control-flow facts of one function. Edges count every block, reachable or not, because
// the verifier checks phi nodes against all predecessors; dominance uses reachable blocks only. It is
// rebuilt after any pass that changes the block graph.
type fctx struct {
	f     *ir.Func
	idx   map[*ir.Block]int
	succs [][]int // distinct successors in terminator order
	preds [][]int // distinct predecessors in block order
	rpo   []int
	order []int // position in rpo, -1 when unreachable
	idom  []int
	kids  [][]int // dominator-tree children in block order
	tin   []int
	tout  []int
}

func newFctx(f *ir.Func) *fctx {
	n := len(f.Blocks)
	c := &fctx{f: f, idx: make(map[*ir.Block]int, n), succs: make([][]int, n), preds: make([][]int, n),
		order: make([]int, n), idom: make([]int, n), kids: make([][]int, n)}
	for i, b := range f.Blocks {
		c.idx[b] = i
		c.order[i] = -1
		c.idom[i] = -1
	}
	for i, b := range f.Blocks {
		for _, s := range b.Successors() {
			j, ok := c.idx[s]
			if !ok || containsInt(c.succs[i], j) {
				continue
			}
			c.succs[i] = append(c.succs[i], j)
			c.preds[j] = append(c.preds[j], i)
		}
	}
	if n == 0 {
		return c
	}
	seen := make([]bool, n)
	type frame struct{ b, next int }
	stack := []frame{{0, 0}}
	seen[0] = true
	var post []int
	for len(stack) > 0 {
		top := &stack[len(stack)-1]
		if top.next < len(c.succs[top.b]) {
			s := c.succs[top.b][top.next]
			top.next++
			if !seen[s] {
				seen[s] = true
				stack = append(stack, frame{s, 0})
			}
			continue
		}
		post = append(post, top.b)
		stack = stack[:len(stack)-1]
	}
	for i := len(post) - 1; i >= 0; i-- {
		c.order[post[i]] = len(c.rpo)
		c.rpo = append(c.rpo, post[i])
	}
	c.idom[0] = 0
	for changed := true; changed; {
		changed = false
		for _, b := range c.rpo[1:] {
			nd := -1
			for _, p := range c.preds[b] {
				if c.idom[p] < 0 {
					continue
				}
				if nd < 0 {
					nd = p
				} else {
					nd = c.intersect(nd, p)
				}
			}
			if nd != c.idom[b] {
				c.idom[b] = nd
				changed = true
			}
		}
	}
	for _, b := range c.rpo[1:] {
		c.kids[c.idom[b]] = append(c.kids[c.idom[b]], b)
	}
	c.tin, c.tout = make([]int, n), make([]int, n)
	clock := 0
	type fr struct{ b, next int }
	st := []fr{{0, 0}}
	c.tin[0] = clock
	clock++
	for len(st) > 0 {
		top := &st[len(st)-1]
		if top.next < len(c.kids[top.b]) {
			k := c.kids[top.b][top.next]
			top.next++
			c.tin[k] = clock
			clock++
			st = append(st, fr{k, 0})
			continue
		}
		c.tout[top.b] = clock
		clock++
		st = st[:len(st)-1]
	}
	return c
}

// dominates reports whether block a dominates block b; both must be reachable.
func (c *fctx) dominates(a, b int) bool { return c.tin[a] <= c.tin[b] && c.tout[b] <= c.tout[a] }

// region returns the blocks inside the construct headed by block h: reachable from h without leaving the
// subtree h dominates, without crossing h's merge block and without reaching the merge or continue
// block of a construct that encloses h (branches there leave the construct).
func (c *fctx) region(h int) []bool {
	f := c.f
	n := len(f.Blocks)
	stop := make([]bool, n)
	if m := f.Blocks[h].Merge; m != nil {
		stop[c.idx[m]] = true
	}
	for e, eb := range f.Blocks {
		if e == h || !c.reachable(e) || eb.Structure == ir.StructNone || !c.dominates(e, h) {
			continue
		}
		if eb.Merge != nil {
			stop[c.idx[eb.Merge]] = true
		}
		if eb.Continue != nil {
			stop[c.idx[eb.Continue]] = true
		}
	}
	seen := make([]bool, n)
	seen[h] = true
	work := []int{h}
	for len(work) > 0 {
		x := work[len(work)-1]
		work = work[:len(work)-1]
		for _, s := range c.succs[x] {
			if !seen[s] && !stop[s] && c.reachable(s) && c.dominates(h, s) {
				seen[s] = true
				work = append(work, s)
			}
		}
	}
	return seen
}

func (c *fctx) intersect(a, b int) int {
	for a != b {
		for c.order[a] > c.order[b] {
			a = c.idom[a]
		}
		for c.order[b] > c.order[a] {
			b = c.idom[b]
		}
	}
	return a
}

func (c *fctx) reachable(b int) bool { return c.order[b] >= 0 }

// frontiers returns each block's dominance frontier (reachable blocks only), in discovery order.
func (c *fctx) frontiers() [][]int {
	df := make([][]int, len(c.f.Blocks))
	for _, b := range c.rpo {
		var ps []int
		for _, p := range c.preds[b] {
			if c.reachable(p) {
				ps = append(ps, p)
			}
		}
		if len(ps) < 2 {
			continue
		}
		for _, p := range ps {
			for r := p; r != c.idom[b]; r = c.idom[r] {
				if !containsInt(df[r], b) {
					df[r] = append(df[r], b)
				}
			}
		}
	}
	return df
}

func containsInt(s []int, v int) bool {
	for _, x := range s {
		if x == v {
			return true
		}
	}
	return false
}

// resolve follows a replacement chain to the final value.
func resolve(repl map[*ir.Inst]ir.Value, v ir.Value) ir.Value {
	for n := 0; n <= len(repl); n++ {
		in, ok := v.(*ir.Inst)
		if !ok {
			return v
		}
		r, ok := repl[in]
		if !ok {
			return v
		}
		v = r
	}
	return v
}

// replaceUses rewrites every operand of f that names a key of repl.
func replaceUses(f *ir.Func, repl map[*ir.Inst]ir.Value) {
	if len(repl) == 0 {
		return
	}
	for _, b := range f.Blocks {
		for _, in := range b.Insts {
			for i, a := range in.Args {
				if x, ok := a.(*ir.Inst); ok {
					if _, hit := repl[x]; hit {
						in.Args[i] = resolve(repl, a)
					}
				}
			}
		}
	}
}

// removeInsts drops the instructions in dead from their blocks and returns how many went.
func removeInsts(f *ir.Func, dead map[*ir.Inst]bool) int {
	n := 0
	for _, b := range f.Blocks {
		out := b.Insts[:0]
		for _, in := range b.Insts {
			if dead[in] {
				n++
				continue
			}
			out = append(out, in)
		}
		for i := len(out); i < len(b.Insts); i++ {
			b.Insts[i] = nil
		}
		b.Insts = out
	}
	return n
}

// isPure reports whether an unused instruction can simply be removed: it writes nothing and has no
// effect on other invocations.
func isPure(in *ir.Inst) bool {
	switch in.Op {
	case ir.OpAlloca, ir.OpLoad, ir.OpAccessChain,
		ir.OpAdd, ir.OpSub, ir.OpMul, ir.OpDiv, ir.OpRem, ir.OpNeg, ir.OpAnd, ir.OpOr, ir.OpXor, ir.OpNot, ir.OpShl, ir.OpShr,
		ir.OpMatMul, ir.OpTranspose, ir.OpDot, ir.OpEq, ir.OpNe, ir.OpLt, ir.OpLe, ir.OpGt, ir.OpGe, ir.OpSelect, ir.OpAny, ir.OpAll,
		ir.OpConvert, ir.OpBitcast, ir.OpConstruct, ir.OpExtract, ir.OpInsert, ir.OpExtractDyn, ir.OpInsertDyn, ir.OpShuffle,
		ir.OpIntrinsic, ir.OpDerivative,
		ir.OpTexSample, ir.OpTexSampleBias, ir.OpTexSampleLevel, ir.OpTexSampleGrad, ir.OpTexSampleCmp, ir.OpTexSampleCmpLvl0,
		ir.OpTexGather, ir.OpBufferLength, ir.OpTexGatherCmp, ir.OpTexQueryLod, ir.OpTexLoad, ir.OpTexQuerySize, ir.OpTexQueryLevels, ir.OpTexQuerySamples,
		ir.OpCoopLength, ir.OpCoopMulAdd, ir.OpPhi: // OpCoopLoad stays: a subgroup-wide load is kept even when its matrix is unused
		return true
	}
	return false
}

// constOf returns v as a constant, or nil.
func constOf(v ir.Value) *ir.Const {
	c, _ := v.(*ir.Const)
	return c
}

// components reads the component bits of a scalar or vector constant made of scalars and nulls.
func components(c *ir.Const) ([]uint64, bool) {
	if c == nil {
		return nil, false
	}
	t := c.Ty
	n := t.Components()
	if !(t.IsScalar() || t.Kind == ir.KVector) {
		return nil, false
	}
	switch c.Kind {
	case ir.ConstNull:
		return make([]uint64, n), true
	case ir.ConstScalar:
		return []uint64{c.Bits}, true
	case ir.ConstComposite:
		if len(c.Elems) != n {
			return nil, false
		}
		out := make([]uint64, n)
		for i, e := range c.Elems {
			if e.Ty != t.Elem {
				return nil, false
			}
			switch e.Kind {
			case ir.ConstScalar:
				out[i] = e.Bits
			case ir.ConstNull:
			default:
				return nil, false
			}
		}
		return out, true
	}
	return nil, false
}

// mkConst builds a scalar or vector constant of type t from component bits.
func mkConst(m *ir.Module, t *ir.Type, bits []uint64) *ir.Const {
	if t.Kind != ir.KVector {
		return m.ScalarConst(t, bits[0])
	}
	el := make([]*ir.Const, len(bits))
	for i, b := range bits {
		el[i] = m.ScalarConst(t.Elem, b)
	}
	return m.Composite(t, el...)
}

// splat returns the single value every component of c shares, when there is one.
func splat(c *ir.Const) (uint64, bool) {
	bits, ok := components(c)
	if !ok {
		return 0, false
	}
	for _, b := range bits[1:] {
		if b != bits[0] {
			return 0, false
		}
	}
	return bits[0], true
}

// allOnes is the all-ones pattern of a scalar type.
func allOnes(t *ir.Type) uint64 { return optMask(t, ^uint64(0)) }

// sameValue reports whether two operands are the same value for the purposes of folding.
func sameValue(a, b ir.Value) bool {
	if a == b {
		return true
	}
	ca, cb := constOf(a), constOf(b)
	if ca == nil || cb == nil || ca.Ty != cb.Ty {
		return false
	}
	x, ok1 := components(ca)
	y, ok2 := components(cb)
	if !ok1 || !ok2 || len(x) != len(y) {
		return false
	}
	for i := range x {
		if x[i] != y[i] {
			return false
		}
	}
	return true
}
