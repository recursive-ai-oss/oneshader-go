package msl

import (
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/ir"
)

type constructKind uint8

const (
	cLoop constructKind = iota
	cSwitch
)

// construct is an enclosing loop or switch while its body is being written.
type construct struct {
	kind          constructKind
	header, merge *ir.Block
	cont          *ir.Block
	flag          string       // bool set by a break that leaves this construct from inside a nested one
	propagate     []*construct // constructs whose flagged break passes through this one
	// switch only
	arms    map[*ir.Block]bool
	curArm  *ir.Block
	fell    *ir.Block
	selNest int
}

// postdom holds immediate post-dominators of a function's blocks; a nil entry means the virtual exit.
type postdom struct {
	ip map[*ir.Block]*ir.Block
}

func buildPostdom(f *ir.Func) *postdom {
	n := len(f.Blocks)
	idx := make(map[*ir.Block]int, n)
	for i, b := range f.Blocks {
		idx[b] = i
	}
	exit := n
	succ := make([][]int, n+1)
	pred := make([][]int, n+1)
	for i, b := range f.Blocks {
		ss := b.Successors()
		if len(ss) == 0 {
			succ[i] = append(succ[i], exit)
			pred[exit] = append(pred[exit], i)
		}
		for _, s := range ss {
			if j, ok := idx[s]; ok {
				succ[i] = append(succ[i], j)
				pred[j] = append(pred[j], i)
			}
		}
	}
	// Reverse graph: successors of x are pred[x]; DFS from exit for a post-order.
	order := make([]int, n+1)
	for i := range order {
		order[i] = -1
	}
	var post []int
	seen := make([]bool, n+1)
	type frame struct{ b, next int }
	stack := []frame{{exit, 0}}
	seen[exit] = true
	for len(stack) > 0 {
		top := &stack[len(stack)-1]
		if top.next < len(pred[top.b]) {
			s := pred[top.b][top.next]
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
	rpo := make([]int, 0, len(post))
	for i := len(post) - 1; i >= 0; i-- {
		order[post[i]] = len(rpo)
		rpo = append(rpo, post[i])
	}
	idom := make([]int, n+1)
	for i := range idom {
		idom[i] = -1
	}
	idom[exit] = exit
	intersect := func(a, b int) int {
		for a != b {
			for order[a] > order[b] {
				a = idom[a]
			}
			for order[b] > order[a] {
				b = idom[b]
			}
		}
		return a
	}
	for changed := true; changed; {
		changed = false
		for _, b := range rpo[1:] {
			nd := -1
			for _, p := range succ[b] { // predecessors in the reverse graph
				if idom[p] < 0 {
					continue
				}
				if nd < 0 {
					nd = p
				} else {
					nd = intersect(nd, p)
				}
			}
			if nd != idom[b] {
				idom[b] = nd
				changed = true
			}
		}
	}
	pd := &postdom{ip: make(map[*ir.Block]*ir.Block, n)}
	for i, b := range f.Blocks {
		if idom[i] >= 0 && idom[i] != exit {
			pd.ip[b] = f.Blocks[idom[i]]
		}
	}
	return pd
}

func (f *fn) predCount() {
	f.preds = map[*ir.Block]int{}
	for _, b := range f.f.Blocks {
		for _, s := range b.Successors() {
			f.preds[s]++
		}
	}
}

func (f *fn) step() bool {
	f.steps++
	if f.steps > 64*len(f.f.Blocks)+4096 {
		f.u.fail(CodeInvalid, f.u.curPos, "control flow is too complex to rebuild")
	}
	return f.u.err == nil
}

// jumpFor reports whether reaching b is a break or continue of an enclosing construct.
func (f *fn) jumpFor(b *ir.Block) bool {
	for i := len(f.cstack) - 1; i >= 0; i-- {
		k := f.cstack[i]
		if b == k.merge {
			return true
		}
		if k.kind == cLoop && (b == k.cont || b == k.header) {
			return true
		}
	}
	return false
}

// emitJump writes the break or continue that reaches b.
func (f *fn) emitJump(b *ir.Block) {
	for i := len(f.cstack) - 1; i >= 0; i-- {
		k := f.cstack[i]
		if b == k.merge {
			if i == len(f.cstack)-1 {
				f.ln("break;")
				return
			}
			// Metal has no goto: leave the nested constructs one by one through a flag.
			if k.flag == "" {
				f.labels++
				k.flag = "brk" + strconv.Itoa(f.labels)
				f.decls = append(f.decls, "bool "+k.flag+";")
			}
			f.ln("%s = true;", k.flag)
			f.ln("break;")
			for j := i + 1; j < len(f.cstack); j++ {
				found := false
				for _, p := range f.cstack[j].propagate {
					found = found || p == k
				}
				if !found {
					f.cstack[j].propagate = append(f.cstack[j].propagate, k)
				}
			}
			return
		}
		if k.kind == cLoop && (b == k.cont || b == k.header) {
			// the innermost loop only: C++ continue reaches no other
			for j := len(f.cstack) - 1; j > i; j-- {
				if f.cstack[j].kind == cLoop {
					f.u.unsupported(f.u.curPos, "a jump out of several nested loops at once; restructure the loop with a flag")
					return
				}
			}
			if b == k.cont && k.cont != k.header {
				f.inlineCont(i)
			}
			f.ln("continue;")
			return
		}
	}
	f.u.fail(CodeInternal, f.u.curPos, "jump target is not an enclosing construct")
}

// inlineCont writes the loop's continue block before a continue; the block ends with the back edge.
func (f *fn) inlineCont(i int) {
	save, nest := f.cstack, f.selNest
	k := f.cstack[i]
	f.cstack = f.cstack[:i+1]
	f.walkX(k.cont, k.header, true)
	f.cstack, f.selNest = save, nest
}

// edge writes the phi copies for the edge from -> to.
func (f *fn) edge(from, to *ir.Block) {
	var phis []*ir.Inst
	for _, in := range to.Insts {
		if in.Op != ir.OpPhi {
			break
		}
		phis = append(phis, in)
	}
	if len(phis) == 0 {
		return
	}
	type cp struct {
		dst *ir.Inst
		src ir.Value
	}
	var cps []cp
	for _, p := range phis {
		for i, t := range p.Targets {
			if t == from && i < len(p.Args) {
				if p.Args[i] != ir.Value(p) {
					cps = append(cps, cp{p, p.Args[i]})
				}
				break
			}
		}
	}
	if len(cps) == 0 {
		return
	}
	// A copy whose source is another phi of this block would read an overwritten value: go through temporaries.
	swap := false
	if len(cps) > 1 {
		for _, c := range cps {
			if s, ok := c.src.(*ir.Inst); ok && s.Op == ir.OpPhi && s.Block == to {
				swap = true
			}
		}
	}
	if !swap {
		for _, c := range cps {
			f.ln("%s = %s;", f.declare(c.dst), f.val(c.src))
		}
		return
	}
	tmps := make([]string, len(cps))
	for i, c := range cps {
		tmps[i] = f.temp(c.dst.Ty)
		f.ln("%s = %s;", tmps[i], f.val(c.src))
	}
	for i, c := range cps {
		f.ln("%s = %s;", f.declare(c.dst), tmps[i])
	}
}

// walk writes blocks from cur until control reaches stop (which is not written).
func (f *fn) walk(cur, stop *ir.Block) { f.walkX(cur, stop, false) }

// walkX is walk; first says the first block is written even if it is a jump target (the continue block
// being repeated before a continue).
func (f *fn) walkX(cur, stop *ir.Block, first bool) {
	f.depth++
	defer func() { f.depth-- }()
	if f.depth > maxNesting {
		f.u.fail(CodeInvalid, f.u.curPos, "control flow nests more than %d levels", maxNesting)
		return
	}
	for cur != nil && f.step() {
		if cur == stop {
			return
		}
		if len(f.cstack) > 0 {
			if top := f.cstack[len(f.cstack)-1]; top.kind == cSwitch && top.arms[cur] && cur != top.curArm && cur != top.merge {
				if f.selNest != top.selNest {
					f.u.unsupported(f.u.curPos, "a switch case that falls through from inside a nested branch")
					return
				}
				top.fell = cur
				return
			}
		}
		if f.jumpFor(cur) && !first {
			f.emitJump(cur)
			return
		}
		first = false
		if cur.Structure == ir.StructLoop && cur.Merge != nil {
			cur = f.loop(cur)
			continue
		}
		cur = f.block(cur, stop)
	}
}

// block writes one block's instructions and terminator and returns where control continues.
func (f *fn) block(b, stop *ir.Block) *ir.Block {
	for _, in := range b.Insts {
		if in.Op == ir.OpPhi || in.Op.IsTerminator() {
			continue
		}
		f.inst(in)
	}
	t := b.Terminator()
	if t == nil {
		f.u.fail(CodeInvalid, f.u.curPos, "block %s has no terminator", b.Name)
		return nil
	}
	f.u.curPos = t.Pos
	switch t.Op {
	case ir.OpBr:
		f.edge(b, t.Targets[0])
		return t.Targets[0]
	case ir.OpCondBr:
		return f.branch(b, t, stop)
	case ir.OpSwitch:
		return f.switchStmt(b, t, stop)
	case ir.OpRet:
		f.linePos(t.Pos)
		f.ret(t)
	case ir.OpKill:
		f.linePos(t.Pos)
		f.ln("discard_fragment();")
		f.retDefault()
	case ir.OpUnreachable:
		f.ln("__builtin_unreachable();")
	}
	return nil
}

func (f *fn) selMerge(b *ir.Block) (m *ir.Block, marked bool) {
	if b.Structure == ir.StructSelection && b.Merge != nil {
		return b.Merge, true
	}
	return f.pd.ip[b], false
}

func (f *fn) arm(from, to, stop *ir.Block) string {
	f.ind++
	f.selNest++
	s := f.capture(func() {
		f.edge(from, to)
		f.walk(to, stop)
	})
	f.selNest--
	f.ind--
	return s
}

func (f *fn) branch(b *ir.Block, t *ir.Inst, stop *ir.Block) *ir.Block {
	c := f.val(t.Args[0])
	T, F := t.Targets[0], t.Targets[1]
	m, marked := f.selMerge(b)
	mJump := m != nil && m != stop && f.jumpFor(m)
	if !marked && m != nil && mJump {
		// An early exit: one arm leaves the loop or switch, the other carries on in this region.
		switch {
		case f.jumpFor(T):
			f.ln("if (%s) {", c)
			f.ind++
			f.edge(b, T)
			f.walk(T, stop)
			f.ind--
			f.ln("}")
			f.edge(b, F)
			return F
		case f.jumpFor(F):
			f.ln("if (!(%s)) {", c)
			f.ind++
			f.edge(b, F)
			f.walk(F, stop)
			f.ind--
			f.ln("}")
			f.edge(b, T)
			return T
		}
		m = nil
	}
	armStop := m
	if m == nil {
		armStop = stop
	}
	thenS := f.arm(b, T, armStop)
	elseS := f.arm(b, F, armStop)
	switch {
	case thenS == "" && elseS == "":
	case elseS == "":
		f.ln("if (%s) {", c)
		f.buf.WriteString(thenS)
		f.ln("}")
	case thenS == "":
		f.ln("if (!(%s)) {", c)
		f.buf.WriteString(elseS)
		f.ln("}")
	default:
		f.ln("if (%s) {", c)
		f.buf.WriteString(thenS)
		f.ln("} else {")
		f.buf.WriteString(elseS)
		f.ln("}")
	}
	if m != nil && f.preds[m] == 0 {
		return nil
	}
	return m
}

type switchArm struct {
	blk   *ir.Block
	cases []int64
	def   bool
	pre   string // the phi copies of the jump from the switch
	text  string
	fell  *ir.Block
}

func (f *fn) switchStmt(b *ir.Block, t *ir.Inst, stop *ir.Block) *ir.Block {
	sel := t.Args[0]
	st := sel.Type()
	if st.Kind != ir.KInt || st.Width > 32 {
		f.u.unsupported(t.Pos, "switch on %s; Metal switches on 32-bit integers", st)
		return nil
	}
	m, _ := f.selMerge(b)
	var arms []*switchArm
	find := func(blk *ir.Block) *switchArm {
		for _, a := range arms {
			if a.blk == blk {
				return a
			}
		}
		a := &switchArm{blk: blk}
		arms = append(arms, a)
		return a
	}
	find(t.Targets[0]).def = true
	for i, c := range t.Imm {
		a := find(t.Targets[i+1])
		a.cases = append(a.cases, c)
	}
	k := &construct{kind: cSwitch, merge: m, arms: map[*ir.Block]bool{}}
	for _, a := range arms {
		if a.blk != m {
			k.arms[a.blk] = true
		}
	}
	// the construct's merge may be unknown (every arm returns); arms then run to their own ends
	f.cstack = append(f.cstack, k)
	k.selNest = f.selNest + 1
	for _, a := range arms {
		k.curArm, k.fell = a.blk, nil
		f.ind++
		f.selNest++
		a.pre = f.capture(func() { f.edge(b, a.blk) })
		a.text = f.capture(func() {
			if a.blk != m {
				f.walk(a.blk, m)
			}
		})
		f.selNest--
		f.ind--
		a.fell = k.fell
	}
	f.cstack = f.cstack[:len(f.cstack)-1]
	// Order the arms so that a case that falls through is followed by its successor.
	falls := map[*switchArm]int{}
	for _, a := range arms {
		if a.fell != nil {
			for _, o := range arms {
				if o.blk == a.fell {
					falls[o]++
				}
			}
		}
	}
	var order []*switchArm
	placed := map[*switchArm]bool{}
	for _, head := range arms {
		if falls[head] > 1 {
			f.u.unsupported(t.Pos, "a switch case that is reached by falling through from two cases")
			return nil
		}
		if falls[head] == 1 {
			continue
		}
		for cur := head; cur != nil; {
			placed[cur] = true
			order = append(order, cur)
			var next *switchArm
			if cur.fell != nil {
				for _, o := range arms {
					if o.blk == cur.fell {
						next = o
					}
				}
			}
			cur = next
		}
	}
	if len(order) != len(arms) {
		f.u.unsupported(t.Pos, "switch cases that fall through in a cycle")
		return nil
	}
	if k.flag != "" {
		f.ln("%s = false;", k.flag)
	}
	// A case that another case falls into must not copy its phi values on entry: that would overwrite what
	// the case above left. The copies for the jump from the switch run before it instead; each case owns its
	// own variables, so they cannot clash.
	for _, a := range order {
		if falls[a] == 1 && a.pre != "" {
			f.buf.WriteString(dedent(a.pre))
			a.pre = ""
		}
	}
	f.ln("switch (%s) {", f.val(sel))
	for _, a := range order {
		emptyDefault := a.blk == m && a.pre == "" && a.text == "" && len(a.cases) == 0
		if emptyDefault {
			continue
		}
		for _, c := range a.cases {
			f.ln("case %s:", f.u.scalarLit(st, uint64(c)))
		}
		if a.def {
			f.ln("default:")
		}
		f.ln("{")
		f.buf.WriteString(a.pre)
		f.buf.WriteString(a.text)
		if a.fell == nil {
			f.ind++
			f.ln("break;")
			f.ind--
		}
		f.ln("}")
	}
	f.ln("}")
	f.propagateBreaks(k)
	if m != nil && f.preds[m] == 0 {
		return nil
	}
	return m
}

// propagateBreaks writes, after construct k closes, the checks that carry a flagged break outward.
func (f *fn) propagateBreaks(k *construct) {
	for _, p := range k.propagate {
		f.ln("if (%s) {", p.flag)
		f.ind++
		f.ln("break;")
		f.ind--
		f.ln("}")
	}
}

// loop writes a loop whose header is h and returns the block after it.
func (f *fn) loop(h *ir.Block) *ir.Block {
	t := h.Terminator()
	if t == nil || t.Op != ir.OpBr {
		f.u.fail(CodeInvalid, f.u.curPos, "loop header %s must end in a branch", h.Name)
		return nil
	}
	k := &construct{kind: cLoop, header: h, merge: h.Merge, cont: h.Continue}
	f.ind++
	f.cstack = append(f.cstack, k)
	f.lastPos = ir.Pos{}
	body := f.capture(func() {
		for _, in := range h.Insts {
			if in.Op == ir.OpPhi || in.Op.IsTerminator() {
				continue
			}
			f.inst(in)
		}
		f.edge(h, t.Targets[0])
		f.walk(t.Targets[0], nil)
	})
	f.cstack = f.cstack[:len(f.cstack)-1]
	tail := "\n" + strings.Repeat("    ", f.ind) + "continue;\n"
	if strings.HasSuffix("\n"+body, tail) {
		body = body[:len(body)-len(tail)+1]
	}
	f.ind--
	if k.flag != "" {
		f.ln("%s = false;", k.flag)
	}
	f.ln("while (true) {")
	f.buf.WriteString(body)
	f.ln("}")
	f.propagateBreaks(k)
	f.lastPos = ir.Pos{}
	m := h.Merge
	if m != nil && f.preds[m] == 0 {
		return nil
	}
	return m
}

// dedent removes one level of indentation (four spaces) from every line of s.
func dedent(s string) string {
	lines := strings.SplitAfter(s, "\n")
	for i, l := range lines {
		lines[i] = strings.TrimPrefix(l, "    ")
	}
	return strings.Join(lines, "")
}
