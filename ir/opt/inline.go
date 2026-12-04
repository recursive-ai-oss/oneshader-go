package opt

import "recursiveai.org/go/oneshader/ir"

func instCount(f *ir.Func) int {
	n := 0
	for _, b := range f.Blocks {
		n += len(b.Insts)
	}
	return n
}

// callOrder lists the functions callees first. The verifier rejects recursion, so the call graph is a
// DAG; the walk is iterative and visits each function once.
func callOrder(m *ir.Module) []*ir.Func {
	state := map[*ir.Func]uint8{}
	var out []*ir.Func
	type fr struct {
		f    *ir.Func
		next int
		cal  []*ir.Func
	}
	callees := func(f *ir.Func) []*ir.Func {
		var cs []*ir.Func
		seen := map[*ir.Func]bool{}
		for _, b := range f.Blocks {
			for _, in := range b.Insts {
				if in.Op == ir.OpCall && in.Callee != nil && !seen[in.Callee] {
					seen[in.Callee] = true
					cs = append(cs, in.Callee)
				}
			}
		}
		return cs
	}
	for _, root := range m.Funcs {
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
				if state[c] == 0 {
					state[c] = 1
					stack = append(stack, fr{c, 0, callees(c)})
				}
				continue
			}
			state[top.f] = 2
			out = append(out, top.f)
			stack = stack[:len(stack)-1]
		}
	}
	return out
}

// inlineModule inlines every call whose callee is small enough, callees first, and returns how many
// calls it inlined.
func inlineModule(m *ir.Module, o Options) int {
	n := 0
	budget := o.MaxModuleInsts
	for _, f := range callOrder(m) {
		n += inlineFunc(m, f, o, &budget)
	}
	return n
}

// inlineFunc inlines the calls of f that fit. budget is what the whole module may still grow by: a chain
// of thousands of small functions would otherwise copy each into the next and grow quadratically.
func inlineFunc(m *ir.Module, f *ir.Func, o Options, budget *int) int {
	repl := map[*ir.Inst]ir.Value{}
	total := instCount(f)
	count := 0
	for bi := 0; bi < len(f.Blocks); bi++ {
		b := f.Blocks[bi]
		if b.Structure == ir.StructLoop {
			continue // splitting a loop header would move the back edge's target away from the construct
		}
		for ii, in := range b.Insts {
			if in.Op != ir.OpCall || in.Callee == nil || in.Callee == f || len(in.Callee.Blocks) == 0 {
				continue
			}
			gs := instCount(in.Callee)
			if gs > o.MaxInlineInsts || total+gs > o.MaxFuncInsts || gs > *budget {
				continue
			}
			inlineCall(m, f, b, ii, in.Callee, repl)
			total += gs
			*budget -= gs
			count++
			break
		}
	}
	replaceUses(f, repl)
	return count
}

func mk(m *ir.Module, b *ir.Block, pos ir.Pos, op ir.Op, ty *ir.Type, args []ir.Value, targets ...*ir.Block) *ir.Inst {
	return &ir.Inst{Op: op, Ty: ty, Args: args, Targets: targets, Pos: pos, Block: b}
}

// insertAfter places nb right after block after in f.
func insertAfter(f *ir.Func, after *ir.Block, nb ...*ir.Block) {
	pi := -1
	for i, b := range f.Blocks {
		if b == after {
			pi = i
			break
		}
	}
	out := make([]*ir.Block, 0, len(f.Blocks)+len(nb))
	out = append(out, f.Blocks[:pi+1]...)
	out = append(out, nb...)
	out = append(out, f.Blocks[pi+1:]...)
	f.Blocks = out
}

// splitAt moves b.Insts[k:] (with the terminator, the construct markers b heads and the role of block
// with the back edge) to a new block. The caller ends b with a terminator and places the new block.
func splitAt(f *ir.Func, b *ir.Block, k int) *ir.Block {
	q := &ir.Block{Name: b.Name + ".post", Func: f, Structure: b.Structure, Merge: b.Merge, Continue: b.Continue, Hint: b.Hint}
	q.Insts = append([]*ir.Inst(nil), b.Insts[k:]...)
	for _, in := range q.Insts {
		in.Block = q
	}
	b.Insts = b.Insts[:k:k]
	b.Structure, b.Merge, b.Continue, b.Hint = ir.StructNone, nil, nil, ir.HintNone
	for _, s := range q.Successors() {
		for _, in := range s.Insts {
			if in.Op != ir.OpPhi {
				break
			}
			for i, t := range in.Targets {
				if t == b {
					in.Targets[i] = q
				}
			}
		}
	}
	for _, o := range f.Blocks {
		if o.Continue == b {
			o.Continue = q
		}
	}
	return q
}

// regions computes, for the callee g, which blocks lie inside each header's construct and the innermost
// loop or switch around every block (-1 for none).
func regions(g *ir.Func, c *fctx) (inAny []bool, inner []int) {
	n := len(g.Blocks)
	inAny = make([]bool, n)
	inner = make([]int, n)
	size := make([]int, n)
	for i := range inner {
		inner[i] = -1
	}
	for h, hb := range g.Blocks {
		if !c.reachable(h) || hb.Structure == ir.StructNone {
			continue
		}
		seen := c.region(h)
		cnt := 0
		for _, in := range seen {
			if in {
				cnt++
			}
		}
		breakable := hb.Structure == ir.StructLoop || hb.Terminator() != nil && hb.Terminator().Op == ir.OpSwitch
		for x := range seen {
			if !seen[x] || x == h { // a header is not inside its own construct
				continue
			}
			inAny[x] = true
			if breakable && (inner[x] < 0 || cnt < size[inner[x]]) {
				inner[x] = h
				size[h] = cnt
			}
		}
	}
	return inAny, inner
}

func inlineCall(m *ir.Module, f *ir.Func, p *ir.Block, ii int, g *ir.Func, repl map[*ir.Inst]ir.Value) {
	ts := m.Types
	call := p.Insts[ii]
	pos := call.Pos
	gc := newFctx(g)
	inAny, inner := regions(g, gc)

	var rets []int // reachable blocks ending in ret
	for i, b := range g.Blocks {
		if t := b.Terminator(); gc.reachable(i) && t != nil && t.Op == ir.OpRet {
			rets = append(rets, i)
		}
	}
	direct := len(rets) == 0 || len(rets) == 1 && !inAny[rets[0]]
	needFlag := false
	if !direct {
		for _, r := range rets {
			if inner[r] >= 0 {
				needFlag = true
			}
		}
	}

	// clone the callee
	bmap := make(map[*ir.Block]*ir.Block, len(g.Blocks))
	imap := map[*ir.Inst]*ir.Inst{}
	clones := make([]*ir.Block, len(g.Blocks))
	site := &ir.InlineSite{Func: g.Name, FuncPos: g.Pos, CallPos: call.Pos, Outer: call.Inlined}
	joined := map[*ir.InlineSite]*ir.InlineSite{} // one joined chain per distinct inner chain
	for i, ob := range g.Blocks {
		nb := &ir.Block{Name: ob.Name, Func: f, Structure: ob.Structure, Hint: ob.Hint}
		bmap[ob] = nb
		clones[i] = nb
		for _, in := range ob.Insts {
			ni := new(ir.Inst)
			*ni = *in
			ni.Block = nb
			j, ok := joined[in.Inlined]
			if !ok {
				j = ir.JoinInlineSite(in.Inlined, site)
				joined[in.Inlined] = j
			}
			ni.Inlined = j
			ni.Args = append([]ir.Value(nil), in.Args...)
			ni.Imm = append([]int64(nil), in.Imm...)
			ni.Targets = append([]*ir.Block(nil), in.Targets...)
			if len(ni.Args) == 0 {
				ni.Args = nil
			}
			if len(ni.Imm) == 0 {
				ni.Imm = nil
			}
			if len(ni.Targets) == 0 {
				ni.Targets = nil
			}
			imap[in] = ni
			nb.Insts = append(nb.Insts, ni)
		}
	}
	for i, ob := range g.Blocks {
		nb := clones[i]
		nb.Merge, nb.Continue = bmap[ob.Merge], bmap[ob.Continue]
		for _, ni := range nb.Insts {
			for k, a := range ni.Args {
				switch x := a.(type) {
				case *ir.Inst:
					ni.Args[k] = imap[x]
				case *ir.Param:
					ni.Args[k] = resolve(repl, call.Args[x.Index])
				}
			}
			for k, t := range ni.Targets {
				ni.Targets[k] = bmap[t]
			}
		}
	}
	// callee variables join the caller's entry block
	var allocas []*ir.Inst
	{
		eb := clones[0]
		keep := eb.Insts[:0]
		for _, in := range eb.Insts {
			if in.Op == ir.OpAlloca {
				allocas = append(allocas, in)
				continue
			}
			keep = append(keep, in)
		}
		eb.Insts = keep
	}

	// split the caller's block at the call
	pWasCont := isContinue(f, p)
	q := splitAt(f, p, ii)
	q.Insts = q.Insts[1:] // the call itself
	entry := f.Blocks[0]
	for _, a := range allocas {
		a.Block = entry
	}

	var retvalA, flagA *ir.Inst
	var deferred func()
	var qm *ir.Block
	newBlocks := []*ir.Block{}
	var res ir.Value
	if call.HasValue() {
		res = m.Undef(call.Ty)
	}

	// unreachable returns become unreachable terminators
	for i, b := range clones {
		if t := b.Terminator(); t != nil && t.Op == ir.OpRet && !containsInt(rets, i) {
			t.Op, t.Args = ir.OpUnreachable, nil
		}
	}

	if direct {
		p.Insts = append(p.Insts, mk(m, p, pos, ir.OpBr, ts.Void, nil, clones[0]))
		for _, r := range rets {
			t := clones[r].Terminator()
			if len(t.Args) == 1 && call.HasValue() {
				res = t.Args[0]
			}
			t.Op, t.Args, t.Targets = ir.OpBr, nil, []*ir.Block{q}
		}
		newBlocks = append(newBlocks, clones...)
	} else {
		if call.HasValue() {
			retvalA = &ir.Inst{Op: ir.OpAlloca, Ty: ts.Pointer(ir.SpaceFunction, g.Ret), Name: g.Name + ".ret", Pos: pos, Block: entry}
			allocas = append(allocas, retvalA)
		}
		if needFlag {
			flagA = &ir.Inst{Op: ir.OpAlloca, Ty: ts.Pointer(ir.SpaceFunction, ts.Bool), Name: g.Name + ".returned", Pos: pos, Block: entry}
			allocas = append(allocas, flagA)
			p.Insts = append(p.Insts, mk(m, p, pos, ir.OpStore, ts.Void, []ir.Value{flagA, m.Bool(false)}))
		}
		lh := &ir.Block{Name: g.Name + ".once", Func: f, Structure: ir.StructLoop}
		cb := &ir.Block{Name: g.Name + ".once.continue", Func: f}
		// q becomes the loop's merge block; a block that is also another header's continue block cannot be
		// one, so then a block of its own stands between
		qm = q
		if pWasCont {
			qm = &ir.Block{Name: q.Name + ".merge", Func: f}
			qm.Insts = []*ir.Inst{mk(m, qm, pos, ir.OpBr, ts.Void, nil, q)}
		}
		lh.Merge, lh.Continue = qm, cb
		lh.Insts = []*ir.Inst{mk(m, lh, pos, ir.OpBr, ts.Void, nil, clones[0])}
		cb.Insts = []*ir.Inst{mk(m, cb, pos, ir.OpBr, ts.Void, nil, lh)}
		p.Insts = append(p.Insts, mk(m, p, pos, ir.OpBr, ts.Void, nil, lh))
		newBlocks = append(newBlocks, lh)
		newBlocks = append(newBlocks, clones...)
		newBlocks = append(newBlocks, cb)
		if qm != q {
			newBlocks = append(newBlocks, qm)
		}

		need := map[int]bool{}
		var needList []int
		addNeed := func(i int) {
			if !need[i] {
				need[i] = true
				needList = append(needList, i)
			}
		}
		for _, r := range rets {
			rb := clones[r]
			t := rb.Terminator()
			var val ir.Value
			if len(t.Args) == 1 {
				val = t.Args[0]
			}
			rb.Insts = rb.Insts[:len(rb.Insts)-1]
			if retvalA != nil && val != nil {
				rb.Insts = append(rb.Insts, mk(m, rb, t.Pos, ir.OpStore, ts.Void, []ir.Value{retvalA, val}))
			}
			if x := inner[r]; x >= 0 {
				mi := gc.idx[g.Blocks[x].Merge]
				rb.Insts = append(rb.Insts,
					mk(m, rb, t.Pos, ir.OpStore, ts.Void, []ir.Value{flagA, m.Bool(true)}),
					mk(m, rb, t.Pos, ir.OpBr, ts.Void, nil, clones[mi]))
				addNeed(mi)
			} else {
				rb.Insts = append(rb.Insts, mk(m, rb, t.Pos, ir.OpBr, ts.Void, nil, qm))
			}
		}
		// each merge block a return breaks to tests the flag and keeps breaking outward
		type split struct{ xm, brk *ir.Block }
		var splits []split
		for k := 0; k < len(needList); k++ {
			mi := needList[k]
			target := qm
			if y := inner[mi]; y >= 0 {
				yi := gc.idx[g.Blocks[y].Merge]
				target = clones[yi]
				addNeed(yi)
			}
			brk := &ir.Block{Name: clones[mi].Name + ".break", Func: f}
			brk.Insts = []*ir.Inst{mk(m, brk, pos, ir.OpBr, ts.Void, nil, target)}
			splits = append(splits, split{clones[mi], brk})
		}
		if retvalA != nil {
			ld := &ir.Inst{Op: ir.OpLoad, Ty: g.Ret.Plain(), Args: []ir.Value{retvalA}, Pos: pos, Block: qm}
			qm.Insts = append([]*ir.Inst{ld}, qm.Insts...)
			res = ld
		}
		deferred = func() {
			for _, sp := range splits {
				xm := sp.xm
				k := 0
				for k < len(xm.Insts) && xm.Insts[k].Op == ir.OpPhi {
					k++
				}
				wasCont := isContinue(f, xm)
				tail := splitAt(f, xm, k)
				merge := tail
				insertAfter(f, xm, tail)
				if wasCont {
					merge = &ir.Block{Name: tail.Name + ".merge", Func: f}
					merge.Insts = []*ir.Inst{mk(m, merge, pos, ir.OpBr, ts.Void, nil, tail)}
					insertAfter(f, xm, merge)
				}
				ld := &ir.Inst{Op: ir.OpLoad, Ty: ts.Bool, Args: []ir.Value{flagA}, Pos: pos, Block: xm}
				cond := mk(m, xm, pos, ir.OpCondBr, ts.Void, []ir.Value{ld}, sp.brk, merge)
				xm.Insts = append(xm.Insts, ld, cond)
				xm.Structure, xm.Merge = ir.StructSelection, merge
				insertAfter(f, xm, sp.brk)
			}
		}
	}
	insertAfter(f, p, append(newBlocks, q)...)
	if deferred != nil {
		deferred()
	}
	entry.Insts = append(allocas, entry.Insts...)
	for _, a := range allocas {
		a.Block = entry
	}
	if call.HasValue() {
		repl[call] = res
	}
}

// isContinue reports whether some header names b as its continue block.
func isContinue(f *ir.Func, b *ir.Block) bool {
	for _, o := range f.Blocks {
		if o.Continue == b {
			return true
		}
	}
	return false
}
