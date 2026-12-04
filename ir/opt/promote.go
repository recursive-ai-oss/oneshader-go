package opt

import "recursiveai.org/go/oneshader/ir"

const maxSROAElems = 64

// sroa splits local struct and array variables that are only accessed whole or through constant
// indices into one variable per element. It returns true when it split something.
func sroa(m *ir.Module, f *ir.Func) bool {
	if len(f.Blocks) == 0 {
		return false
	}
	changed := false
	for round := 0; round < 32; round++ {
		if !sroaRound(m, f) {
			break
		}
		changed = true
	}
	return changed
}

func aggregateElems(t *ir.Type) int {
	switch t.Kind {
	case ir.KStruct:
		if n := len(t.Fields); n > 0 && n <= maxSROAElems {
			return n
		}
	case ir.KArray:
		if t.N > 0 && t.N <= maxSROAElems {
			return t.N
		}
	}
	return 0
}

func elemType(t *ir.Type, i int) *ir.Type {
	if t.Kind == ir.KStruct {
		return t.Fields[i].Type
	}
	return t.Elem
}

func sroaRound(m *ir.Module, f *ir.Func) bool {
	entry := f.Blocks[0]
	cand := map[*ir.Inst]bool{}
	var order []*ir.Inst
	for _, in := range entry.Insts {
		if in.Op == ir.OpAlloca && !in.Ty.Elem.HasLayout() && aggregateElems(in.Ty.Elem) > 0 {
			cand[in] = true
			order = append(order, in)
		}
	}
	if len(order) == 0 {
		return false
	}
	for _, b := range f.Blocks {
		for _, in := range b.Insts {
			for i, a := range in.Args {
				x, ok := a.(*ir.Inst)
				if !ok || !cand[x] {
					continue
				}
				good := i == 0 && (in.Op == ir.OpLoad || in.Op == ir.OpStore)
				if !good && i == 0 && in.Op == ir.OpAccessChain && len(in.Args) >= 2 {
					k, isConst := constIndex(in.Args[1])
					good = isConst && k >= 0 && k < int64(aggregateElems(x.Ty.Elem))
				}
				if !good {
					cand[x] = false
				}
			}
		}
	}
	elems := map[*ir.Inst][]*ir.Inst{}
	var split []*ir.Inst
	for _, a := range order {
		if cand[a] {
			split = append(split, a)
		}
	}
	if len(split) == 0 {
		return false
	}
	ts := m.Types
	var newEntry []*ir.Inst
	for _, in := range entry.Insts {
		if cand[in] {
			// Every use is rewritten below, so the aggregate itself goes: left in place it would be split
			// again next round, doubling the variables each time.
			t := in.Ty.Elem
			n := aggregateElems(t)
			es := make([]*ir.Inst, n)
			for i := range es {
				et := elemType(t, i)
				name := in.Name
				if t.Kind == ir.KStruct && in.Name != "" {
					name = in.Name + "." + t.Fields[i].Name
				}
				es[i] = &ir.Inst{Op: ir.OpAlloca, Ty: ts.Pointer(ir.SpaceFunction, et), Name: name, Pos: in.Pos, Block: entry}
				newEntry = append(newEntry, es[i])
			}
			elems[in] = es
			continue
		}
		newEntry = append(newEntry, in)
	}
	entry.Insts = newEntry
	repl := map[*ir.Inst]ir.Value{}
	dead := map[*ir.Inst]bool{}
	for _, b := range f.Blocks {
		out := make([]*ir.Inst, 0, len(b.Insts))
		for _, in := range b.Insts {
			var base *ir.Inst
			if len(in.Args) > 0 {
				base, _ = in.Args[0].(*ir.Inst)
			}
			es, hit := elems[base]
			if !hit || base == nil || !cand[base] {
				out = append(out, in)
				continue
			}
			t := base.Ty.Elem
			switch in.Op {
			case ir.OpLoad:
				loads := make([]ir.Value, len(es))
				for i, e := range es {
					l := &ir.Inst{Op: ir.OpLoad, Ty: elemType(t, i).Plain(), Args: []ir.Value{e}, Pos: in.Pos, Block: b}
					out = append(out, l)
					loads[i] = l
				}
				c := &ir.Inst{Op: ir.OpConstruct, Ty: in.Ty, Args: loads, Name: in.Name, Pos: in.Pos, Block: b}
				out = append(out, c)
				repl[in] = c
				dead[in] = true
			case ir.OpStore:
				v := in.Args[1]
				cons, _ := v.(*ir.Inst)
				direct := cons != nil && cons.Op == ir.OpConstruct && len(cons.Args) == len(es)
				for i, e := range es {
					et := elemType(t, i).Plain()
					var x ir.Value
					if direct && cons.Args[i].Type() == et {
						x = cons.Args[i]
					} else {
						ex := &ir.Inst{Op: ir.OpExtract, Ty: et, Args: []ir.Value{v}, Imm: []int64{int64(i)}, Pos: in.Pos, Block: b}
						out = append(out, ex)
						x = ex
					}
					out = append(out, &ir.Inst{Op: ir.OpStore, Ty: ts.Void, Args: []ir.Value{e, x}, Pos: in.Pos, Block: b})
				}
				dead[in] = true
			case ir.OpAccessChain:
				k, _ := constIndex(in.Args[1])
				if len(in.Args) == 2 {
					repl[in] = es[k]
					dead[in] = true
				} else {
					in.Args = append([]ir.Value{es[k]}, in.Args[2:]...)
					out = append(out, in)
				}
			default:
				out = append(out, in)
			}
		}
		b.Insts = out
	}
	removeInsts(f, dead)
	replaceUses(f, repl)
	return true
}

// promotable reports whether a variable of type t can live in SSA values.
func promotable(t *ir.Type) bool {
	if t.HasLayout() {
		return false
	}
	switch t.Kind {
	case ir.KBool, ir.KInt, ir.KFloat, ir.KVector, ir.KMatrix:
		return true
	}
	return false
}

type chainInfo struct {
	a    *ir.Inst
	path []int64
	dyn  ir.Value
}

func analyseChain(in, base *ir.Inst) *chainInfo {
	t := base.Ty.Elem
	args := in.Args[1:]
	ci := &chainInfo{a: base}
	switch t.Kind {
	case ir.KVector:
		if len(args) != 1 {
			return nil
		}
		if k, ok := constIndex(args[0]); ok {
			ci.path = []int64{k}
		} else {
			ci.dyn = args[0]
		}
	case ir.KMatrix:
		for _, a := range args {
			k, ok := constIndex(a)
			if !ok {
				return nil
			}
			ci.path = append(ci.path, k)
		}
	default:
		return nil
	}
	return ci
}

// mem2reg turns local scalars, vectors and matrices into SSA values with phi nodes on the iterated
// dominance frontier of their stores. Partial reads and writes through constant indices become extract
// and insert instructions. Unused phis are left for dce.
func mem2reg(m *ir.Module, f *ir.Func) bool {
	if len(f.Blocks) == 0 {
		return false
	}
	entry := f.Blocks[0]
	cand := map[*ir.Inst]bool{}
	var order []*ir.Inst
	for _, in := range entry.Insts {
		if in.Op == ir.OpAlloca && promotable(in.Ty.Elem) {
			cand[in] = true
			order = append(order, in)
		}
	}
	if len(order) == 0 {
		return false
	}
	chains := map[*ir.Inst]*chainInfo{}
	for _, b := range f.Blocks {
		for _, in := range b.Insts {
			if in.Op != ir.OpAccessChain {
				continue
			}
			if base, ok := in.Args[0].(*ir.Inst); ok && cand[base] {
				if ci := analyseChain(in, base); ci != nil {
					chains[in] = ci
				} else {
					cand[base] = false
				}
			} else if r := allocaRoot(in.Args[0]); r != nil && cand[r] {
				cand[r] = false
			}
		}
	}
	for _, b := range f.Blocks {
		for _, in := range b.Insts {
			for i, a := range in.Args {
				x, ok := a.(*ir.Inst)
				if !ok {
					continue
				}
				if cand[x] {
					if !(i == 0 && (in.Op == ir.OpLoad || in.Op == ir.OpStore || in.Op == ir.OpAccessChain && chains[in] != nil)) {
						cand[x] = false
					}
				} else if ci := chains[x]; ci != nil {
					if !(i == 0 && (in.Op == ir.OpLoad || in.Op == ir.OpStore)) {
						cand[ci.a] = false
					}
				}
			}
		}
	}
	var vars []*ir.Inst
	for _, a := range order {
		if cand[a] {
			vars = append(vars, a)
		}
	}
	if len(vars) == 0 {
		return false
	}
	// which variable a pointer operand addresses, or nil
	target := func(v ir.Value) (*ir.Inst, *chainInfo) {
		x, ok := v.(*ir.Inst)
		if !ok {
			return nil, nil
		}
		if cand[x] {
			return x, nil
		}
		if ci := chains[x]; ci != nil && cand[ci.a] {
			return ci.a, ci
		}
		return nil, nil
	}

	c := newFctx(f)
	df := c.frontiers()
	defs := map[*ir.Inst][]int{}
	for _, bi := range c.rpo {
		for _, in := range f.Blocks[bi].Insts {
			if in.Op == ir.OpStore {
				if a, _ := target(in.Args[0]); a != nil && !containsInt(defs[a], bi) {
					defs[a] = append(defs[a], bi)
				}
			}
		}
	}
	phis := make([]map[*ir.Inst]*ir.Inst, len(f.Blocks)) // block -> variable -> phi
	phiList := make([][]*ir.Inst, len(f.Blocks))         // per block, in variable order
	for _, a := range vars {
		placed := map[int]bool{}
		work := append([]int(nil), defs[a]...)
		for len(work) > 0 {
			b := work[len(work)-1]
			work = work[:len(work)-1]
			for _, d := range df[b] {
				if placed[d] {
					continue
				}
				placed[d] = true
				ph := &ir.Inst{Op: ir.OpPhi, Ty: a.Ty.Elem, Name: a.Name, Block: f.Blocks[d], Pos: a.Pos}
				if phis[d] == nil {
					phis[d] = map[*ir.Inst]*ir.Inst{}
				}
				phis[d][a] = ph
				work = append(work, d)
			}
		}
	}
	for bi := range f.Blocks {
		for _, a := range vars {
			if p := phis[bi][a]; p != nil {
				phiList[bi] = append(phiList[bi], p)
			}
		}
	}
	repl := map[*ir.Inst]ir.Value{}
	dead := map[*ir.Inst]bool{}
	cur := map[*ir.Inst]ir.Value{}
	for _, a := range vars {
		cur[a] = m.Undef(a.Ty.Elem)
	}
	type undoRec struct {
		v   *ir.Inst
		old ir.Value
	}
	type frame struct {
		b    int
		next int
		undo []undoRec
	}
	visited := make([]bool, len(f.Blocks))
	enter := func(fr *frame) {
		b := f.Blocks[fr.b]
		visited[fr.b] = true
		set := func(v *ir.Inst, x ir.Value) {
			fr.undo = append(fr.undo, undoRec{v, cur[v]})
			cur[v] = x
		}
		for _, a := range vars {
			if p := phis[fr.b][a]; p != nil {
				set(a, p)
			}
		}
		for _, in := range b.Insts {
			switch in.Op {
			case ir.OpLoad:
				a, ci := target(in.Args[0])
				if a == nil {
					continue
				}
				cv := resolve(repl, cur[a])
				switch {
				case ci == nil:
					repl[in] = cv
					dead[in] = true
				case ci.dyn != nil:
					in.Op, in.Args, in.Imm = ir.OpExtractDyn, []ir.Value{cv, ci.dyn}, nil
				default:
					in.Op, in.Args, in.Imm = ir.OpExtract, []ir.Value{cv}, append([]int64(nil), ci.path...)
				}
			case ir.OpStore:
				a, ci := target(in.Args[0])
				if a == nil {
					continue
				}
				val := resolve(repl, in.Args[1])
				switch {
				case ci == nil:
					set(a, val)
					dead[in] = true
				case ci.dyn != nil:
					in.Op, in.Ty, in.Args, in.Imm = ir.OpInsertDyn, a.Ty.Elem, []ir.Value{resolve(repl, cur[a]), val, ci.dyn}, nil
					set(a, in)
				default:
					in.Op, in.Ty, in.Args, in.Imm = ir.OpInsert, a.Ty.Elem, []ir.Value{resolve(repl, cur[a]), val}, append([]int64(nil), ci.path...)
					set(a, in)
				}
			case ir.OpAccessChain:
				if ci := chains[in]; ci != nil && cand[ci.a] {
					dead[in] = true
				}
			}
		}
		for _, s := range c.succs[fr.b] {
			for _, a := range vars {
				if p := phis[s][a]; p != nil {
					p.Args = append(p.Args, cur[a])
					p.Targets = append(p.Targets, b)
				}
			}
		}
	}
	stack := []frame{{b: 0}}
	enter(&stack[0])
	for len(stack) > 0 {
		top := &stack[len(stack)-1]
		if top.next < len(c.kids[top.b]) {
			k := c.kids[top.b][top.next]
			top.next++
			stack = append(stack, frame{b: k})
			enter(&stack[len(stack)-1])
			continue
		}
		for i := len(top.undo) - 1; i >= 0; i-- {
			cur[top.undo[i].v] = top.undo[i].old
		}
		stack = stack[:len(stack)-1]
	}
	// code no path reaches: reads see an unspecified value, writes vanish
	for bi, b := range f.Blocks {
		if visited[bi] {
			continue
		}
		for _, in := range b.Insts {
			switch in.Op {
			case ir.OpLoad:
				if a, _ := target(in.Args[0]); a != nil {
					repl[in] = m.Undef(in.Ty)
					dead[in] = true
				}
			case ir.OpStore:
				if a, _ := target(in.Args[0]); a != nil {
					dead[in] = true
				}
			case ir.OpAccessChain:
				if ci := chains[in]; ci != nil && cand[ci.a] {
					dead[in] = true
				}
			}
		}
	}
	for _, a := range vars {
		dead[a] = true
	}
	// phis need one entry per predecessor, reachable or not
	for bi, list := range phiList {
		for _, p := range list {
			for _, pr := range c.preds[bi] {
				have := false
				for _, t := range p.Targets {
					if t == f.Blocks[pr] {
						have = true
						break
					}
				}
				if !have {
					p.Args = append(p.Args, m.Undef(p.Ty))
					p.Targets = append(p.Targets, f.Blocks[pr])
				}
			}
		}
		if len(list) > 0 {
			f.Blocks[bi].Insts = append(append([]*ir.Inst(nil), list...), f.Blocks[bi].Insts...)
		}
	}
	removeInsts(f, dead)
	replaceUses(f, repl)
	return true
}
