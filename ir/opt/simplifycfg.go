package opt

import "recursiveai.org/go/oneshader/ir"

// simplifyCFG folds branches on constants, drops code no path reaches (keeping the merge and continue
// blocks that a live header names, so the structure stays valid) and merges straight-line blocks. It
// returns true when it changed the function.
func simplifyCFG(m *ir.Module, f *ir.Func) bool {
	changed := foldBranches(f)
	if cleanUnreachable(m, f) {
		changed = true
	}
	if mergeBlocks(f) {
		changed = true
	}
	return changed
}

// removePhiEntries drops the incoming value from pred in every phi of b.
func removePhiEntries(b, pred *ir.Block) {
	for _, in := range b.Insts {
		if in.Op != ir.OpPhi {
			break
		}
		args, tg := in.Args[:0], in.Targets[:0]
		for i, t := range in.Targets {
			if t == pred {
				continue
			}
			args = append(args, in.Args[i])
			tg = append(tg, t)
		}
		in.Args, in.Targets = args, tg
	}
}

func foldBranches(f *ir.Func) bool {
	changed := false
	for _, b := range f.Blocks {
		t := b.Terminator()
		if t == nil {
			continue
		}
		var keep *ir.Block
		switch t.Op {
		case ir.OpCondBr:
			c := constOf(t.Args[0])
			switch {
			case t.Targets[0] == t.Targets[1]:
				keep = t.Targets[0]
			case c != nil && c.Kind == ir.ConstScalar:
				keep = t.Targets[1]
				if c.Bits != 0 {
					keep = t.Targets[0]
				}
			case c != nil && c.Kind == ir.ConstNull:
				keep = t.Targets[1]
			}
		case ir.OpSwitch:
			if b.Structure == ir.StructSelection && hasBreakEdges(f, b) {
				// a nested construct leaves through this switch's merge block: a break, which only a
				// switch header makes legal
				continue
			}
			sel := constOf(t.Args[0])
			allSame := true
			for _, x := range t.Targets {
				if x != t.Targets[0] {
					allSame = false
				}
			}
			switch {
			case allSame:
				keep = t.Targets[0]
			case sel != nil && (sel.Kind == ir.ConstScalar || sel.Kind == ir.ConstNull):
				v := int64(0)
				if sel.Kind == ir.ConstScalar {
					v = sext(sel.Ty, sel.Bits)
				}
				keep = t.Targets[0]
				for i, cv := range t.Imm {
					if cv == v {
						keep = t.Targets[i+1]
						break
					}
				}
			}
		}
		if keep == nil {
			continue
		}
		old := t.Targets
		t.Op, t.Kind, t.Args, t.Imm, t.Targets = ir.OpBr, 0, nil, nil, []*ir.Block{keep}
		for i, s := range old {
			if s != keep && !seenBefore(old[:i], s) {
				removePhiEntries(s, b)
			}
		}
		if b.Structure == ir.StructSelection {
			b.Structure, b.Merge, b.Hint = ir.StructNone, nil, ir.HintNone
		}
		changed = true
	}
	return changed
}

func seenBefore(s []*ir.Block, b *ir.Block) bool {
	for _, x := range s {
		if x == b {
			return true
		}
	}
	return false
}

// cleanUnreachable deletes blocks no path from the entry reaches. A merge or continue block of a
// reachable header stays: a merge block shrinks to `unreachable`, a continue block to a branch back to
// its header.
func cleanUnreachable(m *ir.Module, f *ir.Func) bool {
	c := newFctx(f)
	need := map[*ir.Block]*ir.Block{} // required block -> its header
	for i, b := range f.Blocks {
		if !c.reachable(i) || b.Structure == ir.StructNone {
			continue
		}
		if b.Merge != nil {
			need[b.Merge] = b
		}
		if b.Continue != nil {
			need[b.Continue] = b
		}
	}
	changed := false
	var gone []*ir.Block
	for i, b := range f.Blocks {
		if c.reachable(i) {
			continue
		}
		hdr, required := need[b]
		isCont := required && hdr.Continue == b
		if required {
			if isCont {
				// the header keeps an entry for this predecessor; a value from deleted code must not stay
				for _, in := range hdr.Insts {
					if in.Op != ir.OpPhi {
						break
					}
					for k, t := range in.Targets {
						if u, isC := in.Args[k].(*ir.Const); t == b && !(isC && u.Kind == ir.ConstUndef) {
							in.Args[k] = m.Undef(in.Ty)
							changed = true
						}
					}
				}
			}
			if len(b.Insts) == 1 && b.Structure == ir.StructNone {
				if t := b.Insts[0]; isCont && t.Op == ir.OpBr && t.Targets[0] == hdr || !isCont && t.Op == ir.OpUnreachable {
					continue
				}
			}
			changed = true
			for _, s := range b.Successors() {
				if isCont && s == hdr {
					continue
				}
				removePhiEntries(s, b)
			}
			pos := ir.Pos{}
			if t := b.Terminator(); t != nil {
				pos = t.Pos
			}
			var term *ir.Inst
			if isCont {
				term = &ir.Inst{Op: ir.OpBr, Ty: m.Types.Void, Targets: []*ir.Block{hdr}, Pos: pos, Block: b}
			} else {
				term = &ir.Inst{Op: ir.OpUnreachable, Ty: m.Types.Void, Pos: pos, Block: b}
			}
			b.Insts = []*ir.Inst{term}
			b.Structure, b.Merge, b.Continue, b.Hint = ir.StructNone, nil, nil, ir.HintNone
			continue
		}
		changed = true
		gone = append(gone, b)
		for _, s := range b.Successors() {
			removePhiEntries(s, b)
		}
	}
	if len(gone) == 0 {
		return changed
	}
	del := make(map[*ir.Block]bool, len(gone))
	for _, b := range gone {
		del[b] = true
	}
	out := f.Blocks[:0]
	for _, b := range f.Blocks {
		if !del[b] {
			out = append(out, b)
		}
	}
	for i := len(out); i < len(f.Blocks); i++ {
		f.Blocks[i] = nil
	}
	f.Blocks = out
	return true
}

// mergeBlocks joins a block with its only successor when that successor has no other predecessor and is
// not a merge or continue block, keeping constructs intact.
func mergeBlocks(f *ir.Func) bool {
	c := newFctx(f)
	named := map[*ir.Block]bool{}
	for _, b := range f.Blocks {
		if b.Merge != nil {
			named[b.Merge] = true
		}
		if b.Continue != nil {
			named[b.Continue] = true
		}
	}
	removed := map[*ir.Block]bool{}
	repl := map[*ir.Inst]ir.Value{}
	for _, a := range f.Blocks {
		if removed[a] {
			continue
		}
		for {
			t := a.Terminator()
			if t == nil || t.Op != ir.OpBr || a.Structure != ir.StructNone {
				break
			}
			b := t.Targets[0]
			bi, ok := c.idx[b]
			if !ok || b == a || bi == 0 || named[b] || removed[b] || len(c.preds[bi]) != 1 {
				break
			}
			var body []*ir.Inst
			for _, in := range b.Insts {
				if in.Op == ir.OpPhi && len(in.Args) == 1 {
					repl[in] = in.Args[0]
					continue
				}
				body = append(body, in)
			}
			a.Insts = append(a.Insts[:len(a.Insts)-1], body...)
			for _, in := range body {
				in.Block = a
			}
			a.Structure, a.Merge, a.Continue, a.Hint = b.Structure, b.Merge, b.Continue, b.Hint
			for _, s := range a.Successors() {
				for _, in := range s.Insts {
					if in.Op != ir.OpPhi {
						break
					}
					for k, tt := range in.Targets {
						if tt == b {
							in.Targets[k] = a
						}
					}
				}
			}
			removed[b] = true
		}
	}
	if len(removed) == 0 {
		return false
	}
	out := f.Blocks[:0]
	for _, b := range f.Blocks {
		if !removed[b] {
			out = append(out, b)
		}
	}
	for i := len(out); i < len(f.Blocks); i++ {
		f.Blocks[i] = nil
	}
	f.Blocks = out
	replaceUses(f, repl)
	return true
}

// hasBreakEdges reports whether a block nested inside a construct within the switch headed by h branches
// to the switch's merge block. Such a branch is a break, legal only while h stays a switch.
func hasBreakEdges(f *ir.Func, h *ir.Block) bool {
	if h.Merge == nil {
		return false
	}
	c := newFctx(f)
	hi, mi := c.idx[h], c.idx[h.Merge]
	for hj, hb := range f.Blocks {
		if hj == hi || !c.reachable(hj) || hb.Structure == ir.StructNone || hb.Merge == h.Merge || !c.dominates(hi, hj) {
			continue
		}
		seen := c.region(hj)
		for x, in := range seen {
			if !in {
				continue
			}
			for _, sx := range c.succs[x] {
				if sx == mi {
					return true
				}
			}
		}
	}
	return false
}
