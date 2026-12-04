package dxil

// Input to output dependency analysis for the signature tables of vertex and pixel shaders. For every
// input scalar it finds the output scalars whose value can depend on it: through data flow (including
// memory, per object), phis, and the conditions of the branches that decide whether a store runs.

type bitset []uint32

func newBits(n int) bitset { return make(bitset, (n+31)/32) }

func (b bitset) set(i int) { b[i/32] |= 1 << uint(i%32) }

func (b bitset) or(o bitset) bool {
	ch := false
	for i := range b {
		if v := b[i] | o[i]; v != b[i] {
			b[i] = v
			ch = true
		}
	}
	return ch
}

// memBase finds the object a pointer value addresses.
func memBase(p lval) lval {
	for {
		in, ok := p.(*linst)
		if !ok || in.k != kGEP {
			return p
		}
		p = in.ops[0]
	}
}

func (x *fx) depAnalysis() {
	si := x.si
	nOutW := (si.nOut + 31) / 32
	nIn := si.nIn
	if nIn == 0 || si.nOut == 0 {
		return
	}
	blocks := x.lf.blocks
	idx := map[*lblock]int{}
	for i, b := range blocks {
		idx[b] = i
	}
	// control dependence: block b depends on branch block c when b post-dominates a successor of c but not c.
	nb := len(blocks)
	if nb > 4096 {
		x.unsupported("too many blocks (%d) for the signature dependency analysis", nb)
		return
	}
	pd := make([]bitset, nb) // pd[i]: blocks that post-dominate i
	all := newBits(nb)
	for i := 0; i < nb; i++ {
		all.set(i)
	}
	succ := make([][]int, nb)
	for i, b := range blocks {
		if t := b.insts[len(b.insts)-1]; t.k == kBr || t.k == kSwitch {
			for _, s := range t.blocks {
				succ[i] = append(succ[i], idx[s])
			}
		}
	}
	for i := range pd {
		pd[i] = newBits(nb)
		if len(succ[i]) == 0 {
			pd[i].set(i)
		} else {
			copy(pd[i], all)
		}
	}
	for ch := true; ch; {
		ch = false
		for i := nb - 1; i >= 0; i-- {
			if len(succ[i]) == 0 {
				continue
			}
			n := newBits(nb)
			copy(n, all)
			for _, s := range succ[i] {
				for w := range n {
					n[w] &= pd[s][w]
				}
			}
			n.set(i)
			for w := range n {
				if n[w] != pd[i][w] {
					copy(pd[i], n)
					ch = true
					break
				}
			}
		}
	}
	postdom := func(a, b int) bool { return pd[b][a/32]>>(uint(a)%32)&1 == 1 } // a post-dominates b
	// ctlOf[b]: branch blocks b is control dependent on
	ctlOf := make([][]int, nb)
	for c := 0; c < nb; c++ {
		if len(succ[c]) < 2 {
			continue
		}
		for b := 0; b < nb; b++ {
			dep := false
			for _, s := range succ[c] {
				if postdom(b, s) && !(postdom(b, c) && b != c) {
					dep = true
				}
			}
			if dep {
				ctlOf[b] = append(ctlOf[b], c)
			}
		}
	}
	val := map[lval]bitset{}
	mem := map[lval]bitset{}
	get := func(v lval) bitset {
		if b, ok := val[v]; ok {
			return b
		}
		return nil
	}
	cond := make([]bitset, nb) // dependence of each branch block's condition
	for i := range cond {
		cond[i] = newBits(nIn)
	}
	out := make([]bitset, si.nOut)
	for i := range out {
		out[i] = newBits(nIn)
	}
	for changed := true; changed; {
		changed = false
		for bi, b := range blocks {
			ctl := newBits(nIn)
			for _, c := range ctlOf[bi] {
				ctl.or(cond[c])
			}
			for _, in := range b.insts {
				acc := newBits(nIn)
				for _, o := range in.ops {
					if d := get(o); d != nil {
						acc.or(d)
					}
				}
				switch in.k {
				case kBr, kSwitch:
					if len(in.blocks) > 1 && cond[bi].or(acc) {
						changed = true
					}
					continue
				case kStore:
					base := memBase(in.ops[0])
					m := mem[base]
					if m == nil {
						m = newBits(nIn)
						mem[base] = m
					}
					if m.or(acc) || m.or(ctl) {
						changed = true
					}
					continue
				case kLoad:
					acc = newBits(nIn)
					if d := get(in.ops[0]); d != nil {
						acc.or(d)
					}
					if m := mem[memBase(in.ops[0])]; m != nil {
						acc.or(m)
					}
				case kAtomicRMW, kCmpXchg:
					base := memBase(in.ops[0])
					m := mem[base]
					if m == nil {
						m = newBits(nIn)
						mem[base] = m
					}
					if m.or(acc) {
						changed = true
					}
					acc.or(m)
				case kPhi:
					acc.or(ctl)
				case kCall:
					name := in.callee.name
					switch {
					case len(name) >= 15 && name[:15] == "dx.op.loadInput":
						row, col := constOf(in.ops[2]), constOf(in.ops[3])
						e := x.inputEl(constOf(in.ops[1]))
						if e != nil {
							acc.set((e.startRow+row)*4 + col)
						}
					case len(name) >= 16 && name[:16] == "dx.op.storeOutpu":
						e := x.outputEl(constOf(in.ops[1]))
						if e != nil && e.startRow >= 0 {
							o := (e.startRow+constOf(in.ops[2]))*4 + constOf(in.ops[3])
							if o < len(out) {
								if out[o].or(acc) || out[o].or(ctl) {
									changed = true
								}
							}
						}
						continue
					}
				}
				if in.id < 0 && in.t != nil && in.t.k == tVoid {
					continue
				}
				cur := val[in]
				if cur == nil {
					cur = newBits(nIn)
					val[in] = cur
				}
				if cur.or(acc) {
					changed = true
				}
			}
		}
	}
	for o, deps := range out {
		for i := 0; i < nIn; i++ {
			if deps[i/32]>>(uint(i)%32)&1 == 1 {
				si.dep[i][o/32] |= 1 << uint(o%32)
			}
		}
	}
	_ = nOutW
}

func constOf(v lval) int {
	if c, ok := v.(*lconst); ok && c.k == cInt {
		return int(sext(c))
	}
	return 0
}

func (x *fx) inputEl(id int) *sigElem {
	for _, e := range x.si.inputs {
		if e.id == id {
			return e
		}
	}
	return nil
}

func (x *fx) outputEl(id int) *sigElem {
	for _, e := range x.si.outputs {
		if e.id == id {
			return e
		}
	}
	return nil
}
