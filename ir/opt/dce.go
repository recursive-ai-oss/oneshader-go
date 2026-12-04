package opt

import "recursiveai.org/go/oneshader/ir"

// allocaRoot follows access chains from a pointer to the alloca it addresses, or returns nil.
func allocaRoot(v ir.Value) *ir.Inst {
	for n := 0; n < 1<<20; n++ {
		in, ok := v.(*ir.Inst)
		if !ok {
			return nil
		}
		switch in.Op {
		case ir.OpAlloca:
			return in
		case ir.OpAccessChain:
			v = in.Args[0]
		default:
			return nil
		}
	}
	return nil
}

// dce removes instructions whose results nobody uses and stores to local variables nobody reads. It
// returns the number of instructions removed.
func dce(f *ir.Func) int {
	read := map[*ir.Inst]bool{}
	for _, b := range f.Blocks {
		for _, in := range b.Insts {
			if in.Op == ir.OpAccessChain {
				continue
			}
			for i, a := range in.Args {
				if in.Op == ir.OpStore && i == 0 {
					continue
				}
				if r := allocaRoot(a); r != nil {
					read[r] = true
				}
			}
		}
	}
	live := map[*ir.Inst]bool{}
	var work []*ir.Inst
	mark := func(in *ir.Inst) {
		if !live[in] {
			live[in] = true
			work = append(work, in)
		}
	}
	for _, b := range f.Blocks {
		for _, in := range b.Insts {
			if isPure(in) && !readsInput(in) {
				continue
			}
			if in.Op == ir.OpStore {
				if r := allocaRoot(in.Args[0]); r != nil && !read[r] {
					continue
				}
			}
			mark(in)
		}
	}
	for len(work) > 0 {
		in := work[len(work)-1]
		work = work[:len(work)-1]
		for _, a := range in.Args {
			if x, ok := a.(*ir.Inst); ok {
				mark(x)
			}
		}
	}
	dead := map[*ir.Inst]bool{}
	for _, b := range f.Blocks {
		for _, in := range b.Insts {
			if !live[in] {
				dead[in] = true
			}
		}
	}
	return removeInsts(f, dead)
}

// dropDeadFuncs removes functions no entry point reaches through calls. It returns how many went.
func dropDeadFuncs(m *ir.Module) int {
	if len(m.Entries) == 0 {
		return 0
	}
	keep := map[*ir.Func]bool{}
	var work []*ir.Func
	add := func(f *ir.Func) {
		if f != nil && !keep[f] {
			keep[f] = true
			work = append(work, f)
		}
	}
	for _, e := range m.Entries {
		add(e.Func)
	}
	for len(work) > 0 {
		f := work[len(work)-1]
		work = work[:len(work)-1]
		for _, b := range f.Blocks {
			for _, in := range b.Insts {
				if in.Op == ir.OpCall {
					add(in.Callee)
				}
			}
		}
	}
	out := m.Funcs[:0]
	n := 0
	for _, f := range m.Funcs {
		if keep[f] {
			out = append(out, f)
		} else {
			n++
		}
	}
	for i := len(out); i < len(m.Funcs); i++ {
		m.Funcs[i] = nil
	}
	m.Funcs = out
	return n
}

// readsInput reports whether in loads a stage input. Such loads stay even when unused so that the interface
// of an entry point does not depend on the optimizer: a shader that declares an input still lists it.
func readsInput(in *ir.Inst) bool {
	if in.Op != ir.OpLoad || len(in.Args) != 1 {
		return false
	}
	v := in.Args[0]
	for {
		switch x := v.(type) {
		case *ir.Global:
			return x.Space == ir.SpaceInput
		case *ir.Inst:
			if x.Op != ir.OpAccessChain || len(x.Args) == 0 {
				return false
			}
			v = x.Args[0]
		default:
			return false
		}
	}
}
