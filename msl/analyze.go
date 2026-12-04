package msl

import (
	"recursiveai.org/go/oneshader/ir"
)

// imgAccess records how an entry point uses an image global.
type imgAccess struct {
	sample, read, write, cmp, gather bool
}

type funcInfo struct {
	f       *ir.Func
	globals []*ir.Global // everything the function or its callees touch, in module order
	specs   []*ir.SpecConst
	precise bool
	uses    map[*ir.Inst]int
	busy    bool
	done    bool
}

// rootGlobal follows access chains back to the global an operand names.
func rootGlobal(v ir.Value) *ir.Global {
	for i := 0; i < 64; i++ {
		switch x := v.(type) {
		case *ir.Global:
			return x
		case *ir.Inst:
			if x.Op == ir.OpAccessChain && len(x.Args) > 0 {
				v = x.Args[0]
				continue
			}
			return nil
		default:
			return nil
		}
	}
	return nil
}

// analyze computes the info of f and of everything it calls. order receives the functions callees first.
func (u *unit) analyze(f *ir.Func, order *[]*ir.Func) *funcInfo {
	if fi, ok := u.info[f]; ok {
		if fi.busy {
			u.fail(CodeInvalid, f.Pos, "function %s calls itself", f.Name)
		}
		return fi
	}
	fi := &funcInfo{f: f, busy: true, uses: map[*ir.Inst]int{}}
	u.info[f] = fi
	gset := map[*ir.Global]bool{}
	sset := map[*ir.SpecConst]bool{}
	note := func(v ir.Value) {
		switch x := v.(type) {
		case *ir.Global:
			gset[x] = true
		case *ir.SpecConst:
			sset[x] = true
		case *ir.Inst:
			fi.uses[x]++
		}
	}
	for _, b := range f.Blocks {
		for _, in := range b.Insts {
			for _, a := range in.Args {
				note(a)
			}
			if in.Precise {
				fi.precise = true
			}
			switch in.Op {
			case ir.OpCall:
				ci := u.analyze(in.Callee, order)
				for _, g := range ci.globals {
					gset[g] = true
				}
				for _, s := range ci.specs {
					sset[s] = true
				}
			case ir.OpTexSample, ir.OpTexSampleBias, ir.OpTexSampleLevel, ir.OpTexSampleGrad, ir.OpTexGather,
				ir.OpTexSampleCmp, ir.OpTexSampleCmpLvl0, ir.OpTexLoad, ir.OpTexStore, ir.OpTexGatherCmp, ir.OpTexQueryLod:
				if len(in.Args) > 0 {
					if g := rootGlobal(in.Args[0]); g != nil {
						a := u.access[g]
						switch in.Op {
						case ir.OpTexLoad:
							a.read = true
						case ir.OpTexStore:
							a.write = true
						case ir.OpTexSampleCmp, ir.OpTexSampleCmpLvl0, ir.OpTexGatherCmp:
							a.cmp, a.sample = true, true
						case ir.OpTexGather:
							a.gather, a.sample = true, true
						default:
							a.sample = true
						}
						u.access[g] = a
					}
				}
			}
		}
	}
	for _, g := range u.e.m.Globals {
		if gset[g] {
			fi.globals = append(fi.globals, g)
		}
	}
	for _, s := range u.e.m.Specs {
		if sset[s] {
			fi.specs = append(fi.specs, s)
		}
	}
	fi.busy, fi.done = false, true
	*order = append(*order, f)
	return fi
}
