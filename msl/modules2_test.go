package msl_test

import "recursiveai.org/go/oneshader/ir"

// More hand-built modules, aimed at the parts of the back end the shared set does not reach: structured
// control flow with jumps, unmarked branches, buffers of every shape and storage images.

func init() {
	modCases = append(modCases, extraCases...)
}

var extraCases = []modCase{
	{"loop_jumps", func(x *tb) *ir.Module {
		ts := x.ts
		out := x.buf("out", 0, 0, ts.I32, 4)
		f := x.fn("main", ts.Void)
		b := x.b
		entry := f.Blocks[0]
		head, check, body, cont, exit := b.NewBlock("head"), b.NewBlock("check"), b.NewBlock("body"), b.NewBlock("cont"), b.NewBlock("exit")
		skip, rest, sw0, sw1, swd, swm, after := b.NewBlock("skip"), b.NewBlock("rest"), b.NewBlock("sw0"), b.NewBlock("sw1"), b.NewBlock("swd"), b.NewBlock("swm"), b.NewBlock("after")
		b.SetBlock(entry)
		b.Br(head)
		b.SetBlock(head)
		// loop-carried values as phi nodes
		i := b.Phi(ts.I32, []*ir.Block{entry, cont}, []ir.Value{x.i(0), x.i(0)})
		acc := b.Phi(ts.I32, []*ir.Block{entry, cont}, []ir.Value{x.i(0), x.i(0)})
		b.Loop(exit, cont, ir.HintNone)
		b.Br(check)
		b.SetBlock(check)
		b.CondBr(b.Bin(ir.OpLt, i, x.i(100)), body, exit)
		b.SetBlock(body)
		// if (i % 2 == 0) continue;
		b.Selection(rest, ir.HintNone)
		b.CondBr(b.Bin(ir.OpEq, b.Bin(ir.OpRem, i, x.i(2)), x.i(0)), skip, rest)
		b.SetBlock(skip)
		b.Br(cont)
		b.SetBlock(rest)
		// switch (i & 3) { case 0: break out of the loop when i > 50; case 1: ...; default: ... }
		b.Selection(swm, ir.HintNone)
		b.Switch(b.Bin(ir.OpAnd, i, x.i(3)), swd, []int64{0, 1}, []*ir.Block{sw0, sw1})
		b.SetBlock(sw0)
		b.CondBr(b.Bin(ir.OpGt, i, x.i(50)), exit, swm)
		b.SetBlock(sw1)
		b.Br(swm)
		b.SetBlock(swd)
		b.Br(swm)
		b.SetBlock(swm)
		b.Br(cont)
		b.SetBlock(cont)
		ni := b.Bin(ir.OpAdd, i, x.i(1))
		nacc := b.Bin(ir.OpAdd, acc, i)
		b.Br(head)
		i.Args[1], acc.Args[1] = ni, nacc
		b.SetBlock(exit)
		b.Br(after)
		b.SetBlock(after)
		b.Store(b.Chain(out, x.i(0), x.i(0)), acc)
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}},
	{"short_circuit", func(x *tb) *ir.Module {
		ts := x.ts
		out := x.buf("out", 0, 0, ts.U32, 4)
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		entry := f.Blocks[0]
		rhs, join := b.NewBlock("rhs"), b.NewBlock("join")
		b.SetBlock(entry)
		g := b.Extract(b.Load(gid), 0)
		a := b.Bin(ir.OpGt, g, x.u(3))
		b.CondBr(a, rhs, join) // no merge marker: a && b
		b.SetBlock(rhs)
		c := b.Bin(ir.OpLt, g, x.u(9))
		b.Br(join)
		b.SetBlock(join)
		r := b.Phi(ts.Bool, []*ir.Block{entry, rhs}, []ir.Value{x.m.Bool(false), c})
		b.Store(b.Chain(out, x.i(0), g), b.Select(r, x.u(1), x.u(0)))
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{8, 1, 1}
		return x.done()
	}},
	{"switch_fallthrough", func(x *tb) *ir.Module {
		ts := x.ts
		out := x.buf("out", 0, 0, ts.I32, 4)
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		c1, c2, c3, def, merge := b.NewBlock("c1"), b.NewBlock("c2"), b.NewBlock("c3"), b.NewBlock("def"), b.NewBlock("merge")
		g := b.Convert(ts.I32, b.Extract(b.Load(gid), 0))
		b.Selection(merge, ir.HintNone)
		// case 1: falls into case 2; case 2: break; case 3 and default share a body
		b.Switch(g, def, []int64{1, 2, 3}, []*ir.Block{c1, c2, c3})
		b.SetBlock(c1)
		b.Store(b.Chain(out, x.i(0), x.i(0)), x.i(1))
		b.Br(c2)
		b.SetBlock(c2)
		b.Store(b.Chain(out, x.i(0), x.i(1)), x.i(2))
		b.Br(merge)
		b.SetBlock(c3)
		b.Br(def)
		b.SetBlock(def)
		b.Store(b.Chain(out, x.i(0), x.i(2)), x.i(3))
		b.Br(merge)
		b.SetBlock(merge)
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}},
	{"buffers_layout", func(x *tb) *ir.Module {
		ts := x.ts
		inner := x.lay("Inner", 16, ir.Member{Name: "flag", Type: ts.Bool, Offset: 0}, ir.Member{Name: "bits", Type: x.vec(ts.Bool, 3), Offset: 4})
		rm := ts.Matrix(ts.F32, 2, 3)
		cbT := x.lay("Params", 176,
			ir.Member{Name: "dir", Type: x.vec(ts.F32, 3), Offset: 0},
			ir.Member{Name: "scale", Type: ts.F32, Offset: 12},
			ir.Member{Name: "pts", Type: ts.Array(x.vec(ts.F32, 3), 2, 16), Offset: 16},
			ir.Member{Name: "rows", Type: rm, Offset: 48, RowMajor: true, MatrixStride: 16},
			ir.Member{Name: "in", Type: inner, Offset: 80},
			ir.Member{Name: "h", Type: ts.F16, Offset: 96},
			ir.Member{Name: "ids", Type: ts.Array(ts.U32, 4, 16), Offset: 112})
		cb := x.m.AddGlobal("params", ir.SpaceUniform, cbT)
		cb.Set, cb.Binding = 0, 0
		elem := x.lay("Elem", 48, ir.Member{Name: "a", Type: x.vec(ts.F32, 3), Offset: 0}, ir.Member{Name: "n", Type: ts.U32, Offset: 12},
			ir.Member{Name: "m", Type: rm, Offset: 16, RowMajor: true, MatrixStride: 16})
		sb := x.buf("items", 0, 1, elem, 48)
		counters := x.buf("counters", 0, 2, ts.U32, 4)
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		shared := x.m.AddGlobal("hist", ir.SpaceWorkgroup, ts.Array(ts.I32, 16, 0))
		priv := x.m.AddGlobal("seed", ir.SpacePrivate, ts.U32)
		priv.Init = x.m.Uint(7)
		f := x.fn("main", ts.Void)
		b := x.b
		g := b.Extract(b.Load(gid), 0)
		whole := b.Load(cb)
		_ = whole
		pt := b.Load(b.Chain(cb, x.i(2), x.i(1)))
		fl := b.Load(b.Chain(cb, x.i(4), x.i(0)))
		bit := b.Load(b.Chain(cb, x.i(4), x.i(1)))
		id2 := b.Load(b.Chain(cb, x.i(6), x.i(2)))
		hh := b.Load(b.Chain(cb, x.i(5)))
		p := b.Chain(sb, x.i(0), g)
		b.Store(b.Chain(p, x.i(0)), pt)
		b.Store(b.Chain(p, x.i(1)), b.Select(fl, id2, g))
		b.Store(b.Chain(p, x.i(2)), b.Load(b.Chain(cb, x.i(3))))
		old := b.Atomic(ir.AtomicAdd, b.Chain(counters, x.i(0), x.i(0)), x.u(1))
		b.Store(priv, b.Bin(ir.OpAdd, b.Load(priv), old))
		sh := b.Chain(shared, b.Bin(ir.OpAnd, g, x.u(15)))
		so := b.Atomic(ir.AtomicMax, sh, b.Convert(ts.I32, g))
		cx := b.Inst(ir.OpAtomicCompEx, 0, nil, nil, sh, so, x.i(5))
		b.Barrier(ir.BarrierGroupSync | ir.BarrierGroupMemory)
		_ = b.Atomic(ir.AtomicExchange, b.Chain(counters, x.i(0), x.i(1)), b.Convert(ts.U32, cx))
		ok := b.Bin(ir.OpAnd, b.Extract(bit, 1), b.Bin(ir.OpGt, b.Convert(ts.F32, hh), x.f(0)))
		skip, tail := b.NewBlock("discardlike"), b.NewBlock("tail")
		b.Selection(tail, ir.HintNone)
		b.CondBr(ok, skip, tail)
		b.SetBlock(skip)
		b.Store(b.Chain(counters, x.i(0), x.i(2)), b.Load(priv))
		b.Br(tail)
		b.SetBlock(tail)
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{16, 1, 1}
		return x.done()
	}},
	{"storage_images", func(x *tb) *ir.Module {
		ts := x.ts
		rw := x.m.AddGlobal("rw", ir.SpaceUniformConstant, ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.Dim2D, Storage: true, Format: "rgba8"}))
		rw.Set, rw.Binding = 0, 0
		wo := x.m.AddGlobal("wo", ir.SpaceUniformConstant, ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.Dim3D, Storage: true, Format: "rgba8"}))
		wo.Set, wo.Binding = 0, 1
		sampled := x.m.AddGlobal("tex", ir.SpaceUniformConstant, ts.Array(ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.Dim2D}), 3, 0))
		sampled.Set, sampled.Binding = 0, 2
		smp := x.m.AddGlobal("smp", ir.SpaceUniformConstant, ts.Array(ts.Sampler(false), 2, 0))
		smp.Set, smp.Binding = 0, 3
		buf := x.m.AddGlobal("tb", ir.SpaceUniformConstant, ts.Image(ir.ImageDesc{Sampled: ts.U32, Dim: ir.DimBuffer}))
		buf.Set, buf.Binding = 0, 4
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		g := b.Load(gid)
		c2 := b.Convert(x.vec(ts.I32, 2), b.Shuffle(g, g, 0, 1))
		c3 := b.Convert(x.vec(ts.I32, 3), g)
		v := b.Inst(ir.OpTexLoad, 0, nil, nil, rw, c2)
		b.Inst(ir.OpTexStore, 0, nil, nil, rw, c2, b.Bin(ir.OpMul, v, x.f(2)))
		b.Inst(ir.OpTexStore, 0, nil, nil, wo, c3, v)
		uv := b.Construct(x.vec(ts.F32, 2), x.f(0.5), x.f(0.25))
		s1 := b.Inst(ir.OpTexSampleLevel, 0, nil, nil, b.Chain(sampled, b.Convert(ts.I32, b.Extract(g, 1))), b.Chain(smp, x.i(1)), uv, x.f(0))
		sz := b.Inst(ir.OpTexQuerySize, 0, x.vec(ts.U32, 3), nil, wo)
		tl := b.Inst(ir.OpTexLoad, 0, nil, nil, buf, b.Convert(ts.I32, b.Extract(g, 0)))
		b.Inst(ir.OpTexStore, 0, nil, nil, rw, c2, b.Bin(ir.OpAdd, s1, b.Convert(x.vec(ts.F32, 4), tl)))
		_ = sz
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{8, 8, 1}
		return x.done()
	}},
	{"helper_with_state", func(x *tb) *ir.Module {
		ts := x.ts
		out := x.buf("out", 0, 0, ts.F32, 4)
		shared := x.m.AddGlobal("tile", ir.SpaceWorkgroup, ts.Array(ts.F32, 64, 0))
		counter := x.m.AddGlobal("counter", ir.SpacePrivate, ts.F32)
		lid := x.builtin("lid", ir.SpaceInput, ts.U32, ir.BuiltInLocalInvocationIndex)
		pbr := x.m.AddFunc("bump", ts.F32, &ir.Param{Name: "k", Ty: ts.U32})
		x.b.SetFunc(pbr)
		x.b.SetBlock(pbr.NewBlock("entry"))
		old := x.b.Load(x.b.Chain(shared, pbr.Params[0]))
		x.b.Store(counter, x.b.Bin(ir.OpAdd, x.b.Load(counter), old))
		x.b.Store(x.b.Chain(shared, pbr.Params[0]), x.b.Bin(ir.OpMul, old, x.f(2)))
		x.b.Ret(x.b.Load(counter))
		f := x.fn("main", ts.Void)
		b := x.b
		l := b.Load(lid)
		r := b.Call(pbr, l)
		b.Store(b.Chain(out, x.i(0), l), r)
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{64, 1, 1}
		return x.done()
	}},
	{"pixel_io", func(x *tb) *ir.Module {
		ts := x.ts
		uv := x.in("uv", x.vec(ts.F32, 2), 0)
		flat := x.in("id", ts.U32, 1)
		lin := x.in("lin", ts.F32, 2)
		lin.NoPerspective = true
		fc := x.builtin("fc", ir.SpaceInput, x.vec(ts.F32, 4), ir.BuiltInFragCoord)
		ff := x.builtin("ff", ir.SpaceInput, ts.Bool, ir.BuiltInFrontFacing)
		c0 := x.out("c0", x.vec(ts.F32, 4), 0)
		c1 := x.out("c1", x.vec(ts.I32, 2), 1)
		f := x.fn("ps", ts.Void)
		b := x.b
		front := b.Load(ff)
		v := b.Load(uv)
		t := b.Select(front, b.Load(fc), b.Construct(x.vec(ts.F32, 4), v, b.Load(lin), x.f(1)))
		b.Store(c0, t)
		b.Store(c1, b.Construct(x.vec(ts.I32, 2), b.Convert(ts.I32, b.Load(flat)), x.i(1)))
		b.Ret(nil)
		x.m.AddEntry("ps", ir.StageFragment, f)
		return x.done()
	}},
}
