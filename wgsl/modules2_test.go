package wgsl_test

import (
	"recursiveai.org/go/oneshader/ir"
)

// More hand-built modules: control flow that needs flags and hoisting, atomics, halves, storage textures,
// stage variables and dynamic buffer indexing.
func init() {
	modCases = append(modCases, modCase{"loop_break_in_switch", func(x *tb) *ir.Module {
		ts := x.ts
		out := x.buf("out", 0, 0, ts.I32, 4)
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		entry := f.Blocks[0]
		head, body := b.NewBlock("head"), b.NewBlock("body")
		c0, c1, def, smerge := b.NewBlock("c0"), b.NewBlock("c1"), b.NewBlock("def"), b.NewBlock("smerge")
		cont, exit := b.NewBlock("cont"), b.NewBlock("exit")
		b.SetBlock(entry)
		i := b.Alloca(ts.I32, "i")
		b.Store(i, x.i(0))
		n := b.Convert(ts.I32, b.Extract(b.Load(gid), 0))
		b.Br(head)
		b.SetBlock(head)
		b.Loop(exit, cont, ir.HintNone)
		b.Br(body)
		b.SetBlock(body)
		b.Selection(smerge, ir.HintNone)
		b.Switch(b.Bin(ir.OpRem, b.Load(i), x.i(4)), def, []int64{0, 1}, []*ir.Block{c0, c1})
		b.SetBlock(c0)
		b.Br(exit) // break out of the loop from inside the switch
		b.SetBlock(c1)
		b.Br(cont) // continue from inside the switch
		b.SetBlock(def)
		b.Store(b.Chain(out, x.i(0), b.Load(i)), n)
		b.Br(smerge)
		b.SetBlock(smerge)
		b.Br(cont)
		b.SetBlock(cont)
		b.Store(i, b.Bin(ir.OpAdd, b.Load(i), x.i(1)))
		b.Br(head)
		b.SetBlock(exit)
		b.Store(b.Chain(out, x.i(0), x.i(99)), b.Load(i))
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}}, modCase{"phi_swap", func(x *tb) *ir.Module {
		ts := x.ts
		out := x.buf("out", 0, 0, ts.I32, 4)
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		entry := f.Blocks[0]
		head, body, cont, exit := b.NewBlock("head"), b.NewBlock("body"), b.NewBlock("cont"), b.NewBlock("exit")
		b.SetBlock(entry)
		n := b.Convert(ts.I32, b.Extract(b.Load(gid), 0))
		b.Br(head)
		b.SetBlock(head)
		b.Loop(exit, cont, ir.HintNone)
		pa := b.Phi(ts.I32, []*ir.Block{entry, cont}, []ir.Value{x.i(1), x.i(0)}) // patched below
		pb := b.Phi(ts.I32, []*ir.Block{entry, cont}, []ir.Value{x.i(2), x.i(0)})
		pi := b.Phi(ts.I32, []*ir.Block{entry, cont}, []ir.Value{x.i(0), x.i(0)})
		b.Br(body)
		b.SetBlock(body)
		b.CondBr(b.Bin(ir.OpLt, pi, n), cont, exit)
		b.SetBlock(cont)
		inext := b.Bin(ir.OpAdd, pi, x.i(1))
		b.Br(head)
		// the swap: a' = b, b' = a, i' = i + 1
		pa.Args[1], pb.Args[1], pi.Args[1] = pb, pa, inext
		b.SetBlock(exit)
		b.Store(b.Chain(out, x.i(0), x.i(0)), b.Bin(ir.OpAdd, b.Bin(ir.OpMul, pa, x.i(10)), pb))
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}}, modCase{"value_used_after_arm", func(x *tb) *ir.Module {
		ts := x.ts
		out := x.buf("out", 0, 0, ts.F32, 4)
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		entry := f.Blocks[0]
		thenB, elseB, merge := b.NewBlock("then"), b.NewBlock("else"), b.NewBlock("merge")
		b.SetBlock(entry)
		g := b.Extract(b.Load(gid), 0)
		b.Selection(merge, ir.HintNone)
		b.CondBr(b.Bin(ir.OpLt, g, x.u(4)), thenB, elseB)
		b.SetBlock(thenB)
		v := b.Bin(ir.OpMul, b.Convert(ts.F32, g), x.f(2)) // defined in the arm, used after the if
		b.Br(merge)
		b.SetBlock(elseB)
		b.Ret(nil)
		b.SetBlock(merge)
		b.Store(b.Chain(out, x.i(0), x.i(0)), v)
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}}, modCase{"switch_fallthrough", func(x *tb) *ir.Module {
		ts := x.ts
		out := x.buf("out", 0, 0, ts.I32, 4)
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		entry := f.Blocks[0]
		c0, c1, def, merge := b.NewBlock("c0"), b.NewBlock("c1"), b.NewBlock("def"), b.NewBlock("merge")
		b.SetBlock(entry)
		g := b.Convert(ts.I32, b.Extract(b.Load(gid), 0))
		b.Selection(merge, ir.HintNone)
		b.Switch(g, def, []int64{0, 1, 2}, []*ir.Block{c0, c1, c1})
		b.SetBlock(c0)
		b.Store(b.Chain(out, x.i(0), x.i(0)), x.i(1))
		b.Br(c1) // runs into the next case
		b.SetBlock(c1)
		b.Store(b.Chain(out, x.i(0), x.i(1)), x.i(2))
		b.Br(merge)
		b.SetBlock(def)
		b.Br(merge)
		b.SetBlock(merge)
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}}, modCase{"atomics_signed", func(x *tb) *ir.Module {
		ts := x.ts
		sb := x.buf("sb", 0, 0, ts.I32, 4)
		wg := x.m.AddGlobal("wg", ir.SpaceWorkgroup, ts.Array(ts.I32, 8, 0))
		cnt := x.m.AddGlobal("cnt", ir.SpaceWorkgroup, ts.U32)
		lid := x.builtin("lid", ir.SpaceInput, ts.U32, ir.BuiltInLocalInvocationIndex)
		f := x.fn("main", ts.Void)
		b := x.b
		l := b.Convert(ts.I32, b.Load(lid))
		p := b.Chain(sb, x.i(0), x.i(0))
		b.Atomic(ir.AtomicMin, p, l)
		b.Atomic(ir.AtomicMax, b.Chain(sb, x.i(0), x.i(1)), l)
		o := b.Atomic(ir.AtomicAdd, b.Chain(sb, x.i(0), x.i(2)), l)
		cx := b.Inst(ir.OpAtomicCompEx, 0, nil, nil, b.Chain(sb, x.i(0), x.i(3)), x.i(5), o)
		b.Inst(ir.OpAtomicStore, 0, nil, nil, b.Chain(sb, x.i(0), x.i(4)), cx)
		ld := b.Inst(ir.OpAtomicLoad, 0, nil, nil, b.Chain(sb, x.i(0), x.i(5)))
		w := b.Chain(wg, b.Bin(ir.OpAnd, l, x.i(7)))
		b.Atomic(ir.AtomicMax, w, ld)
		wx := b.Inst(ir.OpAtomicCompEx, 0, nil, nil, w, x.i(1), x.i(2))
		b.Atomic(ir.AtomicOr, cnt, b.Convert(ts.U32, wx))
		b.Barrier(ir.BarrierGroupSync | ir.BarrierGroupMemory)
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{8, 1, 1}
		return x.done()
	}}, modCase{"halves", func(x *tb) *ir.Module {
		ts := x.ts
		hb := x.buf("half", 0, 0, ts.F16, 2)
		h2 := x.buf("half2", 0, 1, x.vec(ts.F16, 2), 4)
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		g := b.Convert(ts.I32, b.Extract(b.Load(gid), 0))
		h := b.Load(b.Chain(hb, x.i(0), g))
		v := b.Load(b.Chain(h2, x.i(0), g))
		hf := b.Convert(ts.F16, b.Bin(ir.OpMul, b.Convert(ts.F32, h), x.f(2)))
		b.Store(b.Chain(hb, x.i(0), b.Bin(ir.OpAdd, g, x.i(1))), b.Bin(ir.OpAdd, hf, b.Extract(v, 0)))
		b.Store(b.Chain(h2, x.i(0), g), b.Intrinsic(ir.IntrAbs, v))
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{4, 1, 1}
		return x.done()
	}}, modCase{"storage_textures", func(x *tb) *ir.Module {
		ts := x.ts
		wimg := x.m.AddGlobal("wimg", ir.SpaceUniformConstant, ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.Dim2D, Storage: true, Format: "rgba8"}))
		wimg.Set, wimg.Binding = 0, 0
		rw := x.m.AddGlobal("rw", ir.SpaceUniformConstant, ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.Dim2D, Storage: true, Format: "r32f"}))
		rw.Set, rw.Binding = 0, 1
		arr := x.m.AddGlobal("arr", ir.SpaceUniformConstant, ts.Image(ir.ImageDesc{Sampled: ts.U32, Dim: ir.Dim2D, Arrayed: true, Storage: true, Format: "r32ui"}))
		arr.Set, arr.Binding = 0, 2
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		g := b.Extract(b.Load(gid), 0)
		xy := b.Construct(x.vec(ts.I32, 2), b.Convert(ts.I32, g), x.i(0))
		xyl := b.Construct(x.vec(ts.I32, 3), b.Convert(ts.I32, g), x.i(0), x.i(1))
		old := b.Inst(ir.OpTexLoad, 0, nil, nil, rw, xy)
		b.Inst(ir.OpTexStore, 0, nil, nil, rw, xy, b.Bin(ir.OpAdd, old, b.Construct(x.vec(ts.F32, 4), x.f(1))))
		b.Inst(ir.OpTexStore, 0, nil, nil, wimg, xy, old)
		u := b.Inst(ir.OpTexLoad, 0, nil, nil, arr, xyl)
		b.Inst(ir.OpTexStore, 0, nil, nil, arr, xyl, u)
		sz := b.Inst(ir.OpTexQuerySize, 0, x.vec(ts.U32, 3), nil, arr)
		b.Inst(ir.OpTexStore, 0, nil, nil, arr, xyl, b.Construct(x.vec(ts.U32, 4), b.Extract(sz, 0), b.Extract(sz, 1), b.Extract(sz, 2), x.u(0)))
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{8, 1, 1}
		return x.done()
	}}, modCase{"stage_variables", func(x *tb) *ir.Module {
		ts := x.ts
		m22 := ts.Matrix(ts.F32, 2, 2)
		pos := x.in("pos", x.vec(ts.F32, 3), 0)
		idx := x.in("id", ts.U32, 1)
		mi := x.in("mat", m22, 2)
		ai := x.in("arr", ts.Array(x.vec(ts.F32, 2), 2, 0), 4)
		vid := x.builtin("vid", ir.SpaceInput, ts.I32, ir.BuiltInVertexIndex)
		sv := x.builtin("sv", ir.SpaceOutput, x.vec(ts.F32, 4), ir.BuiltInPosition)
		oid := x.out("oid", ts.U32, 0)
		oc := x.out("oc", x.vec(ts.F32, 4), 1)
		om := x.out("om", m22, 2)
		f := x.fn("vs", ts.Void)
		b := x.b
		p3 := b.Load(pos)
		b.Store(sv, b.Construct(x.vec(ts.F32, 4), p3, x.f(1)))
		b.Store(oid, b.Bin(ir.OpAdd, b.Load(idx), b.Convert(ts.U32, b.Load(vid))))
		a0 := b.Load(b.Chain(ai, x.i(0)))
		a1 := b.Load(b.Chain(ai, x.i(1)))
		b.Store(oc, b.Construct(x.vec(ts.F32, 4), a0, a1))
		b.Store(om, b.Load(mi))
		b.Ret(nil)
		x.m.AddEntry("vs", ir.StageVertex, f)
		f2 := x.fn("ps", ts.Void)
		pid := x.in("pid", ts.U32, 0)
		pc := x.in("pc", x.vec(ts.F32, 4), 1)
		pm := x.in("pm", m22, 2)
		cp := x.in("cperp", x.vec(ts.F32, 2), 4)
		cp.NoPerspective, cp.Centroid = true, true
		ff := x.builtin("front", ir.SpaceInput, ts.Bool, ir.BuiltInFrontFacing)
		fc := x.builtin("fragcoord", ir.SpaceInput, x.vec(ts.F32, 4), ir.BuiltInFragCoord)
		sm := x.builtin("smask", ir.SpaceOutput, ts.U32, ir.BuiltInSampleMask)
		col := x.out("col", x.vec(ts.F32, 4), 0)
		b.SetFunc(f2)
		b.SetBlock(f2.Blocks[0])
		r0 := b.Extract(b.Load(pm), 1)
		fl := b.Select(b.Load(ff), x.f(1), x.f(-1))
		b.Store(col, b.Bin(ir.OpMul, b.Bin(ir.OpAdd, b.Load(pc), b.Construct(x.vec(ts.F32, 4), r0, b.Load(cp))), fl))
		b.Store(sm, b.Bin(ir.OpAdd, b.Load(pid), b.Convert(ts.U32, b.Extract(b.Load(fc), 0))))
		b.Ret(nil)
		x.m.AddEntry("ps", ir.StageFragment, f2)
		return x.done()
	}}, modCase{"dynamic_buffer_index", func(x *tb) *ir.Module {
		ts := x.ts
		m34 := ts.Matrix(ts.F32, 3, 4)
		el := x.lay("El", 96, ir.Member{Name: "m", Type: m34, Offset: 0, MatrixStride: 16}, ir.Member{Name: "flag", Type: ts.Bool, Offset: 64},
			ir.Member{Name: "v", Type: x.vec(ts.I32, 3), Offset: 68}, ir.Member{Name: "w", Type: ts.F32, Offset: 80})
		sb := x.buf("sb", 0, 0, el, 96)
		out := x.buf("out", 0, 1, ts.F32, 4)
		cbt := x.lay("Cb", 64, ir.Member{Name: "m", Type: ts.Array(m34, 1, 64), Offset: 0, MatrixStride: 16})
		cb := x.m.AddGlobal("cb", ir.SpaceUniform, cbt)
		cb.Set, cb.Binding = 0, 2
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		g := b.Convert(ts.I32, b.Extract(b.Load(gid), 0))
		j := b.Bin(ir.OpAnd, g, x.i(3))
		i := b.Bin(ir.OpAnd, g, x.i(1))
		elem := b.Chain(sb, x.i(0), g)
		rowp := b.Chain(elem, x.i(0), i)                   // row i of a column-major matrix: strided
		cell := b.Load(b.Chain(rowp, j))                   // dynamic column
		whole := b.Load(b.Chain(elem, x.i(0)))             // the whole matrix
		fl := b.Load(b.Chain(elem, x.i(1)))                // bool
		vv := b.Load(b.Chain(elem, x.i(2)))                // vec3<i32> at a 4-aligned offset
		b.Store(b.Chain(elem, x.i(1)), b.Un(ir.OpNot, fl)) // bool store
		b.Store(b.Chain(elem, x.i(0), i), b.Construct(x.vec(ts.F32, 4), cell, cell, cell, cell))
		b.Store(b.Chain(elem, x.i(0)), whole)
		cm := b.Load(b.Chain(cb, x.i(0), x.i(0), i, j))
		s := b.Bin(ir.OpAdd, b.Bin(ir.OpAdd, cell, b.Convert(ts.F32, b.Extract(vv, 1))), b.Bin(ir.OpAdd, b.Extract(b.Extract(whole, 2), 3), cm))
		b.Store(b.Chain(out, x.i(0), g), s)
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{4, 1, 1}
		return x.done()
	}})
}
