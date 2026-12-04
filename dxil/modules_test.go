package dxil_test

import (
	"fmt"
	"testing"

	"recursiveai.org/go/oneshader/ir"
)

// A table of hand-built modules. Each covers a slice of what the SPIR-V back end must express; the tests
// emit every one, check the bytes are stable and, when a validator is available, validate them.

type tb struct {
	t  testing.TB
	m  *ir.Module
	ts *ir.Types
	b  *ir.Builder
}

func newTB(t testing.TB) *tb {
	m := ir.NewModule()
	return &tb{t: t, m: m, ts: m.Types, b: ir.NewBuilder(m)}
}

// fn starts a function with an entry block and makes it current.
func (x *tb) fn(name string, ret *ir.Type, params ...*ir.Param) *ir.Func {
	f := x.m.AddFunc(name, ret, params...)
	x.b.SetFunc(f)
	x.b.SetBlock(f.NewBlock("entry"))
	return f
}

func (x *tb) done() *ir.Module {
	if err := x.b.Err(); err != nil {
		x.t.Fatalf("builder: %v", err)
	}
	return x.m
}

func (x *tb) vec(e *ir.Type, n int) *ir.Type { return x.ts.Vector(e, n) }

// lay makes a laid-out struct.
func (x *tb) lay(name string, size int, ms ...ir.Member) *ir.Type {
	return x.ts.Struct(name, ms, true, size)
}

// buf adds a storage buffer holding a runtime array of elem with the given stride.
func (x *tb) buf(name string, set, binding int, elem *ir.Type, stride int) *ir.Global {
	t := x.lay(name+"_t", 0, ir.Member{Name: "data", Type: x.ts.Array(elem, 0, stride), Offset: 0})
	g := x.m.AddGlobal(name, ir.SpaceStorage, t)
	g.Set, g.Binding = set, binding
	return g
}

func (x *tb) in(name string, t *ir.Type, loc int) *ir.Global {
	g := x.m.AddGlobal(name, ir.SpaceInput, t)
	g.Location = loc
	return g
}

func (x *tb) out(name string, t *ir.Type, loc int) *ir.Global {
	g := x.m.AddGlobal(name, ir.SpaceOutput, t)
	g.Location = loc
	return g
}

func (x *tb) builtin(name string, sp ir.Space, t *ir.Type, bi ir.BuiltIn) *ir.Global {
	g := x.m.AddGlobal(name, sp, t)
	g.BuiltIn = bi
	return g
}

func (x *tb) i(v int32) *ir.Const   { return x.m.Int(v) }
func (x *tb) u(v uint32) *ir.Const  { return x.m.Uint(v) }
func (x *tb) f(v float32) *ir.Const { return x.m.Float(v) }

type modCase struct {
	name  string
	build func(*tb) *ir.Module
}

var modCases = []modCase{
	{"num_workgroups", func(x *tb) *ir.Module {
		ts := x.ts
		out := x.buf("out", 0, 0, ts.U32, 4)
		nw := x.builtin("nw", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInNumWorkgroups)
		f := x.fn("main", ts.Void)
		b := x.b
		b.Store(b.Chain(out, x.i(0), x.i(0)), b.Extract(b.Load(nw), 0))
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}},
	{"compute_structured", func(x *tb) *ir.Module {
		ts := x.ts
		out := x.buf("out", 0, 0, ts.F32, 4)
		shared := x.m.AddGlobal("tile", ir.SpaceWorkgroup, ts.Array(ts.F32, 64, 0))
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		lid := x.builtin("lid", ir.SpaceInput, ts.U32, ir.BuiltInLocalInvocationIndex)
		f := x.fn("main", ts.Void)
		b := x.b
		l := b.Load(lid)
		g := b.Extract(b.Load(gid), 0)
		cf := b.Convert(ts.F32, g)
		b.Store(b.Chain(shared, l), cf)
		b.Barrier(ir.BarrierGroupSync | ir.BarrierGroupMemory)
		nx := b.Bin(ir.OpAnd, b.Bin(ir.OpAdd, l, x.u(1)), x.u(63))
		v := b.Load(b.Chain(shared, nx))
		b.Store(b.Chain(out, x.i(0), g), v)
		b.Ret(nil)
		e := x.m.AddEntry("main", ir.StageCompute, f)
		e.WorkgroupSize = [3]int{64, 1, 1}
		return x.done()
	}},
	{"vertex_cbuffer_push", func(x *tb) *ir.Module {
		ts := x.ts
		m44 := ts.Matrix(ts.F32, 4, 4)
		cb := x.lay("Frame", 80, ir.Member{Name: "mvp", Type: m44, Offset: 0, MatrixStride: 16}, ir.Member{Name: "tint", Type: x.vec(ts.F32, 4), Offset: 64})
		cbg := x.m.AddGlobal("frame", ir.SpaceUniform, cb)
		cbg.Set, cbg.Binding = 0, 0
		pc := x.lay("Push", 16, ir.Member{Name: "scale", Type: ts.F32, Offset: 0}, ir.Member{Name: "off", Type: x.vec(ts.F32, 2), Offset: 8})
		pcg := x.m.AddGlobal("push", ir.SpacePushConstant, pc)
		pos := x.in("pos", x.vec(ts.F32, 3), 0)
		col := x.out("color", x.vec(ts.F32, 4), 0)
		sv := x.builtin("sv_position", ir.SpaceOutput, x.vec(ts.F32, 4), ir.BuiltInPosition)
		f := x.fn("vs", ts.Void)
		b := x.b
		p3 := b.Load(pos)
		scale := b.Load(b.Chain(pcg, x.i(0)))
		p3s := b.Bin(ir.OpMul, p3, scale)
		p4 := b.Construct(x.vec(ts.F32, 4), p3s, x.f(1))
		mvp := b.Load(b.Chain(cbg, x.i(0)))
		clip := b.Bin(ir.OpMatMul, mvp, p4)
		b.Store(sv, clip)
		b.Store(col, b.Load(b.Chain(cbg, x.i(1))))
		b.Ret(nil)
		x.m.AddEntry("vs", ir.StageVertex, f)
		return x.done()
	}},
	{"pixel_textures", func(x *tb) *ir.Module {
		ts := x.ts
		img2 := ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.Dim2D})
		tex := x.m.AddGlobal("tex", ir.SpaceUniformConstant, img2)
		tex.Set, tex.Binding = 0, 0
		smp := x.m.AddGlobal("smp", ir.SpaceUniformConstant, ts.Sampler(false))
		smp.Set, smp.Binding = 0, 1
		cmp := x.m.AddGlobal("cmp", ir.SpaceUniformConstant, ts.Sampler(true))
		cmp.Set, cmp.Binding = 0, 2
		depth := x.m.AddGlobal("shadow", ir.SpaceUniformConstant, ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.Dim2D, Depth: true}))
		depth.Set, depth.Binding = 0, 3
		arr := x.m.AddGlobal("layers", ir.SpaceUniformConstant, ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.Dim2D, Arrayed: true}))
		arr.Set, arr.Binding = 0, 4
		ims := x.m.AddGlobal("msaa", ir.SpaceUniformConstant, ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.Dim2D, MS: true}))
		ims.Set, ims.Binding = 0, 5
		uv := x.in("uv", x.vec(ts.F32, 2), 0)
		col := x.out("color", x.vec(ts.F32, 4), 0)
		f := x.fn("ps", ts.Void)
		b := x.b
		v2 := b.Load(uv)
		s0 := b.Inst(ir.OpTexSample, 0, nil, []int64{1, -1}, tex, smp, v2)
		s1 := b.Inst(ir.OpTexSampleLevel, 0, nil, nil, tex, smp, v2, x.f(2))
		s2 := b.Inst(ir.OpTexSampleBias, 0, nil, nil, tex, smp, v2, x.f(0.5))
		dx, dy := b.Deriv(ir.DerivDdx, v2), b.Deriv(ir.DerivDdy, v2)
		s3 := b.Inst(ir.OpTexSampleGrad, 0, nil, nil, tex, smp, v2, dx, dy)
		g := b.Inst(ir.OpTexGather, 0, nil, []int64{1}, tex, smp, v2)
		sh := b.Inst(ir.OpTexSampleCmp, 0, nil, nil, depth, cmp, v2, x.f(0.5))
		sh0 := b.Inst(ir.OpTexSampleCmpLvl0, 0, nil, nil, depth, cmp, v2, x.f(0.5))
		coord3 := b.Construct(x.vec(ts.F32, 3), v2, x.f(1))
		la := b.Inst(ir.OpTexSample, 0, nil, nil, arr, smp, coord3)
		ld := b.Inst(ir.OpTexLoad, 0, nil, nil, tex, b.Construct(x.vec(ts.I32, 2), x.i(1), x.i(2)), x.i(0))
		ms := b.Inst(ir.OpTexLoad, 0, nil, nil, ims, b.Construct(x.vec(ts.I32, 2), x.i(1), x.i(2)), x.i(1))
		sz := b.Inst(ir.OpTexQuerySize, 0, x.vec(ts.U32, 2), nil, tex, x.i(0))
		lv := b.Inst(ir.OpTexQueryLevels, 0, nil, nil, tex)
		sm := b.Inst(ir.OpTexQuerySamples, 0, nil, nil, ims)
		szf := b.Convert(ts.F32, b.Extract(sz, 0))
		lvf := b.Convert(ts.F32, b.Bin(ir.OpAdd, lv, sm))
		sum := b.Bin(ir.OpAdd, b.Bin(ir.OpAdd, s0, s1), b.Bin(ir.OpAdd, s2, s3))
		sum = b.Bin(ir.OpAdd, b.Bin(ir.OpAdd, sum, g), b.Bin(ir.OpAdd, ld, ms))
		sum = b.Bin(ir.OpAdd, sum, la)
		scal := b.Bin(ir.OpAdd, b.Bin(ir.OpAdd, sh, sh0), b.Bin(ir.OpAdd, szf, lvf))
		discardIf := b.Bin(ir.OpLt, scal, x.f(-1000))
		thenB, elseB, merge := b.NewBlock("discard"), b.NewBlock("keep"), b.NewBlock("merge")
		b.Selection(merge, ir.HintFlatten)
		b.CondBr(discardIf, thenB, elseB)
		b.SetBlock(thenB)
		b.Kill()
		b.SetBlock(elseB)
		b.Br(merge)
		b.SetBlock(merge)
		b.Store(col, b.Bin(ir.OpMul, sum, scal))
		b.Ret(nil)
		e := x.m.AddEntry("ps", ir.StageFragment, f)
		e.EarlyFragmentTests = true
		return x.done()
	}},
	{"control_flow", func(x *tb) *ir.Module {
		ts := x.ts
		out := x.buf("out", 0, 0, ts.I32, 4)
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		entry := f.Blocks[0]
		head, check, body, thenB := b.NewBlock("head"), b.NewBlock("check"), b.NewBlock("body"), b.NewBlock("then")
		bodyMerge, cont, exit := b.NewBlock("body.merge"), b.NewBlock("cont"), b.NewBlock("exit")
		c0, c1, def, smerge := b.NewBlock("case0"), b.NewBlock("case1"), b.NewBlock("default"), b.NewBlock("switch.merge")
		b.SetBlock(entry)
		i := b.Alloca(ts.I32, "i")
		acc := b.Alloca(ts.I32, "acc")
		b.Store(i, x.i(0))
		b.Store(acc, x.i(0))
		n := b.Convert(ts.I32, b.Extract(b.Load(gid), 0))
		b.Br(head)
		b.SetBlock(head)
		b.Loop(exit, cont, ir.HintUnroll)
		b.Br(check)
		b.SetBlock(check)
		iv := b.Load(i)
		b.CondBr(b.Bin(ir.OpLt, iv, x.i(10)), body, exit)
		b.SetBlock(body)
		b.Selection(bodyMerge, ir.HintNone)
		b.CondBr(b.Bin(ir.OpEq, b.Bin(ir.OpRem, b.Load(i), x.i(3)), x.i(0)), thenB, bodyMerge)
		b.SetBlock(thenB)
		b.Store(acc, b.Bin(ir.OpAdd, b.Load(acc), b.Load(i)))
		b.Br(bodyMerge)
		b.SetBlock(bodyMerge)
		b.Br(cont)
		b.SetBlock(cont)
		b.Store(i, b.Bin(ir.OpAdd, b.Load(i), x.i(1)))
		b.Br(head)
		b.SetBlock(exit)
		sel := b.Bin(ir.OpAnd, b.Load(acc), x.i(3))
		b.Selection(smerge, ir.HintDontFlatten)
		b.Switch(sel, def, []int64{0, 1}, []*ir.Block{c0, c1})
		b.SetBlock(c0)
		b.Br(smerge)
		b.SetBlock(c1)
		b.Br(smerge)
		b.SetBlock(def)
		b.Br(smerge)
		b.SetBlock(smerge)
		r := b.Phi(ts.I32, []*ir.Block{c0, c1, def}, []ir.Value{x.i(10), x.i(20), n})
		b.Store(b.Chain(out, x.i(0), x.i(0)), r)
		b.Ret(nil)
		e := x.m.AddEntry("main", ir.StageCompute, f)
		e.WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}},
	{"wave_ops", func(x *tb) *ir.Module {
		ts := x.ts
		out := x.buf("out", 0, 0, ts.F32, 4)
		uout := x.buf("uout", 0, 1, ts.U32, 4)
		lane := x.builtin("lane", ir.SpaceInput, ts.U32, ir.BuiltInSubgroupLocalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		l := b.Load(lane)
		fl := b.Convert(ts.F32, l)
		ev := b.Bin(ir.OpEq, b.Bin(ir.OpAnd, l, x.u(1)), x.u(0))
		first := b.Wave(ir.WaveIsFirstLane)
		any := b.Wave(ir.WaveAnyTrue, ev)
		all := b.Wave(ir.WaveAllTrue, ev)
		eq := b.Wave(ir.WaveAllEqual, fl)
		ball := b.Wave(ir.WaveBallot, ev)
		rd := b.Wave(ir.WaveReadLaneAt, fl, x.u(3))
		rf := b.Wave(ir.WaveReadFirst, fl)
		sum := b.Wave(ir.WaveSum, fl)
		prod := b.Wave(ir.WavePrefixProduct, fl)
		mn := b.Wave(ir.WaveMin, l)
		mx := b.Wave(ir.WaveMax, b.Convert(ts.I32, l))
		bor := b.Wave(ir.WaveBitOr, l)
		ps := b.Wave(ir.WavePrefixSum, l)
		cb := b.Wave(ir.WaveCountBits, ev)
		pcb := b.Wave(ir.WavePrefixCountBits, ev)
		qx := b.Wave(ir.QuadSwapX, fl)
		qd := b.Wave(ir.QuadSwapDiagonal, fl)
		qa := b.Wave(ir.QuadReadLaneAt, fl, x.u(2))
		acc := b.Bin(ir.OpAdd, b.Bin(ir.OpAdd, rd, rf), b.Bin(ir.OpAdd, sum, prod))
		acc = b.Bin(ir.OpAdd, acc, b.Bin(ir.OpAdd, qx, b.Bin(ir.OpAdd, qd, qa)))
		b.Store(b.Chain(out, x.i(0), x.i(0)), acc)
		flags := b.Select(b.Bin(ir.OpAnd, b.Bin(ir.OpAnd, first, any), b.Bin(ir.OpAnd, all, eq)), x.u(1), x.u(0))
		t := b.Bin(ir.OpAdd, flags, b.Bin(ir.OpAdd, b.Extract(ball, 0), b.Bin(ir.OpAdd, mn, b.Convert(ts.U32, mx))))
		t = b.Bin(ir.OpAdd, t, b.Bin(ir.OpAdd, bor, b.Bin(ir.OpAdd, ps, b.Bin(ir.OpAdd, cb, pcb))))
		b.Store(b.Chain(uout, x.i(0), x.i(0)), t)
		b.Ret(nil)
		e := x.m.AddEntry("main", ir.StageCompute, f)
		e.WorkgroupSize = [3]int{32, 1, 1}
		return x.done()
	}},
	{"types_16_64", func(x *tb) *ir.Module {
		ts := x.ts
		hb := x.buf("half", 0, 0, ts.F16, 2)
		db := x.buf("dbl", 0, 1, ts.F64, 8)
		lb := x.buf("long", 0, 2, ts.I64, 8)
		sb := x.buf("short", 0, 3, ts.U16, 2)
		pc := x.lay("Push", 4, ir.Member{Name: "k", Type: ts.F16, Offset: 0}, ir.Member{Name: "n", Type: ts.I16, Offset: 2})
		pcg := x.m.AddGlobal("push", ir.SpacePushConstant, pc)
		f := x.fn("main", ts.Void)
		b := x.b
		h := b.Load(b.Chain(hb, x.i(0), x.i(0)))
		k := b.Load(b.Chain(pcg, x.i(0)))
		hf := b.Convert(ts.F32, b.Bin(ir.OpMul, h, k))
		d := b.Convert(ts.F64, hf)
		d2 := b.Intrinsic(ir.IntrAbs, b.Bin(ir.OpAdd, d, b.Load(b.Chain(db, x.i(0), x.i(0)))))
		b.Store(b.Chain(db, x.i(0), x.i(1)), d2)
		l := b.Convert(ts.I64, b.Convert(ts.I32, b.Load(b.Chain(pcg, x.i(1)))))
		b.Store(b.Chain(lb, x.i(0), x.i(0)), b.Bin(ir.OpShl, l, b.Convert(ts.I64, x.i(3))))
		sv := b.Load(b.Chain(sb, x.i(0), x.i(0)))
		b.Store(b.Chain(sb, x.i(0), x.i(1)), b.Bin(ir.OpAdd, sv, b.Convert(ts.U16, b.Convert(ts.I32, hf))))
		b.Store(b.Chain(hb, x.i(0), x.i(1)), b.Convert(ts.F16, hf))
		b.Ret(nil)
		e := x.m.AddEntry("main", ir.StageCompute, f)
		e.WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}},
	{"double_sqrt", func(x *tb) *ir.Module {
		ts := x.ts
		db := x.buf("dbl", 0, 0, ts.F64, 8)
		f := x.fn("main", ts.Void)
		b := x.b
		b.Store(b.Chain(db, x.i(0), x.i(1)), b.Intrinsic(ir.IntrSqrt, b.Load(b.Chain(db, x.i(0), x.i(0)))))
		b.Ret(nil)
		e := x.m.AddEntry("main", ir.StageCompute, f)
		e.WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}},
	{"coop_matrix", func(x *tb) *ir.Module {
		ts := x.ts
		a := x.buf("a", 0, 0, ts.F16, 2)
		bb := x.buf("b", 0, 1, ts.F16, 2)
		c := x.buf("c", 0, 2, ts.F32, 4)
		sh := x.m.AddGlobal("tile", ir.SpaceWorkgroup, ts.Array(ts.F16, 256, 0))
		f := x.fn("main", ts.Void)
		b := x.b
		ta := ts.Coop(ts.F16, 16, 16, ir.CoopA)
		tbb := ts.Coop(ts.F16, 16, 16, ir.CoopB)
		tc := ts.Coop(ts.F32, 16, 16, ir.CoopAcc)
		ma := b.Inst(ir.OpCoopLoad, 0, ta, []int64{0}, b.Chain(a, x.i(0), x.i(0)), x.u(16))
		mb := b.Inst(ir.OpCoopLoad, 0, tbb, []int64{1}, b.Chain(bb, x.i(0), x.i(0)), x.u(16))
		acc := b.Construct(tc, x.f(0))
		r := b.Inst(ir.OpCoopMulAdd, 0, nil, nil, ma, mb, acc)
		b.Inst(ir.OpCoopStore, 0, nil, []int64{0}, b.Chain(c, x.i(0), x.i(0)), r, x.u(16))
		// stage through shared memory, too
		b.Inst(ir.OpCoopStore, 0, nil, []int64{0}, b.Chain(sh, x.i(0)), ma, x.u(16))
		b.Barrier(ir.BarrierGroupSync | ir.BarrierGroupMemory)
		back := b.Inst(ir.OpCoopLoad, 0, ta, []int64{0}, b.Chain(sh, x.i(0)), x.u(16))
		_ = b.Inst(ir.OpCoopLength, 0, nil, nil, back)
		b.Ret(nil)
		e := x.m.AddEntry("main", ir.StageCompute, f)
		e.WorkgroupSize = [3]int{32, 1, 1}
		e.FullSubgroups = true
		return x.done()
	}},
	{"spec_constants", func(x *tb) *ir.Module {
		ts := x.ts
		out := x.buf("out", 0, 0, ts.F32, 4)
		n := x.m.AddSpec(0, "COUNT", ts.U32, 4)
		flag := x.m.AddSpec(1, "FAST", ts.Bool, 1)
		scale := x.m.AddSpec(2, "SCALE", ts.F32, 0x3fc00000)
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		g := b.Extract(b.Load(gid), 0)
		fv := b.Bin(ir.OpMul, b.Convert(ts.F32, n), scale)
		r := b.Select(flag, fv, x.f(0))
		b.Store(b.Chain(out, x.i(0), g), b.Bin(ir.OpAdd, r, b.Convert(ts.F32, b.Bin(ir.OpRem, g, n))))
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{8, 1, 1}
		return x.done()
	}},
	{"matrices", func(x *tb) *ir.Module {
		ts := x.ts
		m34 := ts.Matrix(ts.F32, 3, 4)
		m43 := ts.Matrix(ts.F32, 4, 3)
		m33 := ts.Matrix(ts.F32, 3, 3)
		cb := x.lay("M", 176, ir.Member{Name: "a", Type: m34, Offset: 0, MatrixStride: 16},
			ir.Member{Name: "b", Type: m43, Offset: 64, RowMajor: true, MatrixStride: 16},
			ir.Member{Name: "c", Type: m33, Offset: 128, MatrixStride: 16})
		g := x.m.AddGlobal("m", ir.SpaceUniform, cb)
		g.Set, g.Binding = 0, 0
		out := x.buf("out", 0, 1, ts.F32, 4)
		f := x.fn("main", ts.Void)
		b := x.b
		a := b.Load(b.Chain(g, x.i(0)))
		bm := b.Load(b.Chain(g, x.i(1)))
		c := b.Load(b.Chain(g, x.i(2)))
		prod := b.Bin(ir.OpMatMul, a, bm) // 3x4 * 4x3 = 3x3
		sum := b.Bin(ir.OpAdd, prod, c)
		sc := b.Bin(ir.OpMul, sum, x.f(2))
		tr := b.Un(ir.OpTranspose, sc)
		neg := b.Un(ir.OpNeg, tr)
		ew := b.Bin(ir.OpMul, neg, c)
		v3 := b.Construct(x.vec(ts.F32, 3), x.f(1), x.f(2), x.f(3))
		mv := b.Bin(ir.OpMatMul, ew, v3)
		vm := b.Bin(ir.OpMatMul, v3, ew)
		row := b.Extract(ew, 1)
		el := b.Extract(ew, 2, 1)
		rows := b.Construct(m33, row, row, row)
		scal := b.Construct(m33, x.f(1), x.f(0), x.f(0), x.f(0), x.f(1), x.f(0), x.f(0), x.f(0), x.f(1))
		id := b.Bin(ir.OpAdd, rows, scal)
		ins := b.Insert(id, v3, 1)
		det := b.Intrinsic(ir.IntrDeterminant, ins)
		inv := b.Intrinsic(ir.IntrInverse, ins)
		// a local matrix variable, written through a row pointer
		loc := b.Alloca(m33, "loc")
		b.Store(loc, inv)
		rp := b.Chain(loc, x.i(1))
		b.Store(rp, v3)
		lm := b.Load(loc)
		// degenerate matrices: one row and one column are a vector
		m13 := ts.Matrix(ts.F32, 1, 3)
		m31 := ts.Matrix(ts.F32, 3, 1)
		r13 := b.Construct(m13, v3)
		c31 := b.Construct(m31, x.f(1), x.f(2), x.f(3))
		e13 := b.Extract(r13, 0, 2)
		e31 := b.Extract(c31, 1)
		tot := b.Bin(ir.OpAdd, b.Extract(mv, 0), b.Bin(ir.OpAdd, b.Extract(vm, 1), b.Bin(ir.OpAdd, el, det)))
		tot = b.Bin(ir.OpAdd, tot, b.Bin(ir.OpAdd, b.Extract(lm, 1, 1), b.Bin(ir.OpAdd, e13, e31)))
		b.Store(b.Chain(out, x.i(0), x.i(0)), tot)
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}},
	{"aggregate_copy", func(x *tb) *ir.Module {
		ts := x.ts
		inner := x.lay("Inner", 32, ir.Member{Name: "p", Type: x.vec(ts.F32, 3), Offset: 0}, ir.Member{Name: "w", Type: ts.F32, Offset: 12},
			ir.Member{Name: "id", Type: ts.U32, Offset: 16})
		arr := ts.Array(x.vec(ts.F32, 4), 3, 16)
		outer := x.lay("Outer", 112, ir.Member{Name: "inner", Type: inner, Offset: 0}, ir.Member{Name: "list", Type: arr, Offset: 32},
			ir.Member{Name: "scale", Type: ts.F32, Offset: 80})
		cb := x.m.AddGlobal("cb", ir.SpaceUniform, outer)
		cb.Set, cb.Binding = 0, 0
		sb := x.buf("sb", 0, 1, outer, 112)
		f := x.fn("main", ts.Void)
		b := x.b
		whole := b.Load(cb) // a plain struct: converted member by member
		loc := b.Alloca(whole.Ty, "loc")
		b.Store(loc, whole)
		sc := b.Load(b.Chain(loc, x.i(2)))
		b.Store(b.Chain(loc, x.i(2)), b.Bin(ir.OpMul, sc, x.f(2)))
		again := b.Load(loc)
		b.Store(b.Chain(sb, x.i(0), x.i(1)), again)
		l := b.Load(b.Chain(cb, x.i(1))) // a whole laid-out array
		b.Store(b.Chain(loc, x.i(1)), l)
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}},
	{"descriptors_atomics", func(x *tb) *ir.Module {
		ts := x.ts
		img := ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.Dim2D})
		heap := x.m.AddGlobal("heap", ir.SpaceUniformConstant, ts.Array(img, 0, 0))
		heap.Set, heap.Binding = 1, 0
		samps := x.m.AddGlobal("samps", ir.SpaceUniformConstant, ts.Array(ts.Sampler(false), 4, 0))
		samps.Set, samps.Binding = 1, 1
		store := ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.Dim2D, Storage: true, Format: "rgba8"})
		si := x.m.AddGlobal("rw", ir.SpaceUniformConstant, store)
		si.Set, si.Binding = 1, 2
		bare := ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.Dim2D, Storage: true})
		bi := x.m.AddGlobal("bare", ir.SpaceUniformConstant, bare)
		bi.Set, bi.Binding = 1, 3
		cbs := x.lay("Cb", 16, ir.Member{Name: "v", Type: ts.F32, Offset: 0})
		cbarr := x.m.AddGlobal("cbs", ir.SpaceUniform, ts.Array(cbs, 4, 0))
		cbarr.Set, cbarr.Binding = 1, 4
		counters := x.buf("counters", 0, 0, ts.U32, 4)
		cnt := x.m.AddGlobal("count", ir.SpaceWorkgroup, ts.U32)
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		g := b.Extract(b.Load(gid), 0)
		idx := b.Chain(heap, g)
		idx.NonUniform = true
		sp := b.Chain(samps, b.Bin(ir.OpAnd, g, x.u(3)))
		uv := b.Construct(x.vec(ts.F32, 2), x.f(0.5), x.f(0.5))
		col := b.Inst(ir.OpTexSampleLevel, 0, nil, nil, idx, sp, uv, x.f(0))
		xy := b.Construct(x.vec(ts.I32, 2), x.i(1), x.i(1))
		b.Inst(ir.OpTexStore, 0, nil, nil, si, xy, col)
		rd := b.Inst(ir.OpTexLoad, 0, nil, nil, bi, xy)
		b.Inst(ir.OpTexStore, 0, nil, nil, bi, xy, rd)
		cv := b.Load(b.Chain(cbarr, b.Convert(ts.I32, g), x.i(0)))
		old := b.Atomic(ir.AtomicAdd, b.Chain(counters, x.i(0), x.i(0)), b.Convert(ts.U32, cv))
		b.Atomic(ir.AtomicMax, cnt, old)
		b.Atomic(ir.AtomicExchange, b.Chain(counters, x.i(0), x.i(1)), old)
		cx := b.Inst(ir.OpAtomicCompEx, 0, nil, nil, b.Chain(counters, x.i(0), x.i(2)), x.u(1), x.u(2))
		ld := b.Inst(ir.OpAtomicLoad, 0, nil, nil, cnt)
		b.Inst(ir.OpAtomicStore, 0, nil, nil, b.Chain(counters, x.i(0), x.i(3)), b.Bin(ir.OpAdd, cx, ld))
		b.Barrier(ir.BarrierDevice)
		b.Barrier(ir.BarrierImage | ir.BarrierGroupSync)
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{8, 1, 1}
		return x.done()
	}},
	{"texture_atomics", func(x *tb) *ir.Module {
		ts := x.ts
		for i, e := range []*ir.Type{ts.U32, ts.I32} {
			im := x.m.AddGlobal(fmt.Sprintf("tex%d", i), ir.SpaceUniformConstant, ts.Image(ir.ImageDesc{Sampled: e, Dim: ir.Dim2D, Storage: true, Format: []string{"r32ui", "r32i"}[i]}))
			im.Set, im.Binding = 0, i
		}
		f := x.fn("main", ts.Void)
		b := x.b
		xy := b.Construct(x.vec(ts.I32, 2), x.i(1), x.i(2))
		for i, e := range []*ir.Type{ts.U32, ts.I32} {
			im := x.m.Globals[i]
			v := b.Convert(e, x.u(5))
			for k := ir.AtomicAdd; k < ir.AtomicExchange+1; k++ {
				b.Inst(ir.OpTexAtomic, uint8(k), nil, nil, im, xy, v)
			}
			b.Inst(ir.OpTexAtomicCompEx, 0, nil, nil, im, xy, v, v)
		}
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}},
	{"cbuffer_dynamic_lane", func(x *tb) *ir.Module {
		// A constant buffer vector and a 16-bit vector indexed by a value known only at run time: elements less than a row apart.
		ts := x.ts
		cb := x.lay("Splits", 32, ir.Member{Name: "depth", Type: x.vec(ts.F32, 4), Offset: 0}, ir.Member{Name: "small", Type: x.vec(ts.I16, 4), Offset: 16})
		cbg := x.m.AddGlobal("splits", ir.SpaceUniform, cb)
		cbg.Set, cbg.Binding = 0, 0
		out := x.buf("out", 0, 1, ts.F32, 4)
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		i := b.Convert(ts.I32, b.Extract(b.Load(gid), 0))
		d := b.Load(b.Chain(cbg, x.i(0), i))
		s := b.Convert(ts.F32, b.Load(b.Chain(cbg, x.i(1), i)))
		b.Store(b.Chain(out, x.i(0), x.i(0)), b.Bin(ir.OpAdd, d, s))
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{4, 1, 1}
		return x.done()
	}},
	{"struct_copy_dead_loads", func(x *tb) *ir.Module {
		// A whole structure is loaded and one member used: the loads of the others have no users.
		ts := x.ts
		el := x.lay("Item", 48, ir.Member{Name: "a", Type: x.vec(ts.F32, 4), Offset: 0}, ir.Member{Name: "b", Type: x.vec(ts.F32, 4), Offset: 16}, ir.Member{Name: "c", Type: x.vec(ts.F32, 4), Offset: 32})
		in := x.buf("items", 0, 0, el, 48)
		out := x.buf("out", 0, 1, ts.F32, 4)
		f := x.fn("main", ts.Void)
		b := x.b
		s := b.Load(b.Chain(in, x.i(0), x.i(0)))
		b.Store(b.Chain(out, x.i(0), x.i(0)), b.Extract(b.Extract(s, 0), 0))
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}},
	{"dot4_packed", func(x *tb) *ir.Module {
		ts := x.ts
		out := x.buf("out", 0, 0, ts.I32, 4)
		f := x.fn("main", ts.Void)
		b := x.b
		si := b.Intrinsic(ir.IntrDot4AddI8Packed, x.u(0x80ff0102), x.u(0x01020304), x.i(-3))
		su := b.Intrinsic(ir.IntrDot4AddU8Packed, x.u(0x80ff0102), x.u(0x01020304), x.u(7))
		b.Store(b.Chain(out, x.i(0), x.i(0)), si)
		b.Store(b.Chain(out, x.i(0), x.i(1)), b.Bitcast(ts.I32, su))
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}},
	{"intrinsics", func(x *tb) *ir.Module {
		ts := x.ts
		out := x.buf("out", 0, 0, ts.F32, 4)
		v3 := x.vec(ts.F32, 3)
		iout := x.buf("iout", 0, 1, ts.I32, 4)
		f := x.fn("main", ts.Void)
		b := x.b
		v := b.Construct(v3, x.f(0.5), x.f(0.25), x.f(0.125))
		w := b.Construct(v3, x.f(1), x.f(2), x.f(3))
		one := func(k ir.Intrinsic) ir.Value { return b.Intrinsic(k, v) }
		acc := ir.Value(x.f(0))
		add := func(s ir.Value) { acc = b.Bin(ir.OpAdd, acc, b.Extract(s, 0)) }
		for _, k := range []ir.Intrinsic{ir.IntrAbs, ir.IntrSign, ir.IntrFloor, ir.IntrCeil, ir.IntrRound, ir.IntrTrunc, ir.IntrFract, ir.IntrSqrt,
			ir.IntrRsqrt, ir.IntrExp, ir.IntrExp2, ir.IntrLog, ir.IntrLog2, ir.IntrSin, ir.IntrCos, ir.IntrTan, ir.IntrAsin, ir.IntrAcos, ir.IntrAtan,
			ir.IntrSinh, ir.IntrCosh, ir.IntrTanh, ir.IntrNormalize, ir.IntrRadians, ir.IntrDegrees} {
			add(one(k))
		}
		for _, k := range []ir.Intrinsic{ir.IntrPow, ir.IntrAtan2, ir.IntrMin, ir.IntrMax, ir.IntrStep, ir.IntrCross, ir.IntrReflect} {
			add(b.Intrinsic(k, v, w))
		}
		for _, k := range []ir.Intrinsic{ir.IntrClamp, ir.IntrLerp, ir.IntrSmoothstep, ir.IntrFma, ir.IntrFaceForward} {
			add(b.Intrinsic(k, v, w, v))
		}
		add(b.Intrinsic(ir.IntrRefract, v, w, x.f(0.5)))
		sc := b.Bin(ir.OpAdd, b.Intrinsic(ir.IntrLength, v), b.Intrinsic(ir.IntrDistance, v, w))
		sc = b.Bin(ir.OpAdd, sc, b.Bin(ir.OpDot, v, w))
		nan := b.Select(b.Extract(b.Intrinsic(ir.IntrIsNan, v), 0), x.f(1), x.f(0))
		inf := b.Select(b.Extract(b.Intrinsic(ir.IntrIsInf, v), 1), x.f(1), x.f(0))
		anyb := b.Un(ir.OpAny, b.Bin(ir.OpLt, v, w))
		allb := b.Un(ir.OpAll, b.Bin(ir.OpNe, v, w))
		fl := b.Select(b.Bin(ir.OpAnd, anyb, allb), x.f(1), x.f(2))
		pk := b.Intrinsic(ir.IntrPackHalf2x16, b.Construct(x.vec(ts.F32, 2), x.f(1), x.f(2)))
		up := b.Intrinsic(ir.IntrUnpackHalf2x16, pk)
		tot := b.Bin(ir.OpAdd, acc, b.Bin(ir.OpAdd, sc, b.Bin(ir.OpAdd, nan, b.Bin(ir.OpAdd, inf, b.Bin(ir.OpAdd, fl, b.Extract(up, 1))))))
		b.Store(b.Chain(out, x.i(0), x.i(0)), tot)
		// integers
		iv := b.Construct(x.vec(ts.I32, 2), x.i(-7), x.i(9))
		uv := b.Bitcast(x.vec(ts.U32, 2), iv)
		ia := b.Intrinsic(ir.IntrAbs, iv)
		im := b.Intrinsic(ir.IntrMin, iv, ia)
		ic := b.Intrinsic(ir.IntrClamp, iv, ia, ia)
		um := b.Intrinsic(ir.IntrMax, uv, uv)
		cb := b.Intrinsic(ir.IntrCountBits, uv)
		rb := b.Intrinsic(ir.IntrReverseBits, uv)
		fb := b.Intrinsic(ir.IntrFirstBitHigh, iv)
		fu := b.Intrinsic(ir.IntrFirstBitHigh, uv)
		fo := b.Intrinsic(ir.IntrFirstBitLow, iv)
		sg := b.Intrinsic(ir.IntrSign, iv)
		sh := b.Bin(ir.OpShr, iv, b.Construct(x.vec(ts.I32, 2), x.i(1), x.i(1)))
		shu := b.Bin(ir.OpShr, uv, b.Construct(x.vec(ts.U32, 2), x.u(1), x.u(1)))
		mix := b.Bin(ir.OpXor, b.Bin(ir.OpOr, b.Un(ir.OpNot, iv), im), b.Bitcast(x.vec(ts.I32, 2), b.Bin(ir.OpAdd, shu, b.Bin(ir.OpAdd, um, b.Bin(ir.OpAdd, cb, b.Bin(ir.OpAdd, rb, fu))))))
		r := b.Bin(ir.OpAdd, b.Extract(mix, 0), b.Bin(ir.OpAdd, b.Extract(ic, 1), b.Bin(ir.OpAdd, b.Extract(fb, 0), b.Bin(ir.OpAdd, b.Extract(fo, 1), b.Bin(ir.OpAdd, b.Extract(sg, 0), b.Extract(sh, 1))))))
		b.Store(b.Chain(iout, x.i(0), x.i(0)), b.Bin(ir.OpDiv, r, b.Bin(ir.OpAdd, x.i(2), b.Convert(ts.I32, b.Un(ir.OpNeg, b.Convert(ts.F32, x.i(1)))))))
		// bool conversion and bitcast of floats
		bt := b.Convert(ts.Bool, b.Extract(w, 0))
		bf := b.Convert(ts.F32, bt)
		bw := b.Bitcast(ts.U32, bf)
		b.Store(b.Chain(iout, x.i(0), x.i(1)), b.Convert(ts.I32, bw))
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}},
	{"calls_and_depth", func(x *tb) *ir.Module {
		ts := x.ts
		pf := ts.Pointer(ir.SpaceFunction, ts.F32)
		inc := x.m.AddFunc("inc", ts.F32, &ir.Param{Name: "p", Ty: pf}, &ir.Param{Name: "d", Ty: ts.F32})
		x.b.SetFunc(inc)
		x.b.SetBlock(inc.NewBlock("entry"))
		cur := x.b.Load(inc.Params[0])
		nv := x.b.Bin(ir.OpAdd, cur, inc.Params[1])
		x.b.Store(inc.Params[0], nv)
		x.b.Ret(nv)
		twice := x.m.AddFunc("twice", ts.F32, &ir.Param{Name: "x", Ty: ts.F32})
		x.b.SetFunc(twice)
		x.b.SetBlock(twice.NewBlock("entry"))
		loc := x.b.Alloca(ts.F32, "v")
		x.b.Store(loc, twice.Params[0])
		x.b.Call(inc, loc, twice.Params[0])
		r := x.b.Call(inc, loc, twice.Params[0])
		x.b.Ret(r)
		in := x.in("z", ts.F32, 0)
		depth := x.builtin("depth", ir.SpaceOutput, ts.F32, ir.BuiltInFragDepth)
		col := x.out("color", x.vec(ts.F32, 4), 0)
		coord := x.builtin("coord", ir.SpaceInput, x.vec(ts.F32, 4), ir.BuiltInFragCoord)
		f := x.fn("ps", ts.Void)
		b := x.b
		z := b.Load(in)
		t := b.Call(twice, z)
		b.Store(depth, b.Intrinsic(ir.IntrClamp, t, x.f(0), x.f(1)))
		b.Store(col, b.Load(coord))
		b.Ret(nil)
		e := x.m.AddEntry("ps", ir.StageFragment, f)
		e.Depth = ir.DepthGreater
		return x.done()
	}},
}
