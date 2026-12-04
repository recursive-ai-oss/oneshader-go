package wgsl_test

import "recursiveai.org/go/oneshader/ir"

func init() {
	modCases = append(modCases, modCase{"dot4_packed", func(x *tb) *ir.Module {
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
	}})
}
