package lower

import (
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

// perComp applies f to each scalar component of v and builds a value of HLSL type ret from the results.
func (fc *fn) perComp(v ir.Value, ret layout.Type, f func(ir.Value) ir.Value) ir.Value {
	comps := fc.scalars(v)
	out := make([]ir.Value, len(comps))
	for i, c := range comps {
		out[i] = f(c)
	}
	_, et, _, _ := scalarShape(ret)
	return fc.build(ret, out, fc.it(et))
}

// storeOut stores v, converted from HLSL type from, into the out argument arg.
func (fc *fn) storeOut(arg syntax.Expr, v ir.Value, from layout.Type) {
	if p, ok := fc.place(arg); ok {
		fc.storePlace(p, fc.conv(v, from, fc.tt(arg)))
	}
}

// moreIntrinsics lowers packed dot products, quad operations, half conversions, double assembly and the
// float decomposition functions.
func (fc *fn) moreIntrinsics(x *syntax.CallExpr, name string, ret layout.Type) (ir.Value, bool) {
	ts := fc.m().Types
	u32 := ts.U32
	switch name {
	case "dot4add_i8packed", "dot4add_u8packed":
		k := ir.IntrDot4AddI8Packed
		if name == "dot4add_u8packed" {
			k = ir.IntrDot4AddU8Packed
		}
		uint := layout.Scalar(layout.UInt)
		return fc.b.Intrinsic(k, fc.rvAs(x.Args[0], uint), fc.rvAs(x.Args[1], uint), fc.rvAs(x.Args[2], ret)), true
	case "QuadReadAcrossX", "QuadReadAcrossY", "QuadReadAcrossDiagonal":
		k := map[string]ir.WaveKind{"QuadReadAcrossX": ir.QuadSwapX, "QuadReadAcrossY": ir.QuadSwapY, "QuadReadAcrossDiagonal": ir.QuadSwapDiagonal}[name]
		return fc.b.Wave(k, fc.rv(x.Args[0])), true
	case "QuadReadLaneAt":
		return fc.b.Wave(ir.QuadReadLaneAt, fc.rv(x.Args[0]), fc.convScalar(fc.rv(x.Args[1]), u32)), true
	case "f32tof16":
		v := fc.rvAs(x.Args[0], fc.shapeOf(fc.tt(x.Args[0]), layout.Float))
		zero := fc.splat(ts.F32, 0)
		return fc.perComp(v, ret, func(c ir.Value) ir.Value {
			packed := fc.b.Intrinsic(ir.IntrPackHalf2x16, fc.b.Construct(ts.Vector(ts.F32, 2), fc.convScalar(c, ts.F32), zero))
			return fc.b.Bin(ir.OpAnd, packed, fc.m().Uint(0xffff))
		}), true
	case "f16tof32":
		v := fc.rvAs(x.Args[0], fc.uintShape(fc.tt(x.Args[0])))
		return fc.perComp(v, ret, func(c ir.Value) ir.Value {
			return fc.b.Extract(fc.b.Intrinsic(ir.IntrUnpackHalf2x16, c), 0)
		}), true
	case "asdouble":
		uintT := fc.uintShape(fc.tt(x.Args[0]))
		lo, hi := fc.scalars(fc.rvAs(x.Args[0], uintT)), fc.scalars(fc.rvAs(x.Args[1], uintT))
		out := make([]ir.Value, len(lo))
		for i := range lo {
			out[i] = fc.b.Bitcast(ts.F64, fc.b.Construct(ts.Vector(u32, 2), lo[i], hi[i]))
		}
		_, et, _, _ := scalarShape(ret)
		return fc.build(ret, out, fc.it(et)), true
	case "sincos":
		t := fc.tt(x.Args[0])
		v := fc.rvAs(x.Args[0], t)
		fc.storeOut(x.Args[1], fc.b.Intrinsic(ir.IntrSin, v), t)
		fc.storeOut(x.Args[2], fc.b.Intrinsic(ir.IntrCos, v), t)
		return nil, true
	case "modf":
		t := ret
		v := fc.rvAs(x.Args[0], t)
		ip := fc.b.Intrinsic(ir.IntrTrunc, v)
		fc.storeOut(x.Args[1], ip, t)
		return fc.b.Bin(ir.OpSub, v, ip), true
	case "ldexp":
		a, b := fc.rvAs(x.Args[0], ret), fc.rvAs(x.Args[1], ret)
		return fc.b.Bin(ir.OpMul, a, fc.b.Intrinsic(ir.IntrExp2, b)), true
	case "frexp":
		t := ret
		v := fc.rvAs(x.Args[0], t)
		comps := fc.scalars(v)
		mant := make([]ir.Value, len(comps))
		exps := make([]ir.Value, len(comps))
		_, et, _, _ := scalarShape(t)
		ft := fc.it(et)
		for i, c := range comps {
			bits := fc.b.Bitcast(u32, fc.convScalar(c, ts.F32))
			e := fc.b.Bin(ir.OpAnd, fc.b.Bin(ir.OpShr, bits, fc.m().Uint(23)), fc.m().Uint(0xff))
			m := fc.b.Bin(ir.OpOr, fc.b.Bin(ir.OpAnd, bits, fc.m().Uint(0x807fffff)), fc.m().Uint(0x3f000000))
			zero := fc.b.Bin(ir.OpEq, c, fc.splat(c.Type(), 0))
			mv := fc.b.Select(zero, c, fc.convScalar(fc.b.Bitcast(ts.F32, m), ft))
			ev := fc.b.Convert(ts.F32, fc.b.Bin(ir.OpSub, fc.b.Convert(ts.I32, e), fc.m().Int(126)))
			ev = fc.b.Select(zero, fc.splat(ts.F32, 0), ev)
			mant[i], exps[i] = mv, fc.convScalar(ev, ft)
		}
		fc.storeOut(x.Args[1], fc.build(t, exps, ft), t)
		return fc.build(t, mant, ft), true
	}
	return nil, false
}

// uintShape is the unsigned integer type with the shape of t.
func (fc *fn) uintShape(t layout.Type) layout.Type { return fc.shapeOf(t, layout.UInt) }

// shapeOf is the type with the shape of t and scalar kind k.
func (fc *fn) shapeOf(t layout.Type, k layout.ScalarKind) layout.Type {
	u := layout.Scalar(k)
	switch x := degenerate(t).(type) {
	case *layout.VectorType:
		return layout.Vector(u, x.Count)
	case *layout.MatrixType:
		return layout.Matrix(u, x.Rows, x.Cols)
	}
	return u
}
