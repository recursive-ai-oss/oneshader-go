package lower

import (
	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

var waveKinds = map[string]ir.WaveKind{
	"WaveIsFirstLane": ir.WaveIsFirstLane, "WaveActiveAnyTrue": ir.WaveAnyTrue, "WaveActiveAllTrue": ir.WaveAllTrue,
	"WaveActiveAllEqual": ir.WaveAllEqual, "WaveActiveBallot": ir.WaveBallot, "WaveReadLaneAt": ir.WaveReadLaneAt,
	"WaveReadLaneFirst": ir.WaveReadFirst, "WaveActiveSum": ir.WaveSum, "WaveActiveProduct": ir.WaveProduct,
	"WaveActiveMin": ir.WaveMin, "WaveActiveMax": ir.WaveMax, "WaveActiveBitAnd": ir.WaveBitAnd, "WaveActiveBitOr": ir.WaveBitOr,
	"WaveActiveBitXor": ir.WaveBitXor, "WavePrefixSum": ir.WavePrefixSum, "WavePrefixProduct": ir.WavePrefixProduct,
	"WaveActiveCountBits": ir.WaveCountBits, "WavePrefixCountBits": ir.WavePrefixCountBits,
	"WaveMatch": ir.WaveMatch, "WaveMultiPrefixSum": ir.WaveMultiPrefixSum, "WaveMultiPrefixProduct": ir.WaveMultiPrefixProduct,
	"WaveMultiPrefixBitAnd": ir.WaveMultiPrefixBitAnd, "WaveMultiPrefixBitOr": ir.WaveMultiPrefixBitOr, "WaveMultiPrefixBitXor": ir.WaveMultiPrefixBitXor,
	"WaveMultiPrefixCountBits": ir.WaveMultiPrefixCountBits,
}

// builtinGlobal returns the module's input global for a built-in, creating it on first use.
func (l *lowerer) builtinGlobal(bi ir.BuiltIn, t *ir.Type, name string) *ir.Global {
	for _, g := range l.m.Globals {
		if g.Space == ir.SpaceInput && g.BuiltIn == bi {
			return g
		}
	}
	g := l.m.AddGlobal(name, ir.SpaceInput, t)
	g.BuiltIn = bi
	g.Flat = t.ScalarOf() != nil && t.ScalarOf().Kind == ir.KInt // Vulkan 15.1.1: integer fragment inputs are flat
	return g
}

// extraIntrinsic lowers the intrinsics the main switch does not cover; ok is false when it knows none by that name.
func (fc *fn) extraIntrinsic(x *syntax.CallExpr, name string, ret layout.Type) (ir.Value, bool) {
	u32 := fc.m().Types.U32
	if k, ok := waveKinds[name]; ok {
		args := make([]ir.Value, len(x.Args))
		for i, a := range x.Args {
			args[i] = fc.rv(a)
			if k == ir.WaveReadLaneAt && i == 1 {
				args[i] = fc.convScalar(args[i], u32)
			}
		}
		if k == ir.WaveAllEqual && args[0].Type().Kind == ir.KVector {
			// SPIR-V compares a whole vector; HLSL answers per component.
			parts := fc.scalars(args[0])
			for i, p := range parts {
				parts[i] = fc.b.Wave(k, p)
			}
			return fc.b.Construct(fc.m().Types.Vector(fc.m().Types.Bool, len(parts)), parts...), true
		}
		return fc.b.Wave(k, args...), true
	}
	if v, ok := fc.moreIntrinsics(x, name, ret); ok {
		return v, true
	}
	switch name {
	case "WaveGetLaneIndex":
		return fc.b.Load(fc.l.builtinGlobal(ir.BuiltInSubgroupLocalInvocationID, u32, "gl_SubgroupInvocationID")), true
	case "WaveGetLaneCount":
		return fc.b.Load(fc.l.builtinGlobal(ir.BuiltInSubgroupSize, u32, "gl_SubgroupSize")), true
	case "NonUniformResourceIndex":
		v := fc.rv(x.Args[0])
		if in, ok := v.(*ir.Inst); ok {
			in.NonUniform = true
		}
		return v, true
	case "fma":
		return fc.convResult(fc.b.Intrinsic(ir.IntrFma, fc.rvAs(x.Args[0], ret), fc.rvAs(x.Args[1], ret), fc.rvAs(x.Args[2], ret)), ret), true
	case "log10":
		v := fc.rvAs(x.Args[0], ret)
		l2 := fc.b.Intrinsic(ir.IntrLog2, v)
		return fc.b.Bin(ir.OpMul, l2, fc.splat(l2.Type(), 0.30102999566398120)), true
	case "isfinite":
		v := fc.rv(x.Args[0])
		bad := fc.b.Bin(ir.OpOr, fc.b.Intrinsic(ir.IntrIsNan, v), fc.b.Intrinsic(ir.IntrIsInf, v))
		return fc.b.Un(ir.OpNot, bad), true
	}
	return nil, false
}

// methodOf finds the overload of a struct's operator method that takes the given argument types.
func (fc *fn) methodOf(st *layout.Struct, name string, argTypes []layout.Type) *sema.Func {
	si, _ := st.Info.(*sema.Struct)
	for s, n := si, 0; s != nil && n < 64; s, n = s.Base, n+1 {
		fs := s.Methods[name]
		if fs == nil {
			continue
		}
		var first *sema.Func
		for _, f := range fs.Funcs {
			if len(f.Params) != len(argTypes) {
				continue
			}
			if first == nil {
				first = f
			}
			match := true
			for i, p := range f.Params {
				if !layout.Equal(p.Type, argTypes[i]) {
					match = false
				}
			}
			if match {
				return f
			}
		}
		if first != nil && len(fs.Funcs) == 1 {
			return first
		}
	}
	return nil
}

// operatorCall calls a struct's operator method on the receiver expression.
func (fc *fn) operatorCall(at syntax.Node, recv syntax.Expr, name string, args []syntax.Expr) ir.Value {
	st, _ := fc.tt(recv).(*layout.Struct)
	if st == nil {
		fc.fail(at, "operator on a non-struct")
		return nil
	}
	types := make([]layout.Type, len(args))
	for i, a := range args {
		types[i] = fc.tt(a)
	}
	var f *sema.Func
	if e, ok := at.(syntax.Expr); ok {
		f = fc.body.Operators[e]
	}
	if f == nil {
		f = fc.methodOf(st, name, types)
	}
	if f == nil {
		fc.fail(at, "no operator method '%s'", name)
		return nil
	}
	fn := fc.l.funcFor(f)
	var cargs []ir.Value
	if p, ok := fc.place(recv); ok {
		cargs = append(cargs, p.ptr)
	} else {
		v := fc.expr(recv)
		tmp := fc.alloca(v.Type(), "recv")
		fc.b.Store(tmp, v)
		cargs = append(cargs, tmp)
	}
	for i, a := range args {
		cargs = append(cargs, fc.rvAs(a, f.Params[i].Type))
	}
	r := fc.b.Call(fn, cargs...)
	if fn.Ret.Kind == ir.KVoid {
		return nil
	}
	return r
}
