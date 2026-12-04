package sema

import (
	"sort"

	"recursiveai.org/go/oneshader/internal/core"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

// intrinsicFn computes the result type of an intrinsic call from its argument types. argT, when not nil,
// is the type every numeric argument is converted to. ok is false when no overload fits.
type intrinsicFn func(fc *fnCtx, x *syntax.CallExpr, args []operand) (ret, argT layout.Type, ok bool)

type intrinsic struct {
	min, max int
	fn       intrinsicFn
}

var intrinsicTable = map[string]*intrinsic{}
var intrinsicNameList []string

func intrinsicNames() []string { return intrinsicNameList }

func defI(names string, min, max int, fn intrinsicFn) {
	start := 0
	for i := 0; i <= len(names); i++ {
		if i == len(names) || names[i] == ' ' {
			if i > start {
				intrinsicTable[names[start:i]] = &intrinsic{min, max, fn}
			}
			start = i + 1
		}
	}
}

func init() {
	defI("acos asin atan cos cosh sin sinh tan tanh exp exp2 log log2 log10 sqrt rsqrt frac degrees radians ceil floor round trunc fwidth ddx ddy ddx_fine ddx_coarse ddy_fine ddy_coarse", 1, 1, floatN)
	defI("rcp", 1, 1, floatKeepDouble)
	defI("saturate", 1, 1, floatKeepDouble)
	defI("atan2 pow fmod step ldexp", 2, 2, floatN)
	defI("lerp smoothstep", 3, 3, floatN)
	defI("abs", 1, 1, sameNumeric)
	defI("min max", 2, 2, sameNumeric)
	defI("clamp mad fma", 3, 3, sameNumeric)
	defI("sign", 1, 1, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		k, _, r, c := shapeOf(a[0].t)
		if k == shNone {
			return nil, nil, false
		}
		return makeShape(k, tInt, r, c), nil, true
	})
	defI("dot", 2, 2, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		k1, e1, _, _ := shapeOf(a[0].t)
		k2, e2, _, _ := shapeOf(a[1].t)
		if k1 == shNone || k2 == shNone || k1 == shMatrix || k2 == shMatrix {
			return nil, nil, false
		}
		e := commonScalar(e1, e2)
		if e.ScalarKind() == layout.Bool {
			e = tInt
		}
		return e, nil, true
	})
	defI("length", 1, 1, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		t, narrowed, ok := floatArg(a[0].t)
		if !ok {
			return nil, nil, false
		}
		fc.noteNarrow(x, narrowed)
		_, e, _, _ := shapeOf(t)
		return e, nil, true
	})
	defI("distance", 2, 2, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		t, ok := fc.floatCommon(x, a)
		if !ok {
			return nil, nil, false
		}
		_, e, _, _ := shapeOf(t)
		return e, nil, true
	})
	defI("normalize", 1, 1, floatN)
	defI("reflect refract faceforward", 2, 3, floatN)
	defI("cross", 2, 2, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		t, ok := fc.floatCommon(x, a)
		if !ok {
			return nil, nil, false
		}
		if v, isV := t.(*layout.VectorType); !isV || v.Count != 3 {
			return nil, nil, false
		}
		return t, t, true
	})
	defI("mul", 2, 2, mulIntrinsic)
	defI("transpose", 1, 1, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		if m, ok := a[0].t.(*layout.MatrixType); ok {
			return layout.Matrix(m.Elem, m.Cols, m.Rows), nil, true
		}
		return nil, nil, false
	})
	defI("determinant", 1, 1, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		if m, ok := a[0].t.(*layout.MatrixType); ok && m.Rows == m.Cols {
			return m.Elem, nil, true
		}
		return nil, nil, false
	})
	defI("all any", 1, 1, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		if !isNumericShape(a[0].t) {
			return nil, nil, false
		}
		return tBool, nil, true
	})
	defI("and or", 2, 2, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		res, _, ok, _ := binaryResult("+", a[0].t, a[1].t)
		if !ok {
			return nil, nil, false
		}
		k, _, r, c := shapeOf(res)
		return makeShape(k, tBool, r, c), nil, true
	})
	defI("isnan isinf isfinite", 1, 1, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		k, _, r, c := shapeOf(a[0].t)
		if k == shNone {
			return nil, nil, false
		}
		return makeShape(k, tBool, r, c), nil, true
	})
	defI("asfloat asint asuint", 1, 3, asBits)
	defI("asdouble", 2, 2, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		k, _, r, c := shapeOf(a[0].t)
		if k == shNone || k == shMatrix {
			return nil, nil, false
		}
		return makeShape(k, tDouble, r, c), nil, true
	})
	defI("f32tof16", 1, 1, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		k, _, r, c := shapeOf(a[0].t)
		if k == shNone {
			return nil, nil, false
		}
		return makeShape(k, tUInt, r, c), nil, true
	})
	defI("f16tof32", 1, 1, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		k, _, r, c := shapeOf(a[0].t)
		if k == shNone {
			return nil, nil, false
		}
		return makeShape(k, tFloat, r, c), nil, true
	})
	defI("countbits firstbithigh firstbitlow", 1, 1, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		k, e, r, c := shapeOf(a[0].t)
		if k == shNone || !(e.IsInteger() || e.ScalarKind() == layout.Bool) {
			return nil, nil, false
		}
		return makeShape(k, tUInt, r, c), nil, true
	})
	defI("reversebits", 1, 1, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		if !isIntegerLike(a[0].t, false) {
			return nil, nil, false
		}
		return decayLiteral(a[0].t), nil, true
	})
	defI("modf frexp", 2, 2, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		t, narrowed, ok := floatArg(a[0].t)
		if !ok {
			return nil, nil, false
		}
		fc.noteNarrow(x, narrowed)
		return t, nil, true
	})
	defI("sincos", 3, 3, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		_, narrowed, ok := floatArg(a[0].t)
		if !ok {
			return nil, nil, false
		}
		fc.noteNarrow(x, narrowed)
		return tVoid, nil, true
	})
	defI("clip", 1, 1, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		return tVoid, nil, isNumericShape(a[0].t)
	})
	defI("select", 3, 3, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		if !isNumericShape(a[0].t) {
			return nil, nil, false
		}
		res, _, ok, _ := binaryResult("+", a[1].t, a[2].t)
		if !ok {
			if layout.Equal(a[1].t, a[2].t) {
				return a[1].t, nil, true
			}
			return nil, nil, false
		}
		if k, _, r, c := shapeOf(a[0].t); k == shVector || k == shMatrix {
			_, e, _, _ := shapeOf(res)
			return makeShape(k, e, r, c), nil, true
		}
		return res, res, true
	})
	defI("NonUniformResourceIndex", 1, 1, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		if !isIntegerLike(a[0].t, false) {
			return nil, nil, false
		}
		return tUInt, tUInt, true
	})
	defI("dot4add_u8packed", 3, 3, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		return tUInt, nil, intArgs(a)
	})
	defI("dot4add_i8packed", 3, 3, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		return tInt, nil, intArgs(a)
	})
	defI("lit", 3, 3, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		return layout.Vector(tFloat, 4), nil, true
	})
	defI("D3DCOLORtoUBYTE4", 1, 1, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		return layout.Vector(tInt, 4), nil, true
	})
	defI("printf errorf abort", 0, 64, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		return tVoid, nil, true
	})
	defI("GroupMemoryBarrier GroupMemoryBarrierWithGroupSync DeviceMemoryBarrier DeviceMemoryBarrierWithGroupSync AllMemoryBarrier AllMemoryBarrierWithGroupSync", 0, 0,
		func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
			if fc.fn != nil {
				fc.fn.barriers = append(fc.fn.barriers, x.Span())
			}
			return tVoid, nil, true
		})
	defI("InterlockedAdd InterlockedAnd InterlockedOr InterlockedXor InterlockedMin InterlockedMax InterlockedExchange", 2, 3, atomicOp)
	defI("InterlockedCompareStore", 3, 3, atomicOp)
	defI("InterlockedCompareExchange", 4, 4, atomicOp)
	// Wave and quad intrinsics.
	defI("WaveGetLaneCount WaveGetLaneIndex", 0, 0, fixedRet(tUInt))
	defI("WaveIsFirstLane", 0, 0, fixedRet(tBool))
	defI("WaveActiveAnyTrue WaveActiveAllTrue", 1, 1, fixedRet(tBool))
	defI("WaveActiveBallot", 1, 1, fixedRet(layout.Vector(tUInt, 4)))
	defI("WaveActiveCountBits WavePrefixCountBits", 1, 1, fixedRet(tUInt))
	defI("WaveActiveAllEqual", 1, 1, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		k, _, r, c := shapeOf(a[0].t)
		if k == shNone {
			return nil, nil, false
		}
		return makeShape(k, tBool, r, c), decayLiteral(a[0].t), true
	})
	defI("WaveActiveSum WaveActiveProduct WaveActiveMin WaveActiveMax WavePrefixSum WavePrefixProduct WaveReadLaneFirst QuadReadAcrossX QuadReadAcrossY QuadReadAcrossDiagonal", 1, 1, waveSame)
	defI("WaveActiveBitAnd WaveActiveBitOr WaveActiveBitXor", 1, 1, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		if !isIntegerLike(a[0].t, false) {
			return nil, nil, false
		}
		t := decayLiteral(a[0].t)
		return t, t, true
	})
	defI("WaveReadLaneAt QuadReadLaneAt", 2, 2, func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		if !isNumericShape(a[0].t) || !isIntegerLike(a[1].t, false) {
			return nil, nil, false
		}
		return decayLiteral(a[0].t), nil, true
	})
	// Partitioned subgroup operations: Direct3D 12 only (SM 6.5), so they compile when DXIL is the only target.
	defI("WaveMatch", 1, 1, partitioned(func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		if k, _, _, _ := shapeOf(a[0].t); k == shNone || k == shMatrix {
			return nil, nil, false
		}
		return layout.Vector(tUInt, 4), decayLiteral(a[0].t), true
	}))
	defI("WaveMultiPrefixSum WaveMultiPrefixProduct", 2, 2, partitionedMask(waveSame))
	defI("WaveMultiPrefixBitAnd WaveMultiPrefixBitOr WaveMultiPrefixBitXor", 2, 2, partitionedMask(func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		if !isIntegerLike(a[0].t, false) {
			return nil, nil, false
		}
		t := decayLiteral(a[0].t)
		return t, t, true
	}))
	defI("WaveMultiPrefixCountBits", 2, 2, partitionedMask(func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		return tUInt, tBool, true
	}))
	for n := range intrinsicTable {
		intrinsicNameList = append(intrinsicNameList, n)
	}
	sort.Strings(intrinsicNameList)
}

func fixedRet(t layout.Type) intrinsicFn {
	return func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		return t, nil, true
	}
}

func waveSame(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
	k, _, _, _ := shapeOf(a[0].t)
	if k == shNone || k == shMatrix {
		return nil, nil, false
	}
	t := decayLiteral(a[0].t)
	return t, t, true
}

// partitioned runs fn when the compile allows partitioned subgroup operations, and refuses the call otherwise.
func partitioned(fn intrinsicFn) intrinsicFn {
	return func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		if !fc.c.opts.PartitionedWaves {
			return unsupportedWave(fc, x, a)
		}
		return fn(fc, x, a)
	}
}

// partitionedMask is partitioned for the multi-prefix forms, whose second operand is a uint4 partition mask.
func partitionedMask(fn intrinsicFn) intrinsicFn {
	return partitioned(func(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
		if k, _, r, _ := shapeOf(a[1].t); k != shVector || r != 4 || !isIntegerLike(a[1].t, false) {
			return nil, nil, false
		}
		t, _, ok := fn(fc, x, a)
		return t, nil, ok // the mask is not converted to the value's type
	})
}

func unsupportedWave(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
	fc.c.errorf(core.SemUnsupported, x.Span(), "'%s' is not supported: partitioned subgroup operations exist in Vulkan only as a vendor extension and Metal has none; use the WaveActive* and WavePrefix* operations instead, or compile for the DXIL target alone, which has them", calleeName(x))
	return tErr, nil, true
}

func calleeName(x *syntax.CallExpr) string {
	if ne, ok := x.Callee.(*syntax.NameExpr); ok {
		return ne.Name.Last()
	}
	return "?"
}

func intArgs(a []operand) bool {
	for _, o := range a {
		if !isIntegerLike(o.t, false) {
			return false
		}
	}
	return true
}

func (fc *fnCtx) noteNarrow(x *syntax.CallExpr, narrowed bool) {
	if narrowed {
		fc.c.warnf(core.SemDoubleNarrowed, x.Span(), "'%s' computes in 32-bit float, so the double argument is narrowed to float; use a float argument to silence this", calleeName(x))
	}
}

// floatArg converts a type to the floating-point type an intrinsic computes in: integers and literals
// become float, double narrows to float (narrowed is set).
func floatArg(t layout.Type) (res layout.Type, narrowed, ok bool) {
	k, e, r, c := shapeOf(t)
	if k == shNone {
		return nil, false, false
	}
	switch {
	case e.ScalarKind() == layout.Double:
		return makeShape(k, tFloat, r, c), true, true
	case e.IsFloat() && !e.IsLiteral():
		return makeShape(k, e, r, c), false, true
	}
	return makeShape(k, tFloat, r, c), false, true
}

// floatCommon is the common float-promoted type of all arguments.
func (fc *fnCtx) floatCommon(x *syntax.CallExpr, args []operand) (layout.Type, bool) {
	var res layout.Type
	narrowed := false
	for _, a := range args {
		t, n, ok := floatArg(a.t)
		if !ok {
			return nil, false
		}
		narrowed = narrowed || n
		if res == nil {
			res = t
			continue
		}
		r, _, ok2, _ := binaryResult("+", res, t)
		if !ok2 {
			return nil, false
		}
		res = r
	}
	fc.noteNarrow(x, narrowed)
	return res, res != nil
}

func floatN(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
	t, ok := fc.floatCommon(x, a)
	if !ok {
		return nil, nil, false
	}
	return t, t, true
}

// floatKeepDouble is floatN for intrinsics that also work on doubles.
func floatKeepDouble(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
	k, e, r, c := shapeOf(a[0].t)
	if k == shNone {
		return nil, nil, false
	}
	if e.ScalarKind() == layout.Double {
		return a[0].t, a[0].t, true
	}
	t := makeShape(k, floatPromote(e), r, c)
	return t, t, true
}

func floatPromote(e *layout.ScalarType) *layout.ScalarType {
	if e.IsFloat() && !e.IsLiteral() {
		return e
	}
	return tFloat
}

// sameNumeric is the type rule of abs, min, max, clamp, mad: all arguments convert to one common
// numeric type and the result has it.
func sameNumeric(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
	var res layout.Type
	for _, o := range a {
		if !isNumericShape(o.t) {
			return nil, nil, false
		}
		t := o.t
		if en, ok := t.(*layout.EnumType); ok {
			t = en.Underlying
		}
		if res == nil {
			res = t
			continue
		}
		r, _, ok, _ := binaryResult("+", res, t)
		if !ok {
			return nil, nil, false
		}
		res = r
	}
	if k, e, r, c := shapeOf(res); e.ScalarKind() == layout.Bool {
		res = makeShape(k, tInt, r, c)
	}
	return res, res, res != nil
}

func asBits(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
	name := calleeName(x)
	k, e, r, c := shapeOf(a[0].t)
	if k == shNone {
		return nil, nil, false
	}
	if len(a) == 3 {
		if name == "asuint" && e.ScalarKind() == layout.Double && k == shScalar {
			return tVoid, nil, true
		}
		return nil, nil, false
	}
	if len(a) != 1 {
		return nil, nil, false
	}
	var out *layout.ScalarType
	switch name {
	case "asfloat":
		out = tFloat
	case "asint":
		out = tInt
	default:
		out = tUInt
	}
	if e.ScalarKind() == layout.Double && name != "asfloat" {
		if k == shScalar {
			return layout.Vector(out, 2), nil, true
		}
		if k == shVector && r <= 2 {
			return layout.Vector(out, 2*r), nil, true
		}
	}
	return makeShape(k, out, r, c), nil, true
}

func mulIntrinsic(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
	ka, ea, ra, ca := shapeOf(a[0].t)
	kb, eb, rb, cb := shapeOf(a[1].t)
	if ka == shNone || kb == shNone {
		return nil, nil, false
	}
	e := commonScalar(ea, eb)
	if e.ScalarKind() == layout.Bool {
		e = tInt
	}
	if e.IsLiteral() {
		e = tInt
		if ea.IsFloat() || eb.IsFloat() {
			e = tFloat
		}
	}
	switch {
	case ka == shScalar:
		return makeShape(kb, e, rb, cb), nil, true
	case kb == shScalar:
		return makeShape(ka, e, ra, ca), nil, true
	case ka == shVector && kb == shVector:
		if ra != rb {
			return nil, nil, false
		}
		return e, nil, true
	case ka == shVector && kb == shMatrix:
		if ra != rb {
			return nil, nil, false
		}
		return layout.Vector(e, cb), nil, true
	case ka == shMatrix && kb == shVector:
		if ca != rb {
			return nil, nil, false
		}
		return layout.Vector(e, ra), nil, true
	case ka == shMatrix && kb == shMatrix:
		if ca != rb {
			return nil, nil, false
		}
		return layout.Matrix(e, ra, cb), nil, true
	}
	return nil, nil, false
}

// atomicOp checks the Interlocked* family: the destination must be an assignable integer variable.
func atomicOp(fc *fnCtx, x *syntax.CallExpr, a []operand) (layout.Type, layout.Type, bool) {
	c := fc.c
	name := calleeName(x)
	dest := a[0]
	if dest.bad() {
		return tVoid, nil, true
	}
	s, isScalar := dest.t.(*layout.ScalarType)
	if !isScalar || !(s.IsInteger() && s.ScalarKind() != layout.Int16 && s.ScalarKind() != layout.UInt16) {
		c.errorf(core.SemBadAtomic, x.Args[0].Span(), "%s needs an int or uint destination, not '%s'; float atomics are not available on every target, so use integer data and convert with asfloat/asuint", name, dest.t.String())
		return tErr, nil, true
	}
	if !dest.lv {
		c.errorf(core.SemBadAtomic, x.Args[0].Span(), "%s needs a variable to operate on: a groupshared variable or an element of an RWBuffer, RWStructuredBuffer or RWTexture", name)
		return tErr, nil, true
	}
	for i := 1; i < len(a); i++ {
		last := i == len(a)-1
		isOut := (name != "InterlockedCompareStore") && last && ((name == "InterlockedCompareExchange" && i == 3) || (name != "InterlockedCompareExchange" && i == 2))
		if a[i].bad() {
			continue
		}
		if isOut {
			if !a[i].lv {
				c.errorf(core.SemNotAssignable, x.Args[i].Span(), "the last argument of %s receives the original value and must be a variable", name)
			}
			continue
		}
		fc.convertTo(x.Args[i], a[i], dest.t)
	}
	return tVoid, nil, true
}

// intrinsicCall checks a call to an intrinsic function by name.
func (fc *fnCtx) intrinsicCall(x *syntax.CallExpr, name string, args []operand) (operand, bool) {
	c := fc.c
	in := intrinsicTable[name]
	if in == nil {
		return operand{}, false
	}
	if anyBad(args) {
		return errOp(), true
	}
	if len(args) < in.min || len(args) > in.max {
		want := itoa(in.min)
		if in.max != in.min {
			want += " to " + itoa(in.max)
		}
		c.errorf(core.SemArgumentCount, x.Span(), "'%s' takes %s argument%s but %d were given", name, want, plural(in.max), len(args))
		return errOp(), true
	}
	for i, a := range args {
		if a.heap {
			c.errorf(core.SemBadDescriptorHeap, x.Args[i].Span(), "a descriptor heap element must be assigned to a resource variable before it is used")
			return errOp(), true
		}
	}
	ret, argT, ok := in.fn(fc, x, args)
	if !ok {
		c.errorf(core.SemNoOverload, x.Span(), "no overload of '%s' accepts (%s)", name, argTypeList(args))
		return errOp(), true
	}
	if argT != nil {
		for i, a := range args {
			if !layout.Equal(a.t, argT) {
				if _, _, can := convCost(a.t, argT); can {
					fc.body.Conv[x.Args[i]] = argT
				}
			}
		}
	}
	fc.body.Calls[x] = &Callee{Intrinsic: name, Ret: ret}
	return operand{t: ret}, true
}
