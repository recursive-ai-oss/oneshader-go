package msl

import (
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/ir"
)

var simpleIntrinsics = map[ir.Intrinsic]string{
	ir.IntrFloor: "floor", ir.IntrCeil: "ceil", ir.IntrRound: "rint", ir.IntrTrunc: "trunc", ir.IntrFract: "fract",
	ir.IntrSqrt: "sqrt", ir.IntrRsqrt: "rsqrt", ir.IntrExp: "exp", ir.IntrExp2: "exp2", ir.IntrLog: "log", ir.IntrLog2: "log2",
	ir.IntrPow: "pow", ir.IntrSin: "sin", ir.IntrCos: "cos", ir.IntrTan: "tan", ir.IntrAsin: "asin", ir.IntrAcos: "acos",
	ir.IntrAtan: "atan", ir.IntrAtan2: "atan2", ir.IntrSinh: "sinh", ir.IntrCosh: "cosh", ir.IntrTanh: "tanh",
	ir.IntrMin: "min", ir.IntrMax: "max", ir.IntrClamp: "clamp", ir.IntrLerp: "mix", ir.IntrStep: "step",
	ir.IntrSmoothstep: "smoothstep", ir.IntrFma: "fma", ir.IntrCross: "cross", ir.IntrReflect: "reflect",
	ir.IntrRefract: "refract", ir.IntrFaceForward: "faceforward", ir.IntrIsNan: "isnan", ir.IntrIsInf: "isinf",
	ir.IntrCountBits: "popcount", ir.IntrReverseBits: "reverse_bits", ir.IntrDeterminant: "determinant",
}

// intrinsic writes the expression of an OpIntrinsic.
func (f *fn) intrinsic(in *ir.Inst) string {
	u := f.u
	k := ir.Intrinsic(in.Kind)
	x := make([]string, len(in.Args))
	for i, a := range in.Args {
		x[i] = f.val(a)
	}
	t := in.Ty
	at := in.Args[0].Type()
	T := u.vt(t)
	switch k {
	case ir.IntrFract:
		// HLSL defines frac as x - floor(x), so frac(+-infinity) is NaN; Metal's fract returns 0 there.
		return "(" + x[0] + " - floor(" + x[0] + "))"
	case ir.IntrTanh:
		// Metal's tanh returns NaN for large arguments; beyond 10 the float result is exactly +-1.
		return "select(tanh(" + x[0] + "), copysign(" + T + "(1), " + x[0] + "), abs(" + x[0] + ") > " + T + "(10))"
	case ir.IntrAbs:
		switch {
		case at.IsFloat():
			return "abs(" + x[0] + ")"
		case at.ScalarOf().Signed:
			return T + "(abs(" + x[0] + "))"
		}
		return x[0]
	case ir.IntrSign:
		switch {
		case at.IsFloat():
			return "sign(" + x[0] + ")"
		case at.ScalarOf().Signed:
			return "clamp(" + x[0] + ", " + T + "(-1), " + T + "(1))"
		}
		return "min(" + x[0] + ", " + T + "(1))"
	case ir.IntrLength:
		if at.Kind != ir.KVector {
			return "abs(" + x[0] + ")"
		}
		return "length(" + x[0] + ")"
	case ir.IntrDistance:
		if at.Kind != ir.KVector {
			return "abs(" + x[0] + " - " + x[1] + ")"
		}
		return "distance(" + x[0] + ", " + x[1] + ")"
	case ir.IntrNormalize:
		if at.Kind != ir.KVector {
			return "sign(" + x[0] + ")"
		}
		return "normalize(" + x[0] + ")"
	case ir.IntrRadians:
		return paren(x[0]) + " * " + u.floatLit(at.ScalarOf(), floatBitsOf(at.ScalarOf(), 0.017453292519943295))
	case ir.IntrDegrees:
		return paren(x[0]) + " * " + u.floatLit(at.ScalarOf(), floatBitsOf(at.ScalarOf(), 57.29577951308232))
	case ir.IntrInverse:
		return f.inverse(at, x[0])
	case ir.IntrFirstBitLow:
		return "select(ctz(" + x[0] + "), " + T + "(-1), " + x[0] + " == " + T + "(0))"
	case ir.IntrFirstBitHigh:
		v := x[0]
		if at.ScalarOf().Signed {
			v = "select(" + x[0] + ", ~" + paren(x[0]) + ", " + x[0] + " < " + T + "(0))"
		}
		return T + "(31) - " + T + "(clz(" + v + "))"
	case ir.IntrDot4AddI8Packed:
		// Four signed bytes of each operand, multiplied pairwise and summed with the accumulator, wrapping.
		// MSL's dot takes floating-point vectors only, so the four products are written out.
		return "as_type<int>(as_type<uint>(" + x[2] + ") + as_type<uint>(" + dotBytes("int4(as_type<char4>("+x[0]+"))", "int4(as_type<char4>("+x[1]+"))") + "))"
	case ir.IntrDot4AddU8Packed:
		return x[2] + " + " + dotBytes("uint4(as_type<uchar4>("+x[0]+"))", "uint4(as_type<uchar4>("+x[1]+"))")
	case ir.IntrPackHalf2x16:
		return "as_type<uint>(half2(" + x[0] + "))"
	case ir.IntrUnpackHalf2x16:
		return "float2(as_type<half2>(" + x[0] + "))"
	case ir.IntrMin, ir.IntrMax:
		// scalars and vectors of one type
	}
	name, ok := simpleIntrinsics[k]
	if !ok {
		u.fail(CodeInternal, in.Pos, "intrinsic %s is not handled", k)
		return "0"
	}
	return name + "(" + strings.Join(x, ", ") + ")"
}

// floatBitsOf returns the bits of v in the float type t.
func floatBitsOf(t *ir.Type, v float64) uint64 {
	switch t.Width {
	case 16:
		if t.BF16 {
			return uint64(float32bits(float32(v)) >> 16)
		}
		return uint64(float16bits(float32(v)))
	}
	return uint64(float32bits(float32(v)))
}

// inverse calls a generated matrix inverse.
func (f *fn) inverse(t *ir.Type, x string) string {
	u := f.u
	if t.Elem.Kind != ir.KFloat {
		u.unsupported(u.curPos, "inverse of %s", t)
		return x
	}
	name := "inverse" + strconv.Itoa(t.Rows)
	if !u.helperSet[name] {
		u.helperSet[name] = true
		u.helpers.WriteString(inverseHelper(t.Rows))
	}
	return name + "(" + x + ")"
}

// wave writes an OpWave as SIMD-group and quad-group functions.
func (f *fn) wave(in *ir.Inst) {
	u := f.u
	if u.entry.Stage == ir.StageVertex {
		u.unsupported(in.Pos, "wave intrinsics are not available in vertex shaders on Metal")
		return
	}
	k := ir.WaveKind(in.Kind)
	x := make([]string, len(in.Args))
	for i, a := range in.Args {
		x[i] = f.val(a)
	}
	var vt0 *ir.Type
	if len(in.Args) > 0 {
		vt0 = in.Args[0].Type()
	}
	switch k {
	case ir.WaveIsFirstLane:
		f.set(in, "simd_is_first()")
	case ir.WaveAnyTrue:
		f.set(in, "simd_any("+x[0]+")")
	case ir.WaveAllTrue:
		f.set(in, "simd_all("+x[0]+")")
	case ir.WaveAllEqual:
		cmp := x[0] + " == simd_broadcast_first(" + x[0] + ")"
		if vt0.Kind == ir.KVector {
			cmp = "all(" + cmp + ")"
		}
		f.set(in, "simd_all("+cmp+")")
	case ir.WaveBallot:
		b := f.temp(u.e.m.Types.U64)
		f.ln("%s = static_cast<simd_vote::vote_t>(simd_ballot(%s));", b, x[0])
		f.set(in, "uint4(uint("+b+" & 0xFFFFFFFFUL), uint("+b+" >> 32), 0u, 0u)")
	case ir.WaveReadLaneAt:
		f.set(in, "simd_shuffle("+x[0]+", ushort("+x[1]+"))")
	case ir.WaveReadFirst:
		f.set(in, "simd_broadcast_first("+x[0]+")")
	case ir.WaveSum:
		f.set(in, "simd_sum("+x[0]+")")
	case ir.WaveProduct:
		f.set(in, "simd_product("+x[0]+")")
	case ir.WaveMin:
		f.set(in, "simd_min("+x[0]+")")
	case ir.WaveMax:
		f.set(in, "simd_max("+x[0]+")")
	case ir.WaveBitAnd:
		f.set(in, "simd_and("+x[0]+")")
	case ir.WaveBitOr:
		f.set(in, "simd_or("+x[0]+")")
	case ir.WaveBitXor:
		f.set(in, "simd_xor("+x[0]+")")
	case ir.WavePrefixSum:
		f.set(in, "simd_prefix_exclusive_sum("+x[0]+")")
	case ir.WavePrefixProduct:
		f.set(in, "simd_prefix_exclusive_product("+x[0]+")")
	case ir.WaveCountBits:
		f.set(in, "simd_sum(uint("+x[0]+"))")
	case ir.WavePrefixCountBits:
		f.set(in, "simd_prefix_exclusive_sum(uint("+x[0]+"))")
	case ir.QuadSwapX:
		f.set(in, "quad_shuffle_xor("+x[0]+", 1)")
	case ir.QuadSwapY:
		f.set(in, "quad_shuffle_xor("+x[0]+", 2)")
	case ir.QuadSwapDiagonal:
		f.set(in, "quad_shuffle_xor("+x[0]+", 3)")
	case ir.QuadReadLaneAt:
		f.set(in, "quad_shuffle("+x[0]+", ushort("+x[1]+"))")
	default:
		u.fail(CodeInternal, in.Pos, "wave operation %s is not handled", k)
	}
}

// inverseHelper writes a generic square matrix inverse (adjugate over determinant) for n = 2, 3, 4.
func inverseHelper(n int) string {
	switch n {
	case 2:
		return `template <typename T>
matrix<T, 2, 2> inverse2(matrix<T, 2, 2> m) {
    T det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    T r = T(1) / det;
    return matrix<T, 2, 2>(vec<T, 2>(m[1][1], -m[0][1]) * r, vec<T, 2>(-m[1][0], m[0][0]) * r);
}
`
	case 3:
		return `template <typename T>
matrix<T, 3, 3> inverse3(matrix<T, 3, 3> m) {
    vec<T, 3> c0 = cross(m[1], m[2]);
    vec<T, 3> c1 = cross(m[2], m[0]);
    vec<T, 3> c2 = cross(m[0], m[1]);
    T r = T(1) / dot(m[0], c0);
    return transpose(matrix<T, 3, 3>(c0 * r, c1 * r, c2 * r));
}
`
	}
	return `template <typename T>
matrix<T, 4, 4> inverse4(matrix<T, 4, 4> m) {
    T a00 = m[0][0], a01 = m[0][1], a02 = m[0][2], a03 = m[0][3];
    T a10 = m[1][0], a11 = m[1][1], a12 = m[1][2], a13 = m[1][3];
    T a20 = m[2][0], a21 = m[2][1], a22 = m[2][2], a23 = m[2][3];
    T a30 = m[3][0], a31 = m[3][1], a32 = m[3][2], a33 = m[3][3];
    T b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
    T b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
    T b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
    T b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
    T r = T(1) / (b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06);
    matrix<T, 4, 4> o;
    o[0] = vec<T, 4>(a11 * b11 - a12 * b10 + a13 * b09, a02 * b10 - a01 * b11 - a03 * b09, a31 * b05 - a32 * b04 + a33 * b03, a22 * b04 - a21 * b05 - a23 * b03) * r;
    o[1] = vec<T, 4>(a12 * b08 - a10 * b11 - a13 * b07, a00 * b11 - a02 * b08 + a03 * b07, a32 * b02 - a30 * b05 - a33 * b01, a20 * b05 - a22 * b02 + a23 * b01) * r;
    o[2] = vec<T, 4>(a10 * b10 - a11 * b08 + a13 * b06, a01 * b08 - a00 * b10 - a03 * b06, a30 * b04 - a31 * b02 + a33 * b00, a21 * b02 - a20 * b04 - a23 * b00) * r;
    o[3] = vec<T, 4>(a11 * b07 - a10 * b09 - a12 * b06, a00 * b09 - a01 * b07 + a02 * b06, a31 * b01 - a30 * b03 - a32 * b00, a20 * b03 - a21 * b01 + a22 * b00) * r;
    return o;
}
`
}

// dotBytes writes the dot product of two integer 4-vectors as the sum of four products.
func dotBytes(a, b string) string {
	s := "(" + a + ".x * " + b + ".x"
	for _, c := range []string{"y", "z", "w"} {
		s += " + " + a + "." + c + " * " + b + "." + c
	}
	return s + ")"
}
