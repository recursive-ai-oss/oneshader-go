package opt

import (
	"math"

	"recursiveai.org/go/oneshader/ir"
)

// This file holds the scalar folding kernels. A kernel folds only results every target computes the same
// way: wrapping integer arithmetic, in-range shifts, and float results that are finite, normal (or an
// exact zero) in the operand's own precision. Anything else (division by zero, INT_MIN / -1, NaN and
// infinite or subnormal operands, overflow or underflow, out-of-range conversions, transcendentals)
// is left to the GPU, which may flush or trap differently.
//
// Every float operation is a single IEEE operation on one type, so no multiply feeds an add and a fused
// multiply-add cannot change a result.

// sext returns the value of the integer bits of type t as an int64 (sign-extended when signed).
func sext(t *ir.Type, bits uint64) int64 {
	if t.Signed && t.Width < 64 {
		s := uint(64 - t.Width)
		return int64(bits<<s) >> s
	}
	return int64(bits)
}

func optMask(t *ir.Type, v uint64) uint64 {
	switch t.Kind {
	case ir.KBool:
		if v != 0 {
			return 1
		}
		return 0
	case ir.KInt, ir.KFloat:
		if t.Width < 64 {
			return v & (1<<uint(t.Width) - 1)
		}
	}
	return v
}

// floatVal decodes a finite, normal or zero float of width 32 or 64; ok is false for everything else.
func floatVal(t *ir.Type, bits uint64) (float64, bool) {
	switch {
	case t.Kind != ir.KFloat || t.BF16:
		return 0, false
	case t.Width == 32:
		f := math.Float32frombits(uint32(bits))
		if !normalOrZero32(f) {
			return 0, false
		}
		return float64(f), true
	case t.Width == 64:
		f := math.Float64frombits(bits)
		if !normalOrZero64(f) {
			return 0, false
		}
		return f, true
	}
	return 0, false
}

func normalOrZero32(f float32) bool {
	a := math.Float32bits(f) & 0x7fffffff
	return a == 0 || (a >= 0x00800000 && a < 0x7f800000)
}

func normalOrZero64(f float64) bool {
	a := math.Float64bits(f) &^ (1 << 63)
	return a == 0 || (a >= 1<<52 && a < 0x7ff<<52)
}

// foldFloat32 computes a op b in float32. ok is false when an operand or the result is not finite and
// normal or zero, or when the result underflows to zero from non-zero operands.
func foldFloat32(op ir.Op, a, b float32) (float32, bool) {
	if !normalOrZero32(a) || !normalOrZero32(b) {
		return 0, false
	}
	var r float32
	exactZero := false
	switch op {
	case ir.OpAdd:
		r = a + b
		exactZero = float64(a)+float64(b) == 0
	case ir.OpSub:
		r = a - b
		exactZero = float64(a)-float64(b) == 0
	case ir.OpMul:
		r = a * b
		exactZero = a == 0 || b == 0
	case ir.OpDiv:
		if b == 0 {
			return 0, false
		}
		r = a / b
		exactZero = a == 0
	case ir.OpRem:
		if b == 0 {
			return 0, false
		}
		r = float32(math.Mod(float64(a), float64(b)))
		exactZero = true // fmod is exact, so a zero result is a true zero
	default:
		return 0, false
	}
	if !normalOrZero32(r) || (r == 0 && !exactZero) {
		return 0, false
	}
	return r, true
}

func foldFloat64(op ir.Op, a, b float64) (float64, bool) {
	if !normalOrZero64(a) || !normalOrZero64(b) {
		return 0, false
	}
	var r float64
	exactZero := false
	switch op {
	case ir.OpAdd:
		r = a + b
		exactZero = a == -b
	case ir.OpSub:
		r = a - b
		exactZero = a == b
	case ir.OpMul:
		r = a * b
		exactZero = a == 0 || b == 0
	case ir.OpDiv:
		if b == 0 {
			return 0, false
		}
		r = a / b
		exactZero = a == 0
	case ir.OpRem:
		if b == 0 {
			return 0, false
		}
		r = math.Mod(a, b)
		exactZero = true
	default:
		return 0, false
	}
	if !normalOrZero64(r) || (r == 0 && !exactZero) {
		return 0, false
	}
	return r, true
}

// foldBinScalar folds a binary arithmetic, bitwise or shift operation on scalars of type t.
func foldBinScalar(op ir.Op, t *ir.Type, a, b uint64) (uint64, bool) {
	switch t.Kind {
	case ir.KBool:
		switch op {
		case ir.OpAnd:
			return a & b, true
		case ir.OpOr:
			return a | b, true
		case ir.OpXor:
			return a ^ b, true
		}
		return 0, false
	case ir.KFloat:
		switch {
		case t.BF16:
			return 0, false
		case t.Width == 32:
			r, ok := foldFloat32(op, math.Float32frombits(uint32(a)), math.Float32frombits(uint32(b)))
			return uint64(math.Float32bits(r)), ok
		case t.Width == 64:
			r, ok := foldFloat64(op, math.Float64frombits(a), math.Float64frombits(b))
			return math.Float64bits(r), ok
		}
		return 0, false
	case ir.KInt:
	default:
		return 0, false
	}
	w := uint(t.Width)
	sa, sb := sext(t, a), sext(t, b)
	var r uint64
	switch op {
	case ir.OpAdd:
		r = a + b
	case ir.OpSub:
		r = a - b
	case ir.OpMul:
		r = a * b
	case ir.OpDiv, ir.OpRem:
		if b == 0 {
			return 0, false
		}
		if t.Signed {
			if sb == -1 && sa == -1<<(w-1) {
				return 0, false
			}
			if op == ir.OpDiv {
				r = uint64(sa / sb)
			} else {
				r = uint64(sa % sb)
			}
		} else if op == ir.OpDiv {
			r = a / b
		} else {
			r = a % b
		}
	case ir.OpAnd:
		r = a & b
	case ir.OpOr:
		r = a | b
	case ir.OpXor:
		r = a ^ b
	case ir.OpShl, ir.OpShr:
		if b >= uint64(w) {
			return 0, false // beyond the width the result is undefined in SPIR-V
		}
		switch {
		case op == ir.OpShl:
			r = a << b
		case t.Signed:
			r = uint64(sa >> b)
		default:
			r = a >> b
		}
	default:
		return 0, false
	}
	return optMask(t, r), true
}

func foldUnaryScalar(op ir.Op, t *ir.Type, a uint64) (uint64, bool) {
	switch op {
	case ir.OpNot:
		switch t.Kind {
		case ir.KBool:
			return a ^ 1, true
		case ir.KInt:
			return optMask(t, ^a), true
		}
	case ir.OpNeg:
		switch t.Kind {
		case ir.KInt:
			return optMask(t, -a), true
		case ir.KFloat:
			if _, ok := floatVal(t, a); ok {
				return a ^ (1 << uint(t.Width-1)), true
			}
		}
	}
	return 0, false
}

// foldCompareScalar folds a comparison of two scalars of type t.
func foldCompareScalar(op ir.Op, t *ir.Type, a, b uint64) (bool, bool) {
	var c int // -1, 0, 1
	switch t.Kind {
	case ir.KBool:
		switch op {
		case ir.OpEq:
			return a == b, true
		case ir.OpNe:
			return a != b, true
		}
		return false, false
	case ir.KInt:
		if t.Signed {
			x, y := sext(t, a), sext(t, b)
			c = cmp3(x < y, x > y)
		} else {
			c = cmp3(a < b, a > b)
		}
	case ir.KFloat:
		x, ok1 := floatVal(t, a)
		y, ok2 := floatVal(t, b)
		if !ok1 || !ok2 {
			return false, false
		}
		c = cmp3(x < y, x > y)
	default:
		return false, false
	}
	switch op {
	case ir.OpEq:
		return c == 0, true
	case ir.OpNe:
		return c != 0, true
	case ir.OpLt:
		return c < 0, true
	case ir.OpLe:
		return c <= 0, true
	case ir.OpGt:
		return c > 0, true
	case ir.OpGe:
		return c >= 0, true
	}
	return false, false
}

func cmp3(lt, gt bool) int {
	switch {
	case lt:
		return -1
	case gt:
		return 1
	}
	return 0
}

// foldConvertScalar folds a numeric conversion from scalar type s to d.
func foldConvertScalar(s, d *ir.Type, a uint64) (uint64, bool) {
	switch {
	case s == d:
		return a, true
	case s.Kind == ir.KBool && d.Kind == ir.KInt:
		return a & 1, true
	case s.Kind == ir.KInt && d.Kind == ir.KBool:
		return b2u(a != 0), true
	case s.Kind == ir.KInt && d.Kind == ir.KInt:
		return optMask(d, uint64(sext(s, a))), true
	case s.Kind == ir.KInt && d.Kind == ir.KFloat && !d.BF16:
		var v int64
		var u uint64
		if s.Signed {
			v = sext(s, a)
			u = uint64(absInt(v))
		} else {
			u = a
		}
		limit := uint64(1) << 24
		if d.Width == 64 {
			limit = 1 << 53
		}
		if d.Width != 32 && d.Width != 64 || u > limit || (s.Signed && v == math.MinInt64) {
			return 0, false
		}
		f := float64(u)
		if s.Signed && v < 0 {
			f = -f
		}
		if d.Width == 32 {
			return uint64(math.Float32bits(float32(f))), true
		}
		return math.Float64bits(f), true
	case s.Kind == ir.KFloat && d.Kind == ir.KInt:
		f, ok := floatVal(s, a)
		if !ok {
			return 0, false
		}
		f = math.Trunc(f)
		if d.Signed {
			lo, hi := -math.Ldexp(1, d.Width-1), math.Ldexp(1, d.Width-1)
			if f < lo || f >= hi {
				return 0, false
			}
			return optMask(d, uint64(int64(f))), true
		}
		if f < 0 || f >= math.Ldexp(1, d.Width) {
			return 0, false
		}
		return uint64(f), true
	case s.Kind == ir.KFloat && d.Kind == ir.KFloat && !s.BF16 && !d.BF16:
		f, ok := floatVal(s, a)
		if !ok {
			return 0, false
		}
		switch {
		case s.Width == 32 && d.Width == 64:
			return math.Float64bits(f), true
		case s.Width == 64 && d.Width == 32:
			r := float32(f)
			if !normalOrZero32(r) || (r == 0 && f != 0) {
				return 0, false
			}
			return uint64(math.Float32bits(r)), true
		}
	}
	return 0, false
}

func absInt(v int64) int64 {
	if v < 0 {
		return -v
	}
	return v
}

func b2u(b bool) uint64 {
	if b {
		return 1
	}
	return 0
}

// foldIntrinsicScalar folds the exact intrinsics: integer abs, min, max, clamp and the float rounding
// functions floor, ceil and trunc, and float abs.
func foldIntrinsicScalar(k ir.Intrinsic, t *ir.Type, a []uint64) (uint64, bool) {
	switch t.Kind {
	case ir.KInt:
		switch k {
		case ir.IntrAbs:
			if !t.Signed {
				return a[0], true
			}
			return optMask(t, uint64(absInt(sext(t, a[0])))), true
		case ir.IntrMin, ir.IntrMax:
			less := a[0] < a[1]
			if t.Signed {
				less = sext(t, a[0]) < sext(t, a[1])
			}
			if (k == ir.IntrMin) == less || a[0] == a[1] {
				return a[0], true
			}
			return a[1], true
		case ir.IntrClamp:
			lo, hi := a[1], a[2]
			gt := func(x, y uint64) bool {
				if t.Signed {
					return sext(t, x) > sext(t, y)
				}
				return x > y
			}
			if gt(lo, hi) {
				return 0, false // the result of an inverted range is unspecified
			}
			x := a[0]
			if gt(lo, x) {
				x = lo
			}
			if gt(x, hi) {
				x = hi
			}
			return x, true
		}
	case ir.KFloat:
		f, ok := floatVal(t, a[0])
		if !ok {
			return 0, false
		}
		var r float64
		switch k {
		case ir.IntrAbs:
			r = math.Abs(f)
		case ir.IntrFloor:
			r = math.Floor(f)
		case ir.IntrCeil:
			r = math.Ceil(f)
		case ir.IntrTrunc:
			r = math.Trunc(f)
		default:
			return 0, false
		}
		if t.Width == 32 {
			return uint64(math.Float32bits(float32(r))), true
		}
		return math.Float64bits(r), true
	}
	return 0, false
}
