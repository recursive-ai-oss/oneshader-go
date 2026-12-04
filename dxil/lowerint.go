package dxil

import (
	"math"

	"recursiveai.org/go/oneshader/ir"
)

// fconst makes a floating-point constant of the LLVM type t.
func (x *fx) fconst(t *ltype, v float64) *lconst {
	switch t.k {
	case tDouble:
		return x.b.m.cf(t, math.Float64bits(v))
	case tHalf:
		return x.b.m.cf(t, uint64(f32ToHalf(float32(v))))
	}
	return x.b.m.cf(t, uint64(math.Float32bits(float32(v))))
}

// f32ToHalf rounds to the nearest IEEE half precision value, ties to even.
func f32ToHalf(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int32(b>>23) & 0xff
	man := b & 0x7fffff
	switch {
	case exp == 0xff:
		if man != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	case exp > 142:
		return sign | 0x7c00
	case exp < 103:
		return sign
	case exp < 113:
		man |= 0x800000
		shift := uint(126 - exp)
		h := uint16(man >> shift)
		rem := man & (1<<shift - 1)
		half := uint32(1) << (shift - 1)
		if rem > half || rem == half && h&1 == 1 {
			h++
		}
		return sign | h
	}
	h := sign | uint16(exp-112)<<10 | uint16(man>>13)
	rem := man & 0x1fff
	if rem > 0x1000 || rem == 0x1000 && h&1 == 1 {
		h++
	}
	return h
}

func at(vs []lval, i int) lval {
	if len(vs) == 1 {
		return vs[0]
	}
	return vs[i]
}

func (x *fx) un(code int, a lval) lval {
	if a.lt().k == tDouble && code != opSaturate && code != opFAbs {
		// DXIL's unary math operations take half and float only; double has no square root, rounding or
		// transcendental operation.
		x.unsupported("a double-precision math intrinsic (DXIL provides none)")
		return a
	}
	return x.dxop(code, "unary", a.lt(), a.lt(), fnReadNone, a)
}

func (x *fx) bn(code int, a, b lval) lval {
	return x.dxop(code, "binary", a.lt(), a.lt(), fnReadNone, a, b)
}

func (x *fx) tn(code int, a, b, c lval) lval {
	return x.dxop(code, "tertiary", a.lt(), a.lt(), fnReadNone, a, b, c)
}

func (x *fx) fmul(a, b lval) lval { return x.bin(bMul, a, b) }
func (x *fx) fadd(a, b lval) lval { return x.bin(bAdd, a, b) }
func (x *fx) fsub(a, b lval) lval { return x.bin(bSub, a, b) }

// dotv is the sum of products of two equally long component lists.
func (x *fx) dotv(a, b []lval) lval {
	if t := a[0].lt(); t.k == tFloat && len(a) >= 2 && len(a) <= 4 {
		args := append(append([]lval(nil), a...), b...)
		return x.dxop(opDot2+len(a)-2, "dot"+string(rune('0'+len(a))), t, t, fnReadNone, args...)
	}
	r := x.fmul(a[0], b[0])
	for i := 1; i < len(a); i++ {
		r = x.fadd(r, x.fmul(a[i], b[i]))
	}
	return r
}

func (x *fx) intrinsic(in *ir.Inst) []lval {
	k := ir.Intrinsic(in.Kind)
	var a [][]lval
	for _, v := range in.Args {
		a = append(a, x.get(v))
	}
	lt := x.leaf0(in.Args[0])
	fl := isFloat(lt)
	signed := lt.Kind == ir.KInt && lt.Signed
	rl := x.leaves(in.Ty)
	n := len(rl)
	each := func(f func(i int) lval) []lval {
		o := make([]lval, n)
		for i := range o {
			o[i] = f(i)
		}
		return o
	}
	one := func(v lval) []lval { return []lval{v} }
	ft := func(i int) *ltype { return a[0][min(i, len(a[0])-1)].lt() }
	switch k {
	case ir.IntrAbs:
		return each(func(i int) lval {
			v := at(a[0], i)
			if fl {
				return x.un(opFAbs, v)
			}
			return x.bn(opIMax, v, x.bin(bSub, x.zero(v.lt()), v))
		})
	case ir.IntrSign:
		return each(func(i int) lval {
			v := at(a[0], i)
			var gt, lo lval
			if fl {
				gt, lo = x.cmp(pFOGT, v, x.zero(v.lt())), x.cmp(pFOLT, v, x.zero(v.lt()))
			} else if signed {
				gt, lo = x.cmp(pSGT, v, x.zero(v.lt())), x.cmp(pSLT, v, x.zero(v.lt()))
			} else {
				gt, lo = x.cmp(pUGT, v, x.zero(v.lt())), x.b.m.i1(false)
			}
			rt := x.lty(rl[i])
			var p, m, z lval
			if rt.isFloat() {
				p, m, z = x.fconst(rt, 1), x.fconst(rt, -1), x.fconst(rt, 0)
			} else {
				p, m, z = x.b.m.ci(rt, 1), x.b.m.ci(rt, ^uint64(0)), x.b.m.ci(rt, 0)
			}
			if c, ok := lo.(*lconst); ok && c.bits == 0 {
				return x.sel(gt, p, z)
			}
			return x.sel(gt, p, x.sel(lo, m, z))
		})
	case ir.IntrFloor:
		return each(func(i int) lval { return x.un(opRoundNI, at(a[0], i)) })
	case ir.IntrCeil:
		return each(func(i int) lval { return x.un(opRoundPI, at(a[0], i)) })
	case ir.IntrRound:
		return each(func(i int) lval { return x.un(opRoundNE, at(a[0], i)) })
	case ir.IntrTrunc:
		return each(func(i int) lval { return x.un(opRoundZ, at(a[0], i)) })
	case ir.IntrFract:
		return each(func(i int) lval { return x.un(opFrc, at(a[0], i)) })
	case ir.IntrSqrt:
		return each(func(i int) lval { return x.un(opSqrt, at(a[0], i)) })
	case ir.IntrRsqrt:
		return each(func(i int) lval { return x.un(opRsqrt, at(a[0], i)) })
	case ir.IntrExp2:
		return each(func(i int) lval { return x.un(opExp, at(a[0], i)) })
	case ir.IntrLog2:
		return each(func(i int) lval { return x.un(opLog, at(a[0], i)) })
	case ir.IntrExp:
		return each(func(i int) lval {
			v := at(a[0], i)
			return x.un(opExp, x.fmul(v, x.fconst(v.lt(), math.Log2E)))
		})
	case ir.IntrLog:
		return each(func(i int) lval {
			v := at(a[0], i)
			return x.fmul(x.un(opLog, v), x.fconst(v.lt(), math.Ln2))
		})
	case ir.IntrPow:
		return each(func(i int) lval {
			b, e := at(a[0], i), at(a[1], i)
			return x.un(opExp, x.fmul(e, x.un(opLog, b)))
		})
	case ir.IntrSin:
		return each(func(i int) lval { return x.un(opSin, at(a[0], i)) })
	case ir.IntrCos:
		return each(func(i int) lval { return x.un(opCos, at(a[0], i)) })
	case ir.IntrTan:
		return each(func(i int) lval { return x.un(opTan, at(a[0], i)) })
	case ir.IntrAsin:
		return each(func(i int) lval { return x.un(opAsin, at(a[0], i)) })
	case ir.IntrAcos:
		return each(func(i int) lval { return x.un(opAcos, at(a[0], i)) })
	case ir.IntrAtan:
		return each(func(i int) lval { return x.un(opAtan, at(a[0], i)) })
	case ir.IntrSinh:
		return each(func(i int) lval { return x.un(opHsin, at(a[0], i)) })
	case ir.IntrCosh:
		return each(func(i int) lval { return x.un(opHcos, at(a[0], i)) })
	case ir.IntrTanh:
		return each(func(i int) lval { return x.un(opHtan, at(a[0], i)) })
	case ir.IntrAtan2:
		return each(func(i int) lval { return x.atan2(at(a[0], i), at(a[1], i)) })
	case ir.IntrMin, ir.IntrMax:
		return each(func(i int) lval {
			u, v := at(a[0], i), at(a[1], i)
			switch {
			case fl && k == ir.IntrMin:
				return x.bn(opFMin, u, v)
			case fl:
				return x.bn(opFMax, u, v)
			case signed && k == ir.IntrMin:
				return x.bn(opIMin, u, v)
			case signed:
				return x.bn(opIMax, u, v)
			case k == ir.IntrMin:
				return x.bn(opUMin, u, v)
			}
			return x.bn(opUMax, u, v)
		})
	case ir.IntrClamp:
		return each(func(i int) lval {
			v, lo, hi := at(a[0], i), at(a[1], i), at(a[2], i)
			mx, mn := opFMax, opFMin
			if !fl {
				mx, mn = opUMax, opUMin
				if signed {
					mx, mn = opIMax, opIMin
				}
			}
			return x.bn(mn, x.bn(mx, v, lo), hi)
		})
	case ir.IntrLerp:
		return each(func(i int) lval {
			p, q, s := at(a[0], i), at(a[1], i), at(a[2], i)
			return x.fadd(p, x.fmul(s, x.fsub(q, p)))
		})
	case ir.IntrStep:
		return each(func(i int) lval {
			e, v := at(a[0], i), at(a[1], i)
			t := v.lt()
			return x.sel(x.cmp(pFOGE, v, e), x.fconst(t, 1), x.fconst(t, 0))
		})
	case ir.IntrSmoothstep:
		return each(func(i int) lval {
			lo, hi, v := at(a[0], i), at(a[1], i), at(a[2], i)
			t := v.lt()
			q := x.bin(bSDiv, x.fsub(v, lo), x.fsub(hi, lo))
			q = x.bn(opFMin, x.bn(opFMax, q, x.fconst(t, 0)), x.fconst(t, 1))
			return x.fmul(x.fmul(q, q), x.fsub(x.fconst(t, 3), x.fmul(x.fconst(t, 2), q)))
		})
	case ir.IntrFma:
		return each(func(i int) lval {
			p, q, r := at(a[0], i), at(a[1], i), at(a[2], i)
			if p.lt().k == tDouble {
				x.flags |= 1 << 6
				return x.tn(opFma, p, q, r)
			}
			return x.tn(opFMad, p, q, r)
		})
	case ir.IntrLength:
		return one(x.un(opSqrt, x.dotv(a[0], a[0])))
	case ir.IntrDistance:
		d := make([]lval, len(a[0]))
		for i := range d {
			d[i] = x.fsub(a[0][i], a[1][i])
		}
		return one(x.un(opSqrt, x.dotv(d, d)))
	case ir.IntrCross:
		u, v := a[0], a[1]
		c := func(i, j int) lval { return x.fsub(x.fmul(u[i], v[j]), x.fmul(u[j], v[i])) }
		return []lval{c(1, 2), c(2, 0), c(0, 1)}
	case ir.IntrNormalize:
		r := x.un(opRsqrt, x.dotv(a[0], a[0]))
		return each(func(i int) lval { return x.fmul(a[0][i], r) })
	case ir.IntrReflect:
		d := x.dotv(a[1], a[0])
		s := x.fmul(d, x.fconst(d.lt(), 2))
		return each(func(i int) lval { return x.fsub(a[0][i], x.fmul(s, a[1][i])) })
	case ir.IntrRefract:
		t := a[0][0].lt()
		d := x.dotv(a[1], a[0])
		eta := a[2][0]
		kk := x.fsub(x.fconst(t, 1), x.fmul(x.fmul(eta, eta), x.fsub(x.fconst(t, 1), x.fmul(d, d))))
		root := x.un(opSqrt, kk)
		neg := x.cmp(pFOLT, kk, x.fconst(t, 0))
		return each(func(i int) lval {
			r := x.fsub(x.fmul(eta, a[0][i]), x.fmul(x.fadd(x.fmul(eta, d), root), a[1][i]))
			return x.sel(neg, x.fconst(t, 0), r)
		})
	case ir.IntrFaceForward:
		t := a[0][0].lt()
		d := x.dotv(a[2], a[1])
		lo := x.cmp(pFOLT, d, x.fconst(t, 0))
		return each(func(i int) lval { return x.sel(lo, a[0][i], x.fsub(x.fconst(t, 0), a[0][i])) })
	case ir.IntrDeterminant:
		return one(x.det(a[0], int(math.Round(math.Sqrt(float64(len(a[0])))))))
	case ir.IntrInverse:
		return x.inverse(a[0])
	case ir.IntrRadians, ir.IntrDegrees:
		return each(func(i int) lval {
			v := at(a[0], i)
			f := math.Pi / 180
			if k == ir.IntrDegrees {
				f = 180 / math.Pi
			}
			return x.fmul(v, x.fconst(v.lt(), f))
		})
	case ir.IntrIsNan, ir.IntrIsInf:
		c := opIsNaN
		if k == ir.IntrIsInf {
			c = opIsInf
		}
		return each(func(i int) lval {
			v := at(a[0], i)
			return x.dxop(c, "isSpecialFloat", v.lt(), x.b.tt.i1, fnReadNone, v)
		})
	case ir.IntrCountBits:
		return each(func(i int) lval {
			v := at(a[0], i)
			return x.dxop(opCountbits, "unaryBits", v.lt(), x.b.tt.i32, fnReadNone, v)
		})
	case ir.IntrReverseBits:
		return each(func(i int) lval { return x.un(opBfrev, at(a[0], i)) })
	case ir.IntrFirstBitLow:
		return each(func(i int) lval {
			v := at(a[0], i)
			return x.dxop(opFirstbitLo, "unaryBits", v.lt(), x.b.tt.i32, fnReadNone, v)
		})
	case ir.IntrFirstBitHigh:
		return each(func(i int) lval {
			v := at(a[0], i)
			op := opFirstbitHi
			if signed {
				op = opFirstbitSHi
			}
			r := x.dxop(op, "unaryBits", v.lt(), x.b.tt.i32, fnReadNone, v)
			none := x.cmp(pEQ, r, x.b.m.ci(x.b.tt.i32, 0xFFFFFFFF))
			return x.sel(none, r, x.bin(bSub, x.i32(31), r))
		})
	case ir.IntrPackHalf2x16:
		lo := x.dxop(130, "legacyF32ToF16", nil, x.b.tt.i32, fnReadNone, a[0][0])
		hi := x.dxop(130, "legacyF32ToF16", nil, x.b.tt.i32, fnReadNone, a[0][1])
		return one(x.bin(bOr, lo, x.bin(bShl, hi, x.i32(16))))
	case ir.IntrUnpackHalf2x16:
		v := a[0][0]
		lo := x.bin(bAnd, v, x.i32(0xFFFF))
		hi := x.bin(bLShr, v, x.i32(16))
		return []lval{x.dxop(131, "legacyF16ToF32", nil, x.b.tt.f32, fnReadNone, lo), x.dxop(131, "legacyF16ToF32", nil, x.b.tt.f32, fnReadNone, hi)}
	case ir.IntrDot4AddI8Packed, ir.IntrDot4AddU8Packed:
		x.need(4, "packed 8-bit dot products (dot4add)")
		code := opDot4AddI8Packed
		if k == ir.IntrDot4AddU8Packed {
			code = opDot4AddU8Packed
		}
		return one(x.dxop(code, "dot4AddPacked", x.b.tt.i32, x.b.tt.i32, fnReadNone, a[2][0], a[0][0], a[1][0]))
	}
	_ = ft
	x.unsupported("the %s intrinsic", k)
	return nil
}

// atan2 follows the quadrant rules of the C library: atan(y/x), shifted by pi for x < 0.
func (x *fx) atan2(y, xx lval) lval {
	t := y.lt()
	z, pi, hp := x.fconst(t, 0), x.fconst(t, math.Pi), x.fconst(t, math.Pi/2)
	q := x.un(opAtan, x.bin(bSDiv, y, xx))
	neg := x.cmp(pFOLT, xx, z)
	yneg := x.cmp(pFOLT, y, z)
	adj := x.sel(yneg, x.fsub(q, pi), x.fadd(q, pi))
	r := x.sel(neg, adj, q)
	xz := x.cmp(pFOEQ, xx, z)
	axis := x.sel(x.cmp(pFOGT, y, z), hp, x.sel(yneg, x.fsub(z, hp), z))
	return x.sel(xz, axis, r)
}

func (x *fx) det(m []lval, n int) lval {
	switch n {
	case 1:
		return m[0]
	case 2:
		return x.fsub(x.fmul(m[0], m[3]), x.fmul(m[1], m[2]))
	}
	var acc lval
	for c := 0; c < n; c++ {
		minor := x.minor(m, n, 0, c)
		t := x.fmul(m[c], x.det(minor, n-1))
		switch {
		case acc == nil:
			acc = t
		case c%2 == 1:
			acc = x.fsub(acc, t)
		default:
			acc = x.fadd(acc, t)
		}
	}
	return acc
}

func (x *fx) minor(m []lval, n, r, c int) []lval {
	var o []lval
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if i != r && j != c {
				o = append(o, m[i*n+j])
			}
		}
	}
	return o
}

// inverseCofactorMax is the largest matrix inverted by cofactors; bigger ones use elimination. HLSL matrices stop at
// 4x4, so only a test lowers the threshold to run the elimination through a module.
var inverseCofactorMax = 4

// maxInverse bounds the matrices inverted by elimination; a bigger one would not fit a signature or a register file anyway.
const maxInverse = 16

// inverseElim inverts an n x n matrix by Gauss-Jordan elimination with partial pivoting, written with selects instead
// of branches so every lane runs the same instructions. Cofactor expansion, which the small sizes use, grows as n!.
func (x *fx) inverseElim(m []lval, n int) []lval {
	t := m[0].lt()
	zero, one := x.fconst(t, 0), x.fconst(t, 1)
	a := append([]lval(nil), m...)
	b := make([]lval, n*n)
	for i := range b {
		b[i] = zero
		if i/n == i%n {
			b[i] = one
		}
	}
	it := x.b.tt.i32
	for c := 0; c < n; c++ {
		// the row at or below c holding the largest magnitude in column c
		best := x.un(opFAbs, a[c*n+c])
		var at lval = x.b.m.ci(it, uint64(c))
		for r := c + 1; r < n; r++ {
			v := x.un(opFAbs, a[r*n+c])
			gt := x.cmp(pFOGT, v, best)
			best = x.sel(gt, v, best)
			at = x.sel(gt, x.b.m.ci(it, uint64(r)), at)
		}
		// swap row c with that row
		for _, mat := range [][]lval{a, b} {
			for j := 0; j < n; j++ {
				top := mat[c*n+j]
				picked := top
				for r := c + 1; r < n; r++ {
					picked = x.sel(x.cmp(pEQ, at, x.b.m.ci(it, uint64(r))), mat[r*n+j], picked)
				}
				for r := c + 1; r < n; r++ {
					mat[r*n+j] = x.sel(x.cmp(pEQ, at, x.b.m.ci(it, uint64(r))), top, mat[r*n+j])
				}
				mat[c*n+j] = picked
			}
		}
		piv := a[c*n+c]
		for j := 0; j < n; j++ {
			a[c*n+j] = x.bin(bSDiv, a[c*n+j], piv)
			b[c*n+j] = x.bin(bSDiv, b[c*n+j], piv)
		}
		for r := 0; r < n; r++ {
			if r == c {
				continue
			}
			f := a[r*n+c]
			for j := 0; j < n; j++ {
				a[r*n+j] = x.fsub(a[r*n+j], x.fmul(f, a[c*n+j]))
				b[r*n+j] = x.fsub(b[r*n+j], x.fmul(f, b[c*n+j]))
			}
		}
	}
	return b
}

func (x *fx) inverse(m []lval) []lval {
	n := int(math.Round(math.Sqrt(float64(len(m)))))
	if n > inverseCofactorMax {
		if n > maxInverse {
			x.unsupported("the inverse of a %dx%d matrix (the limit is %dx%d)", n, n, maxInverse, maxInverse)
			return m
		}
		return x.inverseElim(m, n)
	}
	d := x.det(m, n)
	out := make([]lval, len(m))
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			var cof lval
			if n == 1 {
				cof = x.fconst(m[0].lt(), 1)
			} else {
				cof = x.det(x.minor(m, n, j, i), n-1)
				if (i+j)%2 == 1 {
					cof = x.fsub(x.fconst(cof.lt(), 0), cof)
				}
			}
			out[i*n+j] = x.bin(bSDiv, cof, d)
		}
	}
	return out
}

func (x *fx) deriv(in *ir.Inst) []lval {
	a := x.get(in.Args[0])
	var op [2]int
	switch ir.Deriv(in.Kind) {
	case ir.DerivDdx, ir.DerivDdxCoarse:
		op = [2]int{opDerivCoarseX}
	case ir.DerivDdy, ir.DerivDdyCoarse:
		op = [2]int{opDerivCoarseY}
	case ir.DerivDdxFine:
		op = [2]int{opDerivFineX}
	case ir.DerivDdyFine:
		op = [2]int{opDerivFineY}
	}
	out := make([]lval, len(a))
	for i, v := range a {
		if ir.Deriv(in.Kind) == ir.DerivFwidth {
			dx := x.dxop(opDerivCoarseX, "unary", v.lt(), v.lt(), fnReadNone, v)
			dy := x.dxop(opDerivCoarseY, "unary", v.lt(), v.lt(), fnReadNone, v)
			out[i] = x.fadd(x.un(opFAbs, dx), x.un(opFAbs, dy))
			continue
		}
		out[i] = x.dxop(op[0], "unary", v.lt(), v.lt(), fnReadNone, v)
	}
	return out
}

func (x *fx) matrixOp(in *ir.Inst) []lval {
	switch in.Op {
	case ir.OpDot:
		a, b := x.get(in.Args[0]), x.get(in.Args[1])
		return []lval{x.dotv(a, b)}
	case ir.OpTranspose:
		t := in.Args[0].Type()
		a := x.get(in.Args[0])
		out := make([]lval, len(a))
		for r := 0; r < t.Rows; r++ {
			for c := 0; c < t.Cols; c++ {
				out[c*t.Rows+r] = a[r*t.Cols+c]
			}
		}
		return out
	}
	ta, tb := in.Args[0].Type(), in.Args[1].Type()
	a, b := x.get(in.Args[0]), x.get(in.Args[1])
	rows, kk, cols := 1, len(a), 1
	switch {
	case ta.Kind == ir.KMatrix && tb.Kind == ir.KMatrix:
		rows, kk, cols = ta.Rows, ta.Cols, tb.Cols
	case ta.Kind == ir.KMatrix:
		rows, kk, cols = ta.Rows, ta.Cols, 1
	case tb.Kind == ir.KMatrix:
		rows, kk, cols = 1, tb.Rows, tb.Cols
	}
	out := make([]lval, rows*cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			var acc lval
			for k := 0; k < kk; k++ {
				p := x.mulv(a[r*kk+k], b[k*cols+c])
				if acc == nil {
					acc = p
				} else {
					acc = x.addv(acc, p)
				}
			}
			out[r*cols+c] = acc
		}
	}
	return out
}

func (x *fx) mulv(a, b lval) lval { return x.bin(bMul, a, b) }
func (x *fx) addv(a, b lval) lval { return x.bin(bAdd, a, b) }
