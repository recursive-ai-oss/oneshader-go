package shader

import "math"

// Float16 is the raw bits of an IEEE 754 binary16 (half-precision) value, the Go type of a generated `half`
// member. Float16From and Float32 convert to and from float32.
type Float16 uint16

// Float16From returns x rounded to the nearest half-precision value, ties to even (IEEE 754-2019 4.3.1).
// Magnitudes above 65504 after rounding become infinity, magnitudes below the smallest subnormal become zero
// of the same sign, and every NaN becomes a quiet NaN that keeps the top payload bits.
func Float16From(x float32) Float16 {
	b := math.Float32bits(x)
	sign := uint16(b>>16) & 0x8000
	exp := int(b>>23) & 0xff
	man := b & 0x7fffff
	switch {
	case exp == 0xff:
		if man == 0 {
			return Float16(sign | 0x7c00)
		}
		return Float16(sign | 0x7e00 | uint16(man>>13))
	case exp == 0 && man == 0:
		return Float16(sign)
	}
	e := exp - 127 + 15 // the half exponent field before rounding
	if e >= 0x1f {
		return Float16(sign | 0x7c00)
	}
	if e <= 0 {
		// Subnormal half: shift the significand, with its implicit bit, right by 14-e places.
		if e < -10 {
			return Float16(sign)
		}
		man |= 0x800000
		shift := uint(14 - e)
		h := man >> shift
		rem := man & (1<<shift - 1)
		half := uint32(1) << (shift - 1)
		if rem > half || rem == half && h&1 == 1 {
			h++
		}
		return Float16(sign | uint16(h))
	}
	h := uint32(e)<<10 | man>>13
	rem := man & 0x1fff
	if rem > 0x1000 || rem == 0x1000 && h&1 == 1 {
		h++ // a carry out of the significand correctly bumps the exponent, up to infinity
	}
	return Float16(sign | uint16(h))
}

// Float32 returns the value exactly: every half-precision value is a float32.
func (h Float16) Float32() float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1f
	man := uint32(h & 0x3ff)
	switch {
	case exp == 0x1f:
		return math.Float32frombits(sign | 0x7f800000 | man<<13)
	case exp == 0:
		if man == 0 {
			return math.Float32frombits(sign)
		}
		// Subnormal: normalise the significand.
		e := uint32(127 - 15 + 1)
		for man&0x400 == 0 {
			man <<= 1
			e--
		}
		return math.Float32frombits(sign | e<<23 | (man&0x3ff)<<13)
	}
	return math.Float32frombits(sign | (exp+127-15)<<23 | man<<13)
}
