package wgsl

import (
	"math"
	"strconv"
	"strings"
)

// shortest returns the shortest decimal digits that read back as the same float of the given bit size,
// with the decimal exponent of the first digit (value = d.ddd × 10^exp). x must be finite and positive.
func shortest(x float64, bits int) (digits string, exp int) {
	s := strconv.FormatFloat(x, 'e', -1, bits) // d.ddde±xx
	mant, e, _ := strings.Cut(s, "e")
	exp, _ = strconv.Atoi(e)
	digits = strings.Replace(mant, ".", "", 1)
	return digits, exp
}

// decimalLiteral writes digits×10^exp as a WGSL decimal float without a suffix. Values from 1e-5 up to
// 1e15 are written positionally with at least one fractional digit; the rest use an exponent with no
// plus sign or leading zeros, which every WGSL front end reads.
func decimalLiteral(digits string, exp int) string {
	if digits == "0" {
		return "0.0"
	}
	if exp >= -5 && exp < 15 {
		if exp >= 0 {
			if len(digits) <= exp+1 {
				return digits + strings.Repeat("0", exp+1-len(digits)) + ".0"
			}
			return digits[:exp+1] + "." + digits[exp+1:]
		}
		return "0." + strings.Repeat("0", -exp-1) + digits
	}
	m := digits[:1]
	if len(digits) > 1 {
		m += "." + digits[1:]
	}
	return m + "E" + strconv.Itoa(exp)
}

// fltMax is the exact decimal expansion of the largest finite f32. Its shortest round-trip text
// (3.4028235E+38) is above the maximum as a real number, which WGSL rejects.
const fltMax = "3.4028234663852885981170418348451692544e38"

// f32Literal returns the text of the f32 with the given bits and whether it needs a private bit
// constant: a NaN, an infinity or a negative zero cannot be written as a WGSL float literal (and a
// browser may fold a written -0.0 to +0.0), so they are bitcast from a u32.
func f32Literal(b uint32) (text string, special bool) {
	switch {
	case b&0x7fffffff > 0x7f800000, b&0x7fffffff == 0x7f800000, b == 0x80000000:
		return "", true
	}
	neg := b>>31 != 0
	x := float64(math.Float32frombits(b &^ 0x80000000))
	var s string
	if b&0x7fffffff == 0x7f7fffff {
		s = fltMax
	} else {
		d, e := shortest(x, 32)
		s = decimalLiteral(d, e)
	}
	if neg {
		s = "-" + s
	}
	return s + "f", false
}

// f16ToF32 widens IEEE half-precision bits.
func f16ToF32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1f
	frac := uint32(h) & 0x3ff
	switch {
	case exp == 0 && frac == 0:
		return math.Float32frombits(sign)
	case exp == 0: // subnormal: normalise
		e := uint32(127 - 15 + 1)
		for frac&0x400 == 0 {
			frac <<= 1
			e--
		}
		frac &= 0x3ff
		return math.Float32frombits(sign | e<<23 | frac<<13)
	case exp == 0x1f:
		return math.Float32frombits(sign | 0xff<<23 | frac<<13)
	}
	return math.Float32frombits(sign | (exp+127-15)<<23 | frac<<13)
}

// f16Literal returns the text of a half-precision constant; special values (NaN, infinities, negative
// zero) are reported like f32Literal does, with the f32 bits that widen to them.
func f16Literal(h uint16) (text string, special bool, f32bits uint32) {
	w := math.Float32bits(f16ToF32(h))
	if h&0x7fff >= 0x7c00 || h == 0x8000 {
		return "", true, w
	}
	neg := h>>15 != 0
	x := float64(f16ToF32(h & 0x7fff))
	d, e := shortest(x, 32)
	s := decimalLiteral(d, e)
	if neg {
		s = "-" + s
	}
	return s + "h", false, w
}
