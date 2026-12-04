package msl

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/ir"
)

// halfToFloat32 widens IEEE binary16 bits.
func halfToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1f
	man := uint32(h) & 0x3ff
	switch {
	case exp == 0 && man == 0:
		return math.Float32frombits(sign)
	case exp == 0:
		// subnormal: normalise
		e := uint32(127 - 15 + 1)
		for man&0x400 == 0 {
			man <<= 1
			e--
		}
		man &= 0x3ff
		return math.Float32frombits(sign | e<<23 | man<<13)
	case exp == 0x1f:
		return math.Float32frombits(sign | 0xff<<23 | man<<13)
	}
	return math.Float32frombits(sign | (exp+127-15)<<23 | man<<13)
}

func fmtFloat32(v float32) string {
	s := strconv.FormatFloat(float64(v), 'g', -1, 32)
	if !strings.ContainsAny(s, ".eE") {
		s += ".0"
	}
	s += "f"
	if s[0] == '-' {
		return "(" + s + ")"
	}
	return s
}

func (u *unit) floatLit(t *ir.Type, bits uint64) string {
	switch t.Width {
	case 32:
		f := math.Float32frombits(uint32(bits))
		if f != f || math.IsInf(float64(f), 0) {
			return "as_type<float>(" + strconv.FormatUint(uint64(uint32(bits)), 10) + "u)"
		}
		return fmtFloat32(f)
	case 16:
		if t.BF16 {
			u.bf16 = true
			f := math.Float32frombits(uint32(bits) << 16)
			if f != f || math.IsInf(float64(f), 0) {
				return "as_type<bfloat>(ushort(" + strconv.FormatUint(bits&0xffff, 10) + "))"
			}
			return "bfloat(" + fmtFloat32(f) + ")"
		}
		f := halfToFloat32(uint16(bits))
		if f != f || math.IsInf(float64(f), 0) {
			return "as_type<half>(ushort(" + strconv.FormatUint(bits&0xffff, 10) + "))"
		}
		return "half(" + fmtFloat32(f) + ")"
	}
	u.unsupported(u.curPos, "double is not available in Metal; use float")
	return "0.0f"
}

// zero is the all-zero value of t.
func (u *unit) zero(t *ir.Type) string {
	switch t.Kind {
	case ir.KBool, ir.KInt, ir.KFloat:
		return u.scalarLit(t, 0)
	case ir.KVector:
		return u.vt(t) + "(" + u.scalarLit(t.Elem, 0) + ")"
	case ir.KMatrix:
		return u.vt(t) + "(" + u.scalarLit(t.Elem, 0) + ")"
	}
	return u.vt(t) + "{}"
}

// constant writes a constant as an MSL expression.
func (u *unit) constant(c *ir.Const) string {
	switch c.Kind {
	case ir.ConstScalar:
		return u.scalarLit(c.Ty, c.Bits)
	case ir.ConstNull, ir.ConstUndef:
		if c.Ty.Kind == ir.KCoop {
			// A cooperative matrix has no literal; a helper builds the zero matrix.
			tn := u.vt(c.Ty)
			name := "coopZero_" + tn
			if !u.helperSet[name] {
				u.helperSet[name] = true
				n := c.Ty.Rows / 8 * (c.Ty.Cols / 8)
				fmt.Fprintf(&u.helpers, "%s %s()\n{\n    %s r;\n    for (uint i = 0; i < %d; i++) r.t[i] = make_filled_simdgroup_matrix<%s, 8, 8>(%s);\n    return r;\n}\n\n",
					tn, name, tn, n, u.scalarName(c.Ty.Elem), u.scalarLit(c.Ty.Elem, 0))
			}
			return name + "()"
		}
		return u.zero(c.Ty)
	}
	if degenerate(c.Ty) && c.Ty.Rows == 1 && len(c.Elems) == 1 {
		return u.constant(c.Elems[0])
	}
	parts := make([]string, len(c.Elems))
	for i, e := range c.Elems {
		parts[i] = u.constant(e)
	}
	switch c.Ty.Kind {
	case ir.KVector, ir.KMatrix:
		return u.vt(c.Ty) + "(" + strings.Join(parts, ", ") + ")"
	}
	return u.vt(c.Ty) + "{" + strings.Join(parts, ", ") + "}"
}
