package lower

import (
	"math"

	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/layout"
)

func floatBits(t *ir.Type, f float64) uint64 {
	switch t.Width {
	case 64:
		return math.Float64bits(f)
	case 16:
		return uint64(f32to16(float32(f), t.BF16))
	}
	return uint64(math.Float32bits(float32(f)))
}

// f32to16 rounds to IEEE half (or bfloat16), to nearest even.
func f32to16(f float32, bf bool) uint16 {
	b := math.Float32bits(f)
	if bf {
		if f != f {
			return 0x7fc0
		}
		return uint16((b + 0x7fff + (b>>16)&1) >> 16)
	}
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
		half := uint16(man >> shift)
		rem := man & (1<<shift - 1)
		mid := uint32(1) << (shift - 1)
		if rem > mid || rem == mid && half&1 == 1 {
			half++
		}
		return sign | half
	}
	h := sign | uint16(exp-112)<<10 | uint16(man>>13)
	rem := man & 0x1fff
	if rem > 0x1000 || rem == 0x1000 && h&1 == 1 {
		h++
	}
	return h
}

// constOf makes a scalar constant of type t from a front-end constant.
func (l *lowerer) constOf(t *ir.Type, c *sema.ConstValue) *ir.Const {
	return l.m.ScalarConst(t, constBits(t, c))
}

// zero is the all-zero constant of t.
func (l *lowerer) zero(t *ir.Type) *ir.Const { return l.m.Null(t) }

// scalarConst makes a scalar constant of IR type t from an integer or float.
func (l *lowerer) scalarConst(t *ir.Type, i int64, f float64) *ir.Const {
	switch t.Kind {
	case ir.KFloat:
		return l.m.ScalarConst(t, floatBits(t, f))
	case ir.KBool:
		if i != 0 {
			return l.m.Bool(true)
		}
		return l.m.Bool(false)
	}
	return l.m.ScalarConst(t, uint64(i))
}

// constExpr builds the constant of an expression the front end folded, as type t (scalar, vector or matrix
// of one value splat), or nil when t cannot be built from it.
func (l *lowerer) splatConst(t *ir.Type, c *sema.ConstValue) *ir.Const {
	switch t.Kind {
	case ir.KBool, ir.KInt, ir.KFloat:
		return l.scalarConst(t, intOf(c), floatOf(c))
	case ir.KVector:
		e := l.splatConst(t.Elem, c)
		if e == nil {
			return nil
		}
		els := make([]*ir.Const, t.N)
		for i := range els {
			els[i] = e
		}
		return l.m.Composite(t, els...)
	}
	return nil
}

func intOf(c *sema.ConstValue) int64 {
	if c.Kind == layout.Float || c.Kind == layout.Double || c.Kind == layout.Half {
		return int64(c.Float)
	}
	return c.Int
}

func floatOf(c *sema.ConstValue) float64 {
	if c.Kind == layout.Float || c.Kind == layout.Double || c.Kind == layout.Half {
		return c.Float
	}
	return float64(c.Int)
}
