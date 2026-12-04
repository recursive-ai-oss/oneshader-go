package lower

import (
	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/layout"
)

// Bit-fields live in storage units (layout.Struct.Slots): the IR struct has one member per unit, and a bit-field
// is read and written through shifts and masks on its unit, the way DXC does. Reads sign-extend signed fields,
// writes drop the bits above the width.

// slotRef finds where field v of a struct lives: the member index in the IR struct and, for a bit-field, its
// place in the unit.
func (l *lowerer) slotRef(v *sema.Var) (int, *layout.BitField) {
	if v.Owner == nil {
		return v.Index, nil
	}
	st := v.Owner.Type
	if st == nil || !st.HasBitFields() {
		return v.Index, nil
	}
	if l.slotCache == nil {
		l.slotCache = map[*sema.Var]slotRefVal{}
	}
	if r, ok := l.slotCache[v]; ok {
		return r.slot, r.bf
	}
	slot, bf := st.SlotOf(v.Index)
	l.slotCache[v] = slotRefVal{slot, bf}
	return slot, bf
}

type slotRefVal struct {
	slot int
	bf   *layout.BitField
}

// bitMask is the constant with the low width bits of t set.
func (fc *fn) bitConst(t *ir.Type, v uint64) ir.Value { return fc.m().ScalarConst(t, v) }

func lowBits(width int) uint64 {
	if width >= 64 {
		return ^uint64(0)
	}
	return 1<<uint(width) - 1
}

// bitRead extracts a bit-field from its unit value u.
func (fc *fn) bitRead(u ir.Value, bf *layout.BitField) ir.Value {
	t := u.Type()
	bits := t.Width
	shift := func(op ir.Op, v ir.Value, n int) ir.Value {
		if n == 0 {
			return v
		}
		return fc.b.Bin(op, v, fc.bitConst(t, uint64(n)))
	}
	if t.Signed {
		// Move the field to the top of the unit and shift it back arithmetically: this sign-extends it.
		return shift(ir.OpShr, shift(ir.OpShl, u, bits-bf.Shift-bf.Width), bits-bf.Width)
	}
	v := shift(ir.OpShr, u, bf.Shift)
	if bf.Width < bits {
		v = fc.b.Bin(ir.OpAnd, v, fc.bitConst(t, lowBits(bf.Width)))
	}
	return v
}

// bitWrite returns unit u with the bit-field replaced by the low bits of v.
func (fc *fn) bitWrite(u, v ir.Value, bf *layout.BitField) ir.Value {
	t := u.Type()
	if v.Type() != t {
		v = fc.b.Convert(t, v)
	}
	if bf.Width >= t.Width {
		return v
	}
	mask := lowBits(bf.Width) << uint(bf.Shift)
	if bf.Shift > 0 {
		v = fc.b.Bin(ir.OpShl, v, fc.bitConst(t, uint64(bf.Shift)))
	}
	v = fc.b.Bin(ir.OpAnd, v, fc.bitConst(t, mask))
	keep := fc.b.Bin(ir.OpAnd, u, fc.bitConst(t, ^mask))
	return fc.b.Bin(ir.OpOr, keep, v)
}

// packUnit builds the unit value of the bit-fields bits from their values, one per bit-field, in order.
func (fc *fn) packUnit(t *ir.Type, bits []layout.BitField, vals []ir.Value) ir.Value {
	var u ir.Value = fc.l.zero(t)
	for i := range bits {
		u = fc.bitWrite(u, vals[i], &bits[i])
	}
	return u
}

// structParts evaluates every stored member of struct st: val gives the value of field i, and the bit-fields of a
// unit are packed into one value.
func (fc *fn) structParts(st *layout.Struct, val func(i int) ir.Value) []ir.Value {
	if !st.HasBitFields() {
		parts := make([]ir.Value, len(st.Fields))
		for i := range parts {
			parts[i] = val(i)
		}
		return parts
	}
	var parts []ir.Value
	for _, s := range st.Slots() {
		if s.Bits == nil {
			parts = append(parts, val(s.Field))
			continue
		}
		vals := make([]ir.Value, len(s.Bits))
		for k, b := range s.Bits {
			vals[k] = val(b.Field)
		}
		parts = append(parts, fc.packUnit(fc.it(st.Fields[s.Field].Type), s.Bits, vals))
	}
	return parts
}
