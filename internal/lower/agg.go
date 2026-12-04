package lower

import (
	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/ir"
)

// maxUnrolled bounds how many array elements copyAgg copies one by one.
const maxUnrolled = 256

// samePlain reports whether two pointer-free types are the same once explicit layout is ignored.
func samePlain(a, b *ir.Type) bool {
	if a == b {
		return true
	}
	if a == nil || b == nil {
		return false
	}
	pa, pb := a.Plain(), b.Plain()
	return pa != nil && pa == pb
}

// copyAgg copies the value dst points to from the value src points to, member by member, converting bool and
// integer scalars where one side is stored as an integer (buffers) and the other as a bool. A struct copies the
// members both sides have, so a derived struct can be copied to and from its base.
func (fc *fn) copyAgg(dst, src ir.Value) {
	dt, st := dst.Type().Elem, src.Type().Elem
	if samePlain(dt, st) {
		fc.b.Store(dst, fc.b.Load(src))
		return
	}
	switch {
	case dt.Kind == ir.KStruct && st.Kind == ir.KStruct && baseDepth(st, dt) > 0:
		fc.copyAgg(dst, fc.upPtr(src, dt))
	case dt.Kind == ir.KStruct && st.Kind == ir.KStruct && baseDepth(dt, st) > 0:
		fc.copyAgg(fc.upPtr(dst, st), src)
	case dt.Kind == ir.KStruct && st.Kind == ir.KStruct:
		n := len(dt.Fields)
		if len(st.Fields) < n {
			n = len(st.Fields)
		}
		for i := 0; i < n; i++ {
			fc.copyAgg(fc.b.Chain(dst, fc.m().Int(int32(i))), fc.b.Chain(src, fc.m().Int(int32(i))))
		}
	case dt.Kind == ir.KArray && st.Kind == ir.KArray:
		n := dt.N
		if st.N < n {
			n = st.N
		}
		if n > maxUnrolled {
			fc.l.refuse(fc.b.Pos, "an array of %d elements of a type stored differently in memory cannot be copied as a whole; copy it element by element", n)
			return
		}
		for i := 0; i < n; i++ {
			fc.copyAgg(fc.b.Chain(dst, fc.m().Int(int32(i))), fc.b.Chain(src, fc.m().Int(int32(i))))
		}
	default:
		v := fc.b.Load(src)
		if v.Type() != dt {
			v = fc.b.Convert(dt, v)
		}
		fc.b.Store(dst, v)
	}
}

// ptrFor returns a pointer to a function-space copy of the value ptr points to, typed want, and the function
// that copies the copy back. When ptr already points to want it is returned as it is.
func (fc *fn) ptrFor(ptr ir.Value, want *ir.Type) (ir.Value, func()) {
	ptr = fc.upPtr(ptr, want)
	if t := ptr.Type(); t.Kind == ir.KPointer && t.Space == ir.SpaceFunction && t.Elem == want {
		return ptr, func() {}
	}
	tmp := fc.alloca(want, "adapt")
	fc.copyAgg(tmp, ptr)
	return tmp, func() { fc.copyAgg(ptr, tmp) }
}

// valueAs returns v as a value of type want when want is a base of v's struct type.
func (fc *fn) valueAs(v ir.Value, want *ir.Type) ir.Value {
	v = fc.upValue(v, want)
	if v.Type() == want || want.Kind != ir.KStruct || v.Type().Kind != ir.KStruct {
		return v
	}
	src := fc.alloca(v.Type(), "adapt")
	fc.b.Store(src, v)
	dst := fc.alloca(want, "adapt")
	fc.copyAgg(dst, src)
	return fc.b.Load(dst)
}

// isBaseMember reports whether a struct's first member is the base struct of an inheriting struct.
func isBaseMember(t *ir.Type) bool {
	return t.Kind == ir.KStruct && len(t.Fields) > 0 && t.Fields[0].Name == ""
}

// baseDepth returns how many base members lead from the struct type t to want, or -1 when want is not a base of t.
func baseDepth(t, want *ir.Type) int {
	for n := 0; n < 64; n++ {
		if samePlain(t, want) {
			return n
		}
		if !isBaseMember(t) {
			return -1
		}
		t = t.Fields[0].Type
	}
	return -1
}

// upPtr narrows a pointer to a derived struct to its base struct want (the base is member 0, so this is a
// chain, not a copy). Any other pointer is returned as it is.
func (fc *fn) upPtr(ptr ir.Value, want *ir.Type) ir.Value {
	t := ptr.Type()
	if t.Kind != ir.KPointer {
		return ptr
	}
	n := baseDepth(t.Elem, want)
	for ; n > 0; n-- {
		ptr = fc.b.Chain(ptr, fc.m().Int(0))
	}
	return ptr
}

// upValue narrows a derived struct value to its base struct want.
func (fc *fn) upValue(v ir.Value, want *ir.Type) ir.Value {
	n := baseDepth(v.Type(), want)
	for ; n > 0; n-- {
		v = fc.b.Extract(v, 0)
	}
	return v
}

// fieldPtr returns a pointer to field v of the struct ptr points to, reaching through base members.
func (fc *fn) fieldPtr(ptr ir.Value, v *sema.Var) ir.Value {
	if v.Owner != nil {
		ptr = fc.upPtr(ptr, fc.l.irType(v.Owner.Type))
	}
	slot, _ := fc.l.slotRef(v)
	return fc.b.Chain(ptr, fc.m().Int(int32(slot)))
}

// fieldValue extracts field v from a struct value, reaching through base members.
func (fc *fn) fieldValue(base ir.Value, v *sema.Var) ir.Value {
	if v.Owner != nil {
		base = fc.upValue(base, fc.l.irType(v.Owner.Type))
	}
	slot, bf := fc.l.slotRef(v)
	if bf != nil {
		return fc.bitRead(fc.b.Extract(base, int64(slot)), bf)
	}
	return fc.b.Extract(base, int64(slot))
}
