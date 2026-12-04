package lower

import (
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
	if t := ptr.Type(); t.Kind == ir.KPointer && t.Space == ir.SpaceFunction && t.Elem == want {
		return ptr, func() {}
	}
	tmp := fc.alloca(want, "adapt")
	fc.copyAgg(tmp, ptr)
	return tmp, func() { fc.copyAgg(ptr, tmp) }
}

// valueAs returns v as a value of type want when want is a base of v's struct type.
func (fc *fn) valueAs(v ir.Value, want *ir.Type) ir.Value {
	if v.Type() == want || want.Kind != ir.KStruct || v.Type().Kind != ir.KStruct {
		return v
	}
	src := fc.alloca(v.Type(), "adapt")
	fc.b.Store(src, v)
	dst := fc.alloca(want, "adapt")
	fc.copyAgg(dst, src)
	return fc.b.Load(dst)
}
