package sema

import (
	"recursiveai.org/go/oneshader/layout"
)

var (
	tBool   = layout.Scalar(layout.Bool)
	tInt    = layout.Scalar(layout.Int)
	tUInt   = layout.Scalar(layout.UInt)
	tFloat  = layout.Scalar(layout.Float)
	tDouble = layout.Scalar(layout.Double)
	tLitInt = layout.Scalar(layout.LiteralInt)
	tLitFlt = layout.Scalar(layout.LiteralFloat)
	tVoid   = layout.Void()
	tErr    = layout.ErrorType()
)

func isErr(t layout.Type) bool { return t == nil || t.Kind() == layout.KindError }

// shapeKind classifies numeric shapes.
type shapeKind uint8

const (
	shNone shapeKind = iota
	shScalar
	shVector
	shMatrix
)

// shapeOf returns the shape of a scalar, vector or matrix type (enums count as their underlying scalar).
func shapeOf(t layout.Type) (k shapeKind, elem *layout.ScalarType, rows, cols int) {
	switch x := t.(type) {
	case *layout.ScalarType:
		return shScalar, x, 1, 1
	case *layout.EnumType:
		return shScalar, x.Underlying, 1, 1
	case *layout.VectorType:
		return shVector, x.Elem, x.Count, 1
	case *layout.MatrixType:
		return shMatrix, x.Elem, x.Rows, x.Cols
	}
	return shNone, nil, 0, 0
}

// withElem builds a type of the shape of t with a different element type.
func withElem(t layout.Type, e *layout.ScalarType) layout.Type {
	switch x := t.(type) {
	case *layout.VectorType:
		return layout.Vector(e, x.Count)
	case *layout.MatrixType:
		return layout.Matrix(e, x.Rows, x.Cols)
	}
	return e
}

// makeShape builds a scalar, vector or matrix of the given shape.
func makeShape(k shapeKind, e *layout.ScalarType, rows, cols int) layout.Type {
	switch k {
	case shVector:
		return layout.Vector(e, rows)
	case shMatrix:
		return layout.Matrix(e, rows, cols)
	}
	return e
}

func isNumericShape(t layout.Type) bool {
	k, _, _, _ := shapeOf(t)
	return k != shNone
}

// isIntegerLike reports whether t's element type is an integer (or bool when allowBool).
func isIntegerLike(t layout.Type, allowBool bool) bool {
	k, e, _, _ := shapeOf(t)
	if k == shNone {
		return false
	}
	return e.IsInteger() || (allowBool && e.ScalarKind() == layout.Bool)
}

func isFloatLike(t layout.Type) bool {
	k, e, _, _ := shapeOf(t)
	return k != shNone && e.IsFloat()
}

func isBoolLike(t layout.Type) bool {
	k, e, _, _ := shapeOf(t)
	return k != shNone && e.ScalarKind() == layout.Bool
}

// numComponents is the number of scalars in a scalar, vector or matrix, or 0 for other types.
func numComponents(t layout.Type) int {
	k, _, r, c := shapeOf(t)
	switch k {
	case shScalar:
		return 1
	case shVector:
		return r
	case shMatrix:
		return r * c
	}
	return 0
}

func floatRank(k layout.ScalarKind) int {
	switch k {
	case layout.BFloat16:
		return 1
	case layout.Min10Float:
		return 2
	case layout.Min16Float:
		return 3
	case layout.Half:
		return 4
	case layout.Float, layout.LiteralFloat:
		return 5
	case layout.Double:
		return 6
	}
	return 0
}

func intWidth(k layout.ScalarKind) int {
	switch k {
	case layout.Bool:
		return 1
	case layout.Min16Int, layout.Min16UInt, layout.Int16, layout.UInt16:
		return 16
	case layout.Int64, layout.UInt64:
		return 64
	}
	return 32
}

func isUnsignedKind(k layout.ScalarKind) bool {
	return k == layout.UInt || k == layout.UInt16 || k == layout.UInt64 || k == layout.Min16UInt
}

// commonScalar is the type both operands of an arithmetic operator are converted to.
func commonScalar(a, b *layout.ScalarType) *layout.ScalarType {
	ka, kb := a.ScalarKind(), b.ScalarKind()
	if ka == kb {
		if ka == layout.Bool {
			return tInt
		}
		return a
	}
	la, lb := a.IsLiteral(), b.IsLiteral()
	switch {
	case la && lb: // one int, one float literal
		return tLitFlt
	case la:
		if ka == layout.LiteralFloat && !b.IsFloat() {
			return tFloat
		}
		if kb == layout.Bool {
			return tInt
		}
		return b
	case lb:
		if kb == layout.LiteralFloat && !a.IsFloat() {
			return tFloat
		}
		if ka == layout.Bool {
			return tInt
		}
		return a
	}
	fa, fb := a.IsFloat(), b.IsFloat()
	switch {
	case fa && fb:
		if floatRank(ka) >= floatRank(kb) {
			return a
		}
		return b
	case fa:
		return a
	case fb:
		return b
	}
	// Two different integer (or bool) types.
	if ka == layout.Bool {
		return b
	}
	if kb == layout.Bool {
		return a
	}
	wa, wb := intWidth(ka), intWidth(kb)
	switch {
	case wa > wb:
		return a
	case wb > wa:
		return b
	}
	if isUnsignedKind(ka) {
		return a
	}
	return b
}

// scalarCost is the cost of converting scalar from to scalar to, or -1 when not allowed.
func scalarCost(from, to *layout.ScalarType) int {
	kf, kt := from.ScalarKind(), to.ScalarKind()
	if kf == kt {
		return 0
	}
	switch {
	case kf == layout.LiteralInt:
		switch {
		case to.IsInteger():
			if kt == layout.Int {
				return 0
			}
			return 1
		case to.IsFloat():
			return 3
		}
		return 5
	case kf == layout.LiteralFloat:
		switch {
		case kt == layout.Float:
			return 0
		case to.IsFloat():
			return 1
		case to.IsInteger():
			return 4
		}
		return 5
	}
	ff, ft := from.IsFloat(), to.IsFloat()
	switch {
	case ff && ft:
		if floatRank(kt) > floatRank(kf) {
			return 1
		}
		return 2
	case !ff && !ft:
		if kt == layout.Bool || kf == layout.Bool {
			return 5
		}
		return 2
	case ff && !ft:
		if kt == layout.Bool {
			return 5
		}
		return 4
	}
	return 3
}

// convCost reports how well a value of type from converts implicitly to type to: cost is lower for
// closer matches, trunc is set when components are dropped (a warning), and ok is false when there is
// no implicit conversion.
func convCost(from, to layout.Type) (cost int, trunc, ok bool) {
	if isErr(from) || isErr(to) {
		return 0, false, true
	}
	if layout.Equal(from, to) {
		return 0, false, true
	}
	kf, ef, rf, cf := shapeOf(from)
	kt, et, rt, ct := shapeOf(to)
	if _, isEnum := from.(*layout.EnumType); isEnum {
		if _, toEnum := to.(*layout.EnumType); toEnum {
			return 0, false, false
		}
	}
	if _, isEnum := to.(*layout.EnumType); isEnum {
		return 0, false, false
	}
	if kf != shNone && kt != shNone {
		sc := scalarCost(ef, et)
		switch {
		case kf == kt && rf == rt && cf == ct:
			return sc, false, true
		case kf == shScalar:
			return sc + 1, false, true // splat
		case kt == shScalar:
			return sc + 8, true, true // truncate to the first component
		case kf == shVector && kt == shVector:
			if rt < rf {
				return sc + 8, true, true
			}
			return 0, false, false
		case kf == shMatrix && kt == shMatrix:
			if rt <= rf && ct <= cf {
				return sc + 8, true, true
			}
			return 0, false, false
		case kf == shVector && kt == shMatrix && (rt == 1 || ct == 1) && rt*ct == rf:
			return sc + 1, false, true
		case kf == shMatrix && kt == shVector && (rf == 1 || cf == 1) && rf*cf == rt:
			return sc + 1, false, true
		case kf == shMatrix && kt == shVector && rf*cf >= rt:
			return sc + 8, true, true
		}
		return 0, false, false
	}
	switch f := from.(type) {
	case *layout.Struct:
		if t, isStruct := to.(*layout.Struct); isStruct {
			if isBaseOf(t, f) {
				return 1, false, true
			}
		}
	case *layout.ArrayType:
		if t, isArr := to.(*layout.ArrayType); isArr {
			if t.Length == 0 || t.Length == f.Length {
				c, _, ok := convCost(f.Elem, t.Elem)
				if ok && c == 0 {
					return 0, false, true
				}
				if ok {
					return c + 2, false, true
				}
			}
		}
	case *layout.ResourceType:
		if t, isRes := to.(*layout.ResourceType); isRes && f.Resource == layout.ConstantBuffer && t == nil {
			return 0, false, false
		}
	}
	return 0, false, false
}

// isBaseOf reports whether base is a (possibly indirect) base struct of derived.
func isBaseOf(base, derived *layout.Struct) bool {
	for s, n := structInfo(derived), 0; s != nil && n < 64; s, n = s.Base, n+1 {
		if s.Base != nil && s.Base.Type == base {
			return true
		}
	}
	return false
}

func structInfo(t layout.Type) *Struct {
	if s, ok := t.(*layout.Struct); ok {
		if si, ok := s.Info.(*Struct); ok {
			return si
		}
	}
	return nil
}

// castable reports whether an explicit cast from one type to another is allowed.
func castable(from, to layout.Type) bool {
	if isErr(from) || isErr(to) {
		return true
	}
	if layout.Equal(from, to) {
		return true
	}
	kf, _, rf, cf := shapeOf(from)
	kt, _, rt, ct := shapeOf(to)
	if kf != shNone && kt != shNone {
		switch {
		case kf == shScalar || kt == shScalar:
			return true
		case kf == kt && kf == shVector:
			return rt <= rf
		case kf == shMatrix && kt == shMatrix:
			return rt*ct <= rf*cf
		}
		return numComponents(to) <= numComponents(from)
	}
	if _, ok := to.(*layout.Struct); ok && kf == shScalar {
		return true
	}
	if c, _, ok := convCost(from, to); ok {
		_ = c
		return true
	}
	if at, ok := to.(*layout.ArrayType); ok && kf == shScalar && at != nil {
		return true
	}
	return false
}

// typeKey is a string that is equal for equal types; structs are told apart by identity.
func (c *checker) typeKey(t layout.Type) string {
	switch x := t.(type) {
	case *layout.Struct:
		return "S" + itoa(c.structID(x)) + x.Name
	case *layout.EnumType:
		return "E" + x.Name + itoa(c.enumID(x))
	case *layout.VectorType:
		return x.String()
	case *layout.ArrayType:
		return c.typeKey(x.Elem) + "[" + itoa(x.Length) + "]"
	case *layout.ResourceType:
		k := x.Resource.String() + "<"
		if x.Element != nil {
			k += c.typeKey(x.Element)
		}
		return k + "," + itoa(x.Samples) + ">"
	case *layout.PointerType:
		return "P" + x.Space.String() + c.typeKey(x.Pointee)
	}
	if t == nil {
		return "?"
	}
	return t.String()
}

func (c *checker) structID(s *layout.Struct) int {
	if id, ok := c.ids[s]; ok {
		return id
	}
	c.ids[s] = len(c.ids)
	return c.ids[s]
}

func (c *checker) enumID(e *layout.EnumType) int {
	if id, ok := c.ids[e]; ok {
		return id
	}
	c.ids[e] = len(c.ids)
	return c.ids[e]
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		b[i] = '-'
	}
	return string(b[i:])
}
