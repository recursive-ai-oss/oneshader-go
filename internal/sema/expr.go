package sema

import (
	"math"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

// fnCtx is the state of checking one function body, or one global initializer or declaration.
type fnCtx struct {
	c    *checker
	fn   *Func
	body *Body
	sc   *scope
	ret  layout.Type
	// loops and switches count enclosing loops and switches for break and continue.
	loops, switches int
	this            *Struct
}

func (c *checker) newCtx(sc *scope, body *Body) *fnCtx {
	return &fnCtx{c: c, sc: sc, body: body, ret: tVoid}
}

func (c *checker) initCtx(sc *scope) *fnCtx { return c.newCtx(sc, c.initBody) }

// operand is the result of checking an expression.
type operand struct {
	t layout.Type
	// lv: the expression names storage that can be assigned to.
	lv bool
	// cv is the compile-time value; Spec marks one that depends on a specialization constant.
	cv *ConstValue
	// heap: the expression is an element of a descriptor heap, which becomes a resource where it is used
	// as one.
	heap bool
	// repeat: a swizzle with a repeated component, which cannot be assigned to.
	repeat bool
}

func (o operand) bad() bool { return isErr(o.t) }

func errOp() operand { return operand{t: tErr} }

func (fc *fnCtx) expr(e syntax.Expr) operand {
	if e == nil {
		return errOp()
	}
	op := fc.expr1(e)
	if op.t == nil {
		op.t = tErr
	}
	fc.body.Types[e] = op.t
	if op.cv != nil {
		fc.body.Consts[e] = op.cv
	}
	return op
}

func (fc *fnCtx) expr1(e syntax.Expr) operand {
	c := fc.c
	switch x := e.(type) {
	case *syntax.LiteralExpr:
		return fc.literal(x)
	case *syntax.NameExpr:
		return fc.nameExpr(x)
	case *syntax.ParenExpr:
		return fc.expr(x.X)
	case *syntax.UnaryExpr:
		return fc.unary(x)
	case *syntax.BinaryExpr:
		return fc.binary(x)
	case *syntax.AssignExpr:
		return fc.assign(x)
	case *syntax.CondExpr:
		return fc.cond(x)
	case *syntax.CommaExpr:
		fc.expr(x.L)
		r := fc.expr(x.R)
		r.lv, r.cv = false, nil
		return r
	case *syntax.CastExpr:
		t := c.resolveTypeExpr(fc.sc, x.Type, fc.body)
		v := fc.expr(x.X)
		if v.bad() || isErr(t) {
			return operand{t: t}
		}
		if v.heap {
			fc.body.Conv[x.X] = t
			return operand{t: t}
		}
		if !castable(v.t, t) {
			c.errorf(diag.CodeTypeMismatch, x.Span(), "cannot cast '%s' to '%s'", v.t.String(), t.String())
			return operand{t: t}
		}
		return operand{t: t, cv: foldCast(v.cv, t)}
	case *syntax.ConstructExpr:
		return fc.construct(x)
	case *syntax.CallExpr:
		return fc.call(x)
	case *syntax.IndexExpr:
		return fc.index(x)
	case *syntax.MemberExpr:
		return fc.member(x)
	case *syntax.SizeofExpr:
		return fc.sizeof(x)
	case *syntax.InitListExpr:
		for _, el := range x.Elems {
			fc.expr(el)
		}
		c.errorf(diag.CodeTypeMismatch, x.Span(), "an initializer list can only initialize a variable; write a constructor call such as float4(...) or declare a variable")
		return errOp()
	case *syntax.ThisExpr:
		if fc.this == nil {
			c.errorf(diag.CodeUndeclared, x.Span(), "'this' can only be used inside a struct method")
			return errOp()
		}
		return operand{t: fc.this.Type, lv: true}
	}
	return errOp() // BadExpr: the parser already reported it
}

func (fc *fnCtx) literal(x *syntax.LiteralExpr) operand {
	switch x.Kind {
	case syntax.LiteralBool:
		v := &ConstValue{Kind: layout.Bool}
		if x.Text == "true" {
			v.Int = 1
		}
		return operand{t: tBool, cv: v}
	case syntax.LiteralInt:
		cv := &ConstValue{Kind: layout.Int, Int: int64(x.Uint)}
		switch x.Suffix {
		case "u":
			return operand{t: tUInt, cv: cv}
		case "l", "ll":
			return operand{t: layout.Scalar(layout.Int64), cv: cv}
		case "ul", "lu", "ull", "llu":
			return operand{t: layout.Scalar(layout.UInt64), cv: cv}
		}
		return operand{t: tLitInt, cv: cv}
	case syntax.LiteralFloat:
		cv := &ConstValue{Kind: layout.Float, Float: x.Float}
		switch x.Suffix {
		case "f":
			return operand{t: tFloat, cv: cv}
		case "h":
			return operand{t: layout.Scalar(layout.Half), cv: cv}
		case "l":
			return operand{t: tDouble, cv: cv}
		}
		return operand{t: tLitFlt, cv: cv}
	case syntax.LiteralChar:
		return operand{t: tInt, cv: &ConstValue{Kind: layout.Int, Int: int64(firstByte(x.Text))}}
	}
	return errOp() // strings are only meaningful to printf-like intrinsics
}

func firstByte(s string) byte {
	if s == "" {
		return 0
	}
	return s[0]
}

// ---- names ----

func (fc *fnCtx) nameExpr(x *syntax.NameExpr) operand {
	c := fc.c
	q := x.Name
	if len(q.Parts) == 0 {
		return errOp()
	}
	var sym any
	if len(q.Parts) == 1 && !q.Global {
		n := q.Parts[0].Text
		sym = fc.sc.lookup(n)
		if sym == nil {
			switch n {
			case "ResourceDescriptorHeap":
				return operand{t: &layout.DescriptorHeapType{}}
			case "SamplerDescriptorHeap":
				return operand{t: &layout.DescriptorHeapType{Samplers: true}}
			}
			fc.undeclaredName(q.Parts[0], false)
			return errOp()
		}
	} else {
		// A qualified name may start with a type that has template arguments ("Box<float>::K") or a
		// typedef; resolve the prefix scope through lookupQualified for the plain case.
		sym = c.lookupQualified(fc.sc, q, false)
		if sym == nil {
			if v := fc.qualifiedBuiltin(q); v != nil {
				return *v
			}
			c.errorf(diag.CodeUndeclared, x.Span(), "'%s' is not declared", q.String())
			return errOp()
		}
	}
	switch s := sym.(type) {
	case *Var:
		return fc.varOperand(x, s)
	case *FuncSet:
		c.errorf(diag.CodeUndeclared, x.Span(), "'%s' is a function; call it with arguments, for example %s(...)", q.String(), q.String())
		return errOp()
	case *TypeSym:
		c.errorf(diag.CodeUndeclared, x.Span(), "'%s' is a type, not a value", q.String())
		return errOp()
	case *Namespace:
		c.errorf(diag.CodeUndeclared, x.Span(), "'%s' is a namespace, not a value", q.String())
		return errOp()
	}
	return errOp()
}

// qualifiedBuiltin handles names such as MatrixUse::A and MatrixLayout::RowMajor.
func (fc *fnCtx) qualifiedBuiltin(q syntax.QualifiedName) *operand {
	if len(q.Parts) == 2 {
		switch q.Parts[0].Text {
		case "MatrixLayout":
			switch q.Parts[1].Text {
			case "RowMajor":
				return &operand{t: tInt, cv: &ConstValue{Kind: layout.Int, Int: 0}}
			case "ColumnMajor":
				return &operand{t: tInt, cv: &ConstValue{Kind: layout.Int, Int: 1}}
			}
		case "MatrixUse":
			switch q.Parts[1].Text {
			case "A", "B", "Accumulator":
				return &operand{t: tInt, cv: &ConstValue{Kind: layout.Int}}
			}
		}
	}
	return nil
}

func (fc *fnCtx) varOperand(x syntax.Node, v *Var) operand {
	fc.body.Refs[x] = v
	fc.c.noteUse(fc.fn, v)
	op := operand{t: v.Type, lv: true}
	if v.Mods&syntax.ModConst != 0 && v.Kind != VarSpecConst || v.Kind == VarEnumerator || v.Kind == VarSpecConst {
		op.lv = false
	}
	if v.Kind == VarParam && v.Mods&syntax.ModConst != 0 {
		op.lv = false
	}
	if v.Const != nil {
		cv := *v.Const
		op.cv = &cv
		if v.Kind == VarSpecConst {
			op.cv.Spec = true
		}
	}
	return op
}

// noteUse records that fn reads or writes a global, for binding and push-constant checks.
func (c *checker) noteUse(fn *Func, v *Var) {
	if fn == nil {
		return
	}
	switch v.Kind {
	case VarResource, VarGlobal, VarCBufferItem:
		c.usedGlobals[fn] = append(c.usedGlobals[fn], v)
	}
}

func (fc *fnCtx) undeclaredName(id syntax.Ident, isCall bool) {
	var cand []string
	for _, n := range fc.sc.visibleNames() {
		switch fc.sc.lookup(n).(type) {
		case *Var:
			if !isCall {
				cand = append(cand, n)
			}
		case *FuncSet:
			if isCall {
				cand = append(cand, n)
			}
		}
	}
	if isCall {
		cand = append(cand, intrinsicNames()...)
	}
	kind := "'"
	msg := kind + id.Text + "' is not declared; declare it before this use"
	if isCall {
		msg = "function '" + id.Text + "' is not declared; declare it before this call or check the spelling"
	}
	if s := suggest(id.Text, cand); s != "" {
		msg = "'" + id.Text + "' is not declared. Did you mean '" + s + "'?"
	}
	fc.c.errorf(diag.CodeUndeclared, id.Span, "%s", msg)
}

// ---- conversions ----

// convertTo checks that the value of e (already checked as op) converts implicitly to target, records
// the conversion, and reports a mismatch or a truncation warning.
func (fc *fnCtx) convertTo(e syntax.Expr, op operand, target layout.Type) bool {
	c := fc.c
	if op.heap && !isErr(target) {
		switch target.(type) {
		case *layout.ResourceType, *layout.SamplerType:
			fc.body.Conv[e] = target
			return true
		}
		c.errorf(diag.CodeBadDescriptorHeap, e.Span(), "a descriptor heap element must be assigned to a texture, buffer or sampler variable, for example Texture2D t = ResourceDescriptorHeap[i];")
		return false
	}
	if op.bad() || isErr(target) {
		return true
	}
	if _, ok := op.t.(*layout.DescriptorHeapType); ok {
		c.errorf(diag.CodeBadDescriptorHeap, e.Span(), "a descriptor heap cannot be used as a value; index it and assign the element to a resource variable, for example Texture2D t = ResourceDescriptorHeap[i];")
		return false
	}
	if op.heap {
		switch target.(type) {
		case *layout.ResourceType, *layout.SamplerType:
			fc.body.Conv[e] = target
			return true
		}
		c.errorf(diag.CodeBadDescriptorHeap, e.Span(), "a descriptor heap element must be assigned to a texture, buffer or sampler variable, for example Texture2D t = ResourceDescriptorHeap[i];")
		return false
	}
	_, trunc, ok := convCost(op.t, target)
	if !ok {
		c.errorf(diag.CodeTypeMismatch, e.Span(), "cannot convert '%s' to '%s'", op.t.String(), target.String())
		return false
	}
	if trunc {
		c.warnf(diag.CodeImplicitTruncation, e.Span(), "implicit truncation of '%s' to '%s' drops components; cast explicitly, for example (%s)value, if that is intended", op.t.String(), target.String(), target.String())
	}
	if !layout.Equal(op.t, target) {
		fc.body.Conv[e] = target
	}
	return true
}

// initializer checks an initializer for a variable of type target; v, when not nil, receives the
// constant value of a constant initializer.
func (fc *fnCtx) initializer(e syntax.Expr, target layout.Type, v *Var) {
	if il, ok := e.(*syntax.InitListExpr); ok {
		fc.initList(il, target)
		fc.body.Types[e] = target
		return
	}
	op := fc.expr(e)
	if !fc.convertTo(e, op, target) {
		return
	}
	if v != nil && op.cv != nil && v.Mods&syntax.ModConst != 0 && !isErr(target) {
		if s, ok := target.(*layout.ScalarType); ok {
			if cv := foldCast(op.cv, s); cv != nil && !cv.Spec {
				v.Const = cv
			}
		} else if en, ok := target.(*layout.EnumType); ok {
			if cv := foldCast(op.cv, en.Underlying); cv != nil && !cv.Spec {
				v.Const = cv
			}
		}
	}
	if v != nil && op.cv != nil && op.cv.Spec && v.Mods&syntax.ModConst != 0 {
		if s, ok := target.(*layout.ScalarType); ok {
			cv := foldCast(op.cv, s)
			if cv != nil {
				v.Const = cv
			}
		}
	}
}

// leaves counts the scalars an aggregate needs.
func leaves(t layout.Type, depth int) int {
	if depth > 64 {
		return 1
	}
	switch x := t.(type) {
	case *layout.ScalarType, *layout.EnumType:
		return 1
	case *layout.VectorType:
		return x.Count
	case *layout.MatrixType:
		return x.Rows * x.Cols
	case *layout.ArrayType:
		n := x.Length
		if n == 0 {
			n = 1
		}
		return n * leaves(x.Elem, depth+1)
	case *layout.Struct:
		n := 0
		for i := range x.Fields {
			n += leaves(x.Fields[i].Type, depth+1)
		}
		return n
	}
	return 1
}

// initList checks "{ a, b, ... }" against target. Each element either matches the aggregate's element in
// position, or the scalars are consumed in order (HLSL allows both).
func (fc *fnCtx) initList(il *syntax.InitListExpr, target layout.Type) {
	c := fc.c
	if isErr(target) {
		for _, el := range il.Elems {
			if sub, ok := el.(*syntax.InitListExpr); ok {
				fc.initList(sub, tErr)
			} else {
				fc.expr(el)
			}
		}
		return
	}
	children := func() []layout.Type {
		switch x := target.(type) {
		case *layout.VectorType:
			out := make([]layout.Type, x.Count)
			for i := range out {
				out[i] = x.Elem
			}
			return out
		case *layout.MatrixType:
			out := make([]layout.Type, x.Rows)
			for i := range out {
				out[i] = layout.Vector(x.Elem, x.Cols)
			}
			return out
		case *layout.ArrayType:
			n := x.Length
			if n == 0 || n > len(il.Elems) {
				n = len(il.Elems)
			}
			out := make([]layout.Type, n)
			for i := range out {
				out[i] = x.Elem
			}
			return out
		case *layout.Struct:
			out := make([]layout.Type, len(x.Fields))
			for i := range out {
				out[i] = x.Fields[i].Type
			}
			return out
		case *layout.ScalarType, *layout.EnumType:
			return []layout.Type{target}
		}
		return nil
	}()
	if children == nil {
		for _, el := range il.Elems {
			fc.expr(el)
		}
		c.errorf(diag.CodeTypeMismatch, il.Span(), "cannot initialize '%s' with an initializer list", target.String())
		return
	}
	// Positional when every element is a brace list or the count matches the children.
	if len(il.Elems) == len(children) {
		for i, el := range il.Elems {
			if sub, isList := el.(*syntax.InitListExpr); isList {
				fc.initList(sub, children[i])
				fc.body.Types[el] = children[i]
				continue
			}
			op := fc.expr(el)
			fc.convertToMaybeFlat(el, op, children[i])
		}
		return
	}
	// Scalar consumption: count the components given against the components needed.
	have := 0
	for _, el := range il.Elems {
		if sub, isList := el.(*syntax.InitListExpr); isList {
			fc.initList(sub, tErr)
			have += len(sub.Elems)
			continue
		}
		op := fc.expr(el)
		if op.bad() {
			have++
			continue
		}
		n := leavesOfOperand(op.t)
		have += n
	}
	need := leaves(target, 0)
	if have > need {
		c.errorf(diag.CodeTypeMismatch, il.Span(), "too many initializers: '%s' takes %d values and %d are given", target.String(), need, have)
	} else if have < need {
		c.errorf(diag.CodeTypeMismatch, il.Span(), "too few initializers: '%s' takes %d values and %d are given", target.String(), need, have)
	}
}

func leavesOfOperand(t layout.Type) int {
	if n := numComponents(t); n > 0 {
		return n
	}
	return leaves(t, 0)
}

// convertToMaybeFlat converts an element, allowing an aggregate element to fill an aggregate slot.
func (fc *fnCtx) convertToMaybeFlat(e syntax.Expr, op operand, target layout.Type) bool {
	return fc.convertTo(e, op, target)
}

// ---- constants ----

// constIntExpr checks e and requires an integer constant that does not depend on a specialization
// constant. what names the use for the message.
func (fc *fnCtx) constIntExpr(e syntax.Expr, what string) (int64, bool) {
	op := fc.expr(e)
	if op.bad() {
		return 0, false
	}
	if op.cv == nil {
		fc.c.errorf(diag.CodeNotConstant, e.Span(), "%s must be a compile-time constant; use a literal, a constant, or an expression made of them", what)
		return 0, false
	}
	if op.cv.Spec {
		fc.c.errorf(diag.CodeNotConstant, e.Span(), "%s cannot depend on a specialization constant, because its value is only chosen when the pipeline is created; use a literal or a static const", what)
		return 0, false
	}
	switch op.cv.Kind {
	case layout.Float:
		if _, isInt := op.t.(*layout.ScalarType); isInt && !op.t.(*layout.ScalarType).IsInteger() {
			fc.c.errorf(diag.CodeNotConstant, e.Span(), "%s must be an integer constant, not a floating-point value", what)
			return 0, false
		}
		return int64(op.cv.Float), true
	}
	if !isIntegerLike(op.t, true) && !isEnumType(op.t) {
		fc.c.errorf(diag.CodeNotConstant, e.Span(), "%s must be an integer constant", what)
		return 0, false
	}
	return op.cv.Int, true
}

func isEnumType(t layout.Type) bool { _, ok := t.(*layout.EnumType); return ok }

func (cv *ConstValue) asFloat() float64 {
	if cv.Kind == layout.Float {
		return cv.Float
	}
	return float64(cv.Int)
}

func (cv *ConstValue) asInt() int64 {
	if cv.Kind == layout.Float {
		f := cv.Float
		if f != f || f > math.MaxInt64 || f < math.MinInt64 {
			return 0
		}
		return int64(f)
	}
	return cv.Int
}

func (cv *ConstValue) truthy() bool {
	if cv.Kind == layout.Float {
		return cv.Float != 0
	}
	return cv.Int != 0
}

// foldCast converts a constant to a scalar type, or returns nil when the target is not a scalar.
func foldCast(cv *ConstValue, to layout.Type) *ConstValue {
	if cv == nil {
		return nil
	}
	var s *layout.ScalarType
	switch x := to.(type) {
	case *layout.ScalarType:
		s = x
	case *layout.EnumType:
		s = x.Underlying
	default:
		return nil
	}
	out := &ConstValue{Spec: cv.Spec}
	switch {
	case s.ScalarKind() == layout.Bool:
		out.Kind = layout.Bool
		if cv.truthy() {
			out.Int = 1
		}
	case s.IsFloat():
		out.Kind = layout.Float
		out.Float = cv.asFloat()
		if s.ScalarKind() == layout.Float {
			out.Float = float64(float32(out.Float))
		}
	default:
		out.Kind = layout.Int
		v := cv.asInt()
		switch s.ScalarKind() {
		case layout.UInt:
			v = int64(uint32(v))
		case layout.Int:
			v = int64(int32(v))
		case layout.Int16, layout.Min16Int:
			v = int64(int16(v))
		case layout.UInt16, layout.Min16UInt:
			v = int64(uint16(v))
		}
		out.Int = v
	}
	return out
}
