package sema

import (
	"math"
	"strconv"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

type opClass uint8

const (
	opArith opClass = iota
	opBit
	opShift
	opCmp
	opLogic
)

func classOf(op string) opClass {
	switch op {
	case "&", "|", "^":
		return opBit
	case "<<", ">>":
		return opShift
	case "<", ">", "<=", ">=", "==", "!=":
		return opCmp
	case "&&", "||":
		return opLogic
	}
	return opArith
}

// binaryResult computes the result type of "a op b" for numeric operands. trunc reports that vector sizes
// differ and the longer one is cut.
func binaryResult(op string, a, b layout.Type) (res layout.Type, operandT layout.Type, ok, trunc bool) {
	ka, ea, ra, ca := shapeOf(a)
	kb, eb, rb, cb := shapeOf(b)
	if ka == shNone || kb == shNone {
		return nil, nil, false, false
	}
	var k shapeKind
	var r, cc int
	switch {
	case ka == shScalar && kb == shScalar:
		k, r, cc = shScalar, 1, 1
	case ka == shScalar:
		k, r, cc = kb, rb, cb
	case kb == shScalar:
		k, r, cc = ka, ra, ca
	case ka == shVector && kb == shVector:
		k, r, cc = shVector, ra, 1
		if rb < ra {
			r = rb
		}
		trunc = ra != rb
	case ka == shMatrix && kb == shMatrix:
		if ra != rb || ca != cb {
			return nil, nil, false, false
		}
		k, r, cc = shMatrix, ra, ca
	default:
		return nil, nil, false, false
	}
	cl := classOf(op)
	var e *layout.ScalarType
	switch cl {
	case opArith:
		e = commonScalar(ea, eb)
		if op == "%" && false {
			return nil, nil, false, false
		}
	case opBit, opShift:
		if (!ea.IsInteger() && ea.ScalarKind() != layout.Bool) || (!eb.IsInteger() && eb.ScalarKind() != layout.Bool) {
			return nil, nil, false, false
		}
		e = commonScalar(ea, eb)
		if cl == opShift {
			e = ea
			if ea.IsLiteral() {
				e = commonScalar(ea, eb)
			}
			if e.ScalarKind() == layout.Bool {
				e = tInt
			}
		}
	case opCmp:
		oe := commonScalar(ea, eb)
		return makeShape(k, tBool, r, cc), makeShape(k, oe, r, cc), true, trunc
	case opLogic:
		return makeShape(k, tBool, r, cc), makeShape(k, tBool, r, cc), true, trunc
	}
	t := makeShape(k, e, r, cc)
	return t, t, true, trunc
}

func (fc *fnCtx) binary(x *syntax.BinaryExpr) operand {
	c := fc.c
	l := fc.expr(x.L)
	r := fc.expr(x.R)
	if l.bad() || r.bad() {
		return errOp()
	}
	if l.heap || r.heap {
		c.errorf(diag.CodeBadOperator, x.Span(), "a descriptor heap element cannot be used in '%s'; assign it to a resource variable first", x.Op)
		return errOp()
	}
	if st, ok := l.t.(*layout.Struct); ok {
		if res, handled := fc.operatorMethod(x, st, "operator"+x.Op, l, []syntax.Expr{x.R}, []operand{r}); handled {
			return res
		}
	}
	res, opT, ok, trunc := binaryResult(x.Op, l.t, r.t)
	if !ok {
		c.errorf(diag.CodeBadOperator, x.Span(), "operator '%s' cannot be applied to '%s' and '%s'%s", x.Op, l.t.String(), r.t.String(), opHint(x.Op, l.t, r.t))
		return errOp()
	}
	if trunc {
		c.warnf(diag.CodeImplicitTruncation, x.Span(), "implicit truncation: the longer vector in '%s' is cut to the size of the shorter", x.Op)
	}
	out := operand{t: res}
	if l.cv != nil && r.cv != nil {
		out.cv = foldBinary(x.Op, l.cv, r.cv, res, opT)
	}
	return out
}

func opHint(op string, a, b layout.Type) string {
	switch classOf(op) {
	case opBit, opShift:
		return "; bitwise operators need integer operands, convert with asint/asuint or a cast"
	}
	if op == "*" {
		ka, _, _, _ := shapeOf(a)
		kb, _, _, _ := shapeOf(b)
		if ka != shNone && kb != shNone {
			return "; use mul(a, b) for vector and matrix products"
		}
	}
	return ""
}

// foldBinary folds a binary operator on two scalar constants; it returns nil when the result is not a
// scalar constant (or on division by zero, which is left to run time).
func foldBinary(op string, a, b *ConstValue, res, opT layout.Type) *ConstValue {
	if _, isScalar := res.(*layout.ScalarType); !isScalar {
		return nil
	}
	spec := a.Spec || b.Spec
	cl := classOf(op)
	if cl == opLogic {
		var v bool
		if op == "&&" {
			v = a.truthy() && b.truthy()
		} else {
			v = a.truthy() || b.truthy()
		}
		return boolConst(v, spec)
	}
	useFloat := a.Kind == layout.Float || b.Kind == layout.Float
	if s, ok := opT.(*layout.ScalarType); ok && s.IsFloat() {
		useFloat = true
	}
	if cl == opCmp {
		if useFloat {
			x, y := a.asFloat(), b.asFloat()
			switch op {
			case "<":
				return boolConst(x < y, spec)
			case ">":
				return boolConst(x > y, spec)
			case "<=":
				return boolConst(x <= y, spec)
			case ">=":
				return boolConst(x >= y, spec)
			case "==":
				return boolConst(x == y, spec)
			}
			return boolConst(x != y, spec)
		}
		x, y := a.asInt(), b.asInt()
		if s, ok := opT.(*layout.ScalarType); ok && isUnsignedKind(s.ScalarKind()) {
			ux, uy := uint64(x), uint64(y)
			if s.ScalarKind() == layout.UInt {
				ux, uy = uint64(uint32(x)), uint64(uint32(y))
			}
			switch op {
			case "<":
				return boolConst(ux < uy, spec)
			case ">":
				return boolConst(ux > uy, spec)
			case "<=":
				return boolConst(ux <= uy, spec)
			case ">=":
				return boolConst(ux >= uy, spec)
			case "==":
				return boolConst(ux == uy, spec)
			}
			return boolConst(ux != uy, spec)
		}
		switch op {
		case "<":
			return boolConst(x < y, spec)
		case ">":
			return boolConst(x > y, spec)
		case "<=":
			return boolConst(x <= y, spec)
		case ">=":
			return boolConst(x >= y, spec)
		case "==":
			return boolConst(x == y, spec)
		}
		return boolConst(x != y, spec)
	}
	if useFloat {
		x, y := a.asFloat(), b.asFloat()
		var v float64
		switch op {
		case "+":
			v = x + y
		case "-":
			v = x - y
		case "*":
			v = float64(x * y)
		case "/":
			v = x / y
		case "%":
			v = math.Mod(x, y)
		default:
			return nil
		}
		return foldCast(&ConstValue{Kind: layout.Float, Float: v, Spec: spec}, res)
	}
	x, y := a.asInt(), b.asInt()
	var v int64
	switch op {
	case "+":
		v = x + y
	case "-":
		v = x - y
	case "*":
		v = x * y
	case "/":
		if y == 0 {
			return nil
		}
		if s, ok := res.(*layout.ScalarType); ok && isUnsignedKind(s.ScalarKind()) {
			v = int64(uint64(uint32(x)) / uint64(uint32(y)))
		} else {
			v = x / y
		}
	case "%":
		if y == 0 {
			return nil
		}
		if s, ok := res.(*layout.ScalarType); ok && isUnsignedKind(s.ScalarKind()) {
			v = int64(uint64(uint32(x)) % uint64(uint32(y)))
		} else {
			v = x % y
		}
	case "&":
		v = x & y
	case "|":
		v = x | y
	case "^":
		v = x ^ y
	case "<<":
		if y < 0 || y > 63 {
			return nil
		}
		v = x << uint(y)
	case ">>":
		if y < 0 || y > 63 {
			return nil
		}
		v = x >> uint(y)
	default:
		return nil
	}
	return foldCast(&ConstValue{Kind: layout.Int, Int: v, Spec: spec}, res)
}

func boolConst(v bool, spec bool) *ConstValue {
	cv := &ConstValue{Kind: layout.Bool, Spec: spec}
	if v {
		cv.Int = 1
	}
	return cv
}

// operatorMethod looks for a user-defined operator method on st.
func (fc *fnCtx) operatorMethod(at syntax.Expr, st *layout.Struct, name string, recv operand, argExprs []syntax.Expr, args []operand) (operand, bool) {
	si := structInfo(st)
	if si == nil {
		return operand{}, false
	}
	set := lookupMethod(si, name)
	if set == nil {
		return operand{}, false
	}
	f, ret := fc.resolveUser(at.Span(), name, set.Funcs, nil, argExprs, args, nil)
	if f == nil {
		return errOp(), true
	}
	fc.body.Operators[at] = f
	return operand{t: ret}, true
}

func (fc *fnCtx) unary(x *syntax.UnaryExpr) operand {
	c := fc.c
	v := fc.expr(x.X)
	if v.bad() {
		return errOp()
	}
	switch x.Op {
	case "+", "-":
		k, e, r, cc := shapeOf(v.t)
		if k == shNone {
			if st, ok := v.t.(*layout.Struct); ok {
				if res, handled := fc.operatorMethod(x, st, "operator"+x.Op, v, nil, nil); handled {
					return res
				}
			}
			c.errorf(diag.CodeBadOperator, x.Span(), "operator '%s' cannot be applied to '%s'", x.Op, v.t.String())
			return errOp()
		}
		t := v.t
		if e.ScalarKind() == layout.Bool {
			t = makeShape(k, tInt, r, cc)
		}
		out := operand{t: t}
		if v.cv != nil && k == shScalar {
			if x.Op == "-" {
				if v.cv.Kind == layout.Float {
					out.cv = &ConstValue{Kind: layout.Float, Float: -v.cv.Float, Spec: v.cv.Spec}
				} else {
					out.cv = foldCast(&ConstValue{Kind: layout.Int, Int: -v.cv.Int, Spec: v.cv.Spec}, t)
				}
			} else {
				out.cv = v.cv
			}
		}
		return out
	case "!":
		k, _, r, cc := shapeOf(v.t)
		if k == shNone {
			c.errorf(diag.CodeBadOperator, x.Span(), "operator '!' cannot be applied to '%s'; it needs a bool or a number", v.t.String())
			return errOp()
		}
		out := operand{t: makeShape(k, tBool, r, cc)}
		if v.cv != nil && k == shScalar {
			out.cv = boolConst(!v.cv.truthy(), v.cv.Spec)
		}
		return out
	case "~":
		if !isIntegerLike(v.t, true) {
			c.errorf(diag.CodeBadOperator, x.Span(), "operator '~' needs an integer operand, not '%s'; convert with asint/asuint or a cast", v.t.String())
			return errOp()
		}
		out := operand{t: v.t}
		if v.cv != nil && numComponents(v.t) == 1 {
			out.cv = foldCast(&ConstValue{Kind: layout.Int, Int: ^v.cv.asInt(), Spec: v.cv.Spec}, v.t)
		}
		return out
	}
	// ++ and --
	k, e, _, _ := shapeOf(v.t)
	if k == shNone || e.ScalarKind() == layout.Bool {
		c.errorf(diag.CodeBadOperator, x.Span(), "operator '%s' needs a numeric variable, not '%s'", incName(x.Op), v.t.String())
		return errOp()
	}
	if !v.lv {
		c.errorf(diag.CodeNotAssignable, x.X.Span(), "'%s' needs a variable to modify; this expression cannot be assigned to", incName(x.Op))
		return errOp()
	}
	return operand{t: v.t}
}

func incName(op string) string {
	if len(op) >= 2 && op[len(op)-2:] == "++" {
		return "++"
	}
	return "--"
}

func (fc *fnCtx) assign(x *syntax.AssignExpr) operand {
	c := fc.c
	t := fc.expr(x.Target)
	v := fc.expr(x.Value)
	if t.bad() {
		return errOp()
	}
	if !t.lv || t.repeat {
		why := "this expression cannot be assigned to; assign to a variable, a member or an element"
		if t.repeat {
			why = "a swizzle with a repeated component cannot be assigned to"
		} else if isConstTarget(fc, x.Target) {
			why = "it is const"
		}
		c.errorf(diag.CodeNotAssignable, x.Target.Span(), "cannot assign: %s", why)
		return operand{t: t.t}
	}
	if x.Op == "=" {
		if il, ok := x.Value.(*syntax.InitListExpr); ok {
			fc.initList(il, t.t)
			return operand{t: t.t}
		}
		fc.convertTo(x.Value, v, t.t)
		return operand{t: t.t}
	}
	if v.bad() {
		return operand{t: t.t}
	}
	bop := x.Op[:len(x.Op)-1]
	if st, ok := t.t.(*layout.Struct); ok {
		if _, handled := fc.operatorMethod(x, st, "operator"+x.Op, t, []syntax.Expr{x.Value}, []operand{v}); handled {
			return operand{t: t.t}
		}
	}
	_, _, ok, _ := binaryResult(bop, t.t, v.t)
	if !ok {
		c.errorf(diag.CodeBadOperator, x.Span(), "operator '%s' cannot be applied to '%s' and '%s'%s", x.Op, t.t.String(), v.t.String(), opHint(bop, t.t, v.t))
		return operand{t: t.t}
	}
	return operand{t: t.t}
}

func isConstTarget(fc *fnCtx, e syntax.Expr) bool {
	for {
		switch x := e.(type) {
		case *syntax.ParenExpr:
			e = x.X
			continue
		case *syntax.MemberExpr:
			e = x.X
			continue
		case *syntax.IndexExpr:
			e = x.X
			continue
		}
		break
	}
	if ne, ok := e.(*syntax.NameExpr); ok {
		if v, ok := fc.body.Refs[ne].(*Var); ok {
			return v.Mods&syntax.ModConst != 0 || v.Kind == VarEnumerator
		}
	}
	return false
}

func (fc *fnCtx) cond(x *syntax.CondExpr) operand {
	c := fc.c
	cd := fc.expr(x.Cond)
	a := fc.expr(x.Then)
	b := fc.expr(x.Else)
	if !cd.bad() {
		if k, _, _, _ := shapeOf(cd.t); k == shNone {
			c.errorf(diag.CodeTypeMismatch, x.Cond.Span(), "the condition of '?:' must be a bool or a number, not '%s'", cd.t.String())
		}
	}
	if a.bad() || b.bad() {
		if a.bad() {
			return operand{t: b.t}
		}
		return operand{t: a.t}
	}
	var t layout.Type
	switch {
	case layout.Equal(a.t, b.t):
		t = a.t
	default:
		res, _, ok, _ := binaryResult("+", a.t, b.t)
		if !ok {
			if cost, _, ok2 := convCost(b.t, a.t); ok2 && cost >= 0 {
				t = a.t
			} else if _, _, ok3 := convCost(a.t, b.t); ok3 {
				t = b.t
			} else {
				c.errorf(diag.CodeTypeMismatch, x.Span(), "the two branches of '?:' have types '%s' and '%s', which have no common type", a.t.String(), b.t.String())
				return errOp()
			}
		} else {
			t = res
		}
	}
	if !layout.Equal(a.t, t) {
		fc.body.Conv[x.Then] = t
	}
	if !layout.Equal(b.t, t) {
		fc.body.Conv[x.Else] = t
	}
	out := operand{t: t}
	if cd.cv != nil && a.cv != nil && b.cv != nil && numComponents(t) == 1 {
		pick := b.cv
		if cd.cv.truthy() {
			pick = a.cv
		}
		out.cv = foldCast(pick, t)
		if out.cv != nil {
			out.cv.Spec = out.cv.Spec || cd.cv.Spec
		}
	}
	return out
}

func (fc *fnCtx) sizeof(x *syntax.SizeofExpr) operand {
	c := fc.c
	var t layout.Type
	if x.Type != nil {
		t = c.resolveTypeExpr(fc.sc, x.Type, fc.body)
		t = c.applyDims(fc.sc, t, x.Dims, fc.body, x.Span())
	} else if x.X != nil {
		t = fc.expr(x.X).t
	}
	if isErr(t) {
		return operand{t: tUInt}
	}
	l, err := layout.Compute(t, layout.RulesStorage, layout.Options{Enable16BitTypes: c.opts.Enable16BitTypes, DefaultMatrixPacking: c.packing})
	if err != nil {
		c.errorf(diag.CodeBadType, x.Span(), "sizeof is not defined for '%s'", t.String())
		return operand{t: tUInt}
	}
	size := l.Size
	if _, isStruct := t.(*layout.Struct); isStruct || isArrayType(t) {
		size, _ = naturalSize(l, c.opts.Enable16BitTypes)
	}
	return operand{t: tUInt, cv: &ConstValue{Kind: layout.Int, Int: int64(size)}}
}

func isArrayType(t layout.Type) bool { _, ok := t.(*layout.ArrayType); return ok }

// naturalSize is sizeof's size and alignment: members sit at their natural alignment, and a vector aligns
// like its element (no padding of float3 to 16 bytes), so {float a; float3 b} is 16 bytes with 4-byte
// alignment and a struct that holds it followed by a double is 32. l is the buffer layout, used for matrices
// and the shape; l was computed with the depth bound already enforced.
func naturalSize(l *layout.Layout, w16 bool) (size, align int) {
	switch t := l.Type.(type) {
	case *layout.VectorType:
		return l.Size, t.Elem.StorageBytes(w16)
	case *layout.MatrixType:
		return l.Size, t.Elem.StorageBytes(w16)
	case *layout.ArrayType:
		es, ea := naturalSize(l.Element, w16)
		return (es + ea - 1) / ea * ea * l.Length, ea
	case *layout.Struct:
		off, al := 0, 1
		for _, m := range l.Members {
			ms, ma := naturalSize(m.Layout, w16)
			off = (off + ma - 1) / ma * ma
			off += ms
			al = max(al, ma)
		}
		return (off + al - 1) / al * al, al
	}
	return l.Size, max(l.Align, 1)
}

// ---- member access and indexing ----

const swizzleXYZW = "xyzw"
const swizzleRGBA = "rgba"

// parseSwizzle returns the component indices of a vector swizzle such as "xyz" or "bgr".
func parseSwizzle(name string) (idx []int, ok, mixed bool) {
	if len(name) == 0 || len(name) > 4 {
		return nil, false, false
	}
	set := -1
	for i := 0; i < len(name); i++ {
		ch := name[i]
		pos, s := -1, -1
		for j := 0; j < 4; j++ {
			if swizzleXYZW[j] == ch {
				pos, s = j, 0
			}
			if swizzleRGBA[j] == ch {
				pos, s = j, 1
			}
		}
		if pos < 0 {
			return nil, false, false
		}
		if set >= 0 && s != set {
			return nil, false, true
		}
		set = s
		idx = append(idx, pos)
	}
	return idx, true, false
}

// matrixSwizzle parses "_m01_m10" (zero-based) or "_12_21" (one-based) into (row, column) pairs.
func matrixSwizzle(name string) (pairs [][2]int, ok bool) {
	i := 0
	for i < len(name) {
		if name[i] != '_' {
			return nil, false
		}
		i++
		base := 1
		if i < len(name) && name[i] == 'm' {
			base = 0
			i++
		}
		if i+1 >= len(name) || name[i] < '0' || name[i] > '9' || name[i+1] < '0' || name[i+1] > '9' {
			return nil, false
		}
		pairs = append(pairs, [2]int{int(name[i]-'0') - base, int(name[i+1]-'0') - base})
		i += 2
		if len(pairs) > 4 {
			return nil, false
		}
	}
	return pairs, len(pairs) > 0
}

func hasRepeat(idx []int) bool {
	for i := range idx {
		for j := 0; j < i; j++ {
			if idx[i] == idx[j] {
				return true
			}
		}
	}
	return false
}

func (fc *fnCtx) member(x *syntax.MemberExpr) operand {
	c := fc.c
	base := fc.expr(x.X)
	if base.bad() {
		return errOp()
	}
	name := x.Member.Text
	bad := func(format string, a ...any) operand {
		c.errorf(diag.CodeBadMember, x.Member.Span, format, a...)
		return errOp()
	}
	switch t := base.t.(type) {
	case *layout.ScalarType, *layout.VectorType, *layout.EnumType:
		k, e, n, _ := shapeOf(t)
		if k == shScalar && c.inst != nil {
			// DXC accepts "x.x" on a scalar in ordinary code but refuses it in template instantiations.
			return bad("'%s' is a scalar and has no member '%s'; a scalar's .x swizzle is not available inside a template, drop the member access", base.t.String(), name)
		}
		idx, ok, mixed := parseSwizzle(name)
		if mixed {
			return bad("'%s' mixes the xyzw and rgba component sets; use one set, for example '%s'", name, "xy")
		}
		if !ok {
			return bad("'%s' has no member '%s'; components are x, y, z, w (or r, g, b, a)", base.t.String(), name)
		}
		for _, i := range idx {
			if i >= n {
				return bad("'%s' has no component '%c'; '%s' has %d component%s", name, swizzleXYZW[i], base.t.String(), n, plural(n))
			}
		}
		fc.body.Swizzles[x] = idx
		rep := hasRepeat(idx)
		return operand{t: makeShape(shapeFor(len(idx)), e, len(idx), 1), lv: base.lv && !rep, repeat: rep}
	case *layout.MatrixType:
		pairs, ok := matrixSwizzle(name)
		if !ok {
			return bad("'%s' has no member '%s'; matrix elements are written _11 (one-based) or _m00 (zero-based)", base.t.String(), name)
		}
		var idx []int
		for _, p := range pairs {
			if p[0] < 0 || p[0] >= t.Rows || p[1] < 0 || p[1] >= t.Cols {
				return bad("'%s' is outside the %s matrix; rows run 0 to %d and columns 0 to %d in _mRC form", name, t.String(), t.Rows-1, t.Cols-1)
			}
			idx = append(idx, p[0]*t.Cols+p[1])
		}
		fc.body.Swizzles[x] = idx
		rep := hasRepeat(idx)
		return operand{t: makeShape(shapeFor(len(idx)), t.Elem, len(idx), 1), lv: base.lv && !rep, repeat: rep}
	case *layout.Struct:
		si := structInfo(t)
		if si != nil {
			switch m := lookupMember(si, name).(type) {
			case *Var:
				fc.body.Refs[x] = m
				op := operand{t: m.Type, lv: base.lv}
				if m.Kind == VarStaticField {
					op.lv = true
					if m.Const != nil {
						cv := *m.Const
						op.cv = &cv
					}
				}
				return op
			case *FuncSet:
				c.errorf(diag.CodeBadMember, x.Member.Span, "'%s' is a method of '%s'; call it with arguments, for example %s.%s(...)", name, t.Name, "obj", name)
				return errOp()
			}
		}
		msg := "'" + t.Name + "' has no member '" + name + "'"
		var cand []string
		for _, f := range t.Fields {
			cand = append(cand, f.Name)
		}
		if s := suggest(name, cand); s != "" {
			msg += ". Did you mean '" + s + "'?"
		}
		return bad("%s", msg)
	case *layout.ResourceType:
		if t.Resource == layout.ConstantBuffer {
			if st, ok := t.Element.(*layout.Struct); ok {
				if si := structInfo(st); si != nil {
					if m, ok := lookupMember(si, name).(*Var); ok {
						fc.body.Refs[x] = m
						return operand{t: m.Type}
					}
				}
				return bad("'%s' has no member '%s'", st.Name, name)
			}
		}
		return bad("'%s' has no member '%s'; call methods such as %s.Load(...)", t.String(), name, "tex")
	case *layout.DescriptorHeapType:
		return bad("a descriptor heap has no members; index it: ResourceDescriptorHeap[i]")
	}
	return bad("'%s' has no member '%s'", base.t.String(), name)
}

func plural(n int) string {
	if n == 1 {
		return ""
	}
	return "s"
}

func shapeFor(n int) shapeKind {
	if n == 1 {
		return shScalar
	}
	return shVector
}

// lookupMember finds a field, method or static member of a struct or one of its bases.
func lookupMember(si *Struct, name string) any {
	for s, n := si, 0; s != nil && n < 64; s, n = s.Base, n+1 {
		if v := s.scope.local(name); v != nil {
			return v
		}
	}
	return nil
}

func lookupMethod(si *Struct, name string) *FuncSet {
	if fs, ok := lookupMember(si, name).(*FuncSet); ok {
		return fs
	}
	return nil
}

func (fc *fnCtx) index(x *syntax.IndexExpr) operand {
	c := fc.c
	base := fc.expr(x.X)
	idx := fc.expr(x.Index)
	if base.bad() {
		return errOp()
	}
	checkIndex := func(vector bool) {
		if idx.bad() {
			return
		}
		k, e, _, _ := shapeOf(idx.t)
		if k == shNone || (!vector && k != shScalar) || e.ScalarKind() == layout.Bool {
			c.errorf(diag.CodeTypeMismatch, x.Index.Span(), "an index must be an integer, not '%s'", idx.t.String())
		}
	}
	switch t := base.t.(type) {
	case *layout.ArrayType:
		checkIndex(false)
		out := operand{t: t.Elem, lv: base.lv}
		return out
	case *layout.VectorType:
		checkIndex(false)
		return operand{t: t.Elem, lv: base.lv}
	case *layout.MatrixType:
		checkIndex(false)
		return operand{t: layout.Vector(t.Elem, t.Cols), lv: base.lv}
	case *layout.CooperativeMatrixType:
		checkIndex(false)
		return operand{t: t.Elem, lv: true}
	case *layout.DescriptorHeapType:
		checkIndex(false)
		return operand{t: tErr, heap: true}
	case *layout.ResourceType:
		checkIndex(true)
		switch {
		case t.Resource.IsTexture() || t.Resource == layout.BufferResource || t.Resource == layout.RWBuffer ||
			t.Resource == layout.StructuredBuffer || t.Resource == layout.RWStructuredBuffer:
			return operand{t: t.Element, lv: t.Resource.IsReadWrite()}
		case t.Resource == layout.ConstantBuffer:
			return operand{t: t.Element}
		}
		c.errorf(diag.CodeBadOperator, x.Span(), "'%s' cannot be indexed with []; use Load(byteOffset)", t.String())
		return errOp()
	}
	if st, ok := base.t.(*layout.Struct); ok {
		if res, handled := fc.operatorMethod(x, st, "operator[]", base, []syntax.Expr{x.Index}, []operand{idx}); handled {
			return res
		}
	}
	c.errorf(diag.CodeBadOperator, x.Span(), "'%s' cannot be indexed with []", base.t.String())
	return errOp()
}

// ---- constructors ----

func (fc *fnCtx) construct(x *syntax.ConstructExpr) operand {
	c := fc.c
	t := c.resolveTypeExpr(fc.sc, x.Type, fc.body)
	args := make([]operand, len(x.Args))
	for i, a := range x.Args {
		args[i] = fc.expr(a)
	}
	if isErr(t) {
		return errOp()
	}
	return fc.constructValue(x, t, x.Args, args)
}

func (fc *fnCtx) constructValue(at syntax.Node, t layout.Type, argExprs []syntax.Expr, args []operand) operand {
	c := fc.c
	for _, a := range args {
		if a.bad() {
			return operand{t: t}
		}
	}
	switch tt := t.(type) {
	case *layout.ScalarType, *layout.VectorType, *layout.MatrixType, *layout.EnumType:
		need := numComponents(t)
		if _, isEnum := tt.(*layout.EnumType); isEnum {
			need = 1
		}
		have := 0
		for i, a := range args {
			n := numComponents(a.t)
			if n == 0 {
				c.errorf(diag.CodeTypeMismatch, argExprs[i].Span(), "cannot convert '%s' to a component of '%s'", a.t.String(), t.String())
				return operand{t: t}
			}
			have += n
		}
		_, isScalar := t.(*layout.ScalarType)
		switch {
		case len(args) == 0:
			c.errorf(diag.CodeArgumentCount, at.Span(), "'%s' constructor needs arguments: %d value%s", t.String(), need, plural(need))
		case isScalar && len(args) != 1:
			c.errorf(diag.CodeArgumentCount, at.Span(), "'%s' takes 1 argument, %d were given", t.String(), len(args))
		case len(args) == 1 && numComponents(args[0].t) == 1:
			// splat
		case len(args) == 1 && numComponents(args[0].t) >= need && isScalar:
		case len(args) == 1 && numComponents(args[0].t) > 1 && numComponents(args[0].t) < need:
			c.errorf(diag.CodeArgumentCount, at.Span(), "'%s' needs %d values and %d were given", t.String(), need, have)
		case have != need && !(len(args) == 1 && have >= need):
			c.errorf(diag.CodeArgumentCount, at.Span(), "'%s' needs %d values and %d were given", t.String(), need, have)
		}
		var cv *ConstValue
		if len(args) == 1 && args[0].cv != nil && isScalar {
			cv = foldCast(args[0].cv, t)
		}
		return operand{t: t, cv: cv}
	case *layout.Struct:
		si := structInfo(tt)
		if si != nil {
			if set := lookupMethod(si, tt.Name); set != nil {
				f, _ := fc.resolveUser(at.Span(), tt.Name, set.Funcs, nil, argExprs, args, nil)
				if f != nil {
					return operand{t: t}
				}
				return operand{t: t}
			}
		}
		nf := len(tt.Fields)
		if len(args) > nf {
			c.errorf(diag.CodeArgumentCount, at.Span(), "'%s' has %d members and %d values were given", tt.Name, nf, len(args))
			return operand{t: t}
		}
		for i, a := range args {
			fc.convertTo(argExprs[i], a, tt.Fields[i].Type)
		}
		return operand{t: t}
	case *layout.ArrayType:
		return operand{t: t}
	}
	c.errorf(diag.CodeBadType, at.Span(), "'%s' cannot be constructed", t.String())
	return operand{t: t}
}

func itoa64(n int64) string { return strconv.FormatInt(n, 10) }
