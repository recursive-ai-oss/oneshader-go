package sema

import (
	"strings"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

// funcTemplate is a function template waiting for arguments.
type funcTemplate struct {
	decl   *syntax.FuncDecl
	scope  *scope
	params []*syntax.TemplateParam
	owner  *Struct
}

func (fc *fnCtx) call(x *syntax.CallExpr) operand {
	args := make([]operand, len(x.Args))
	for i, a := range x.Args {
		if _, isList := a.(*syntax.InitListExpr); isList {
			args[i] = errOp()
			fc.expr(a)
			continue
		}
		args[i] = fc.expr(a)
	}
	switch cal := x.Callee.(type) {
	case *syntax.NameExpr:
		return fc.callName(x, cal, args)
	case *syntax.MemberExpr:
		return fc.callMethod(x, cal, args)
	}
	fc.c.errorf(diag.CodeBadOperator, x.Callee.Span(), "this expression cannot be called; call a function or a method by name")
	return errOp()
}

func anyBad(args []operand) bool {
	for _, a := range args {
		if a.bad() {
			return true
		}
	}
	return false
}

func (fc *fnCtx) callName(x *syntax.CallExpr, ne *syntax.NameExpr, args []operand) operand {
	c := fc.c
	q := ne.Name
	if len(q.Parts) == 0 {
		return errOp()
	}
	last := q.Parts[len(q.Parts)-1]
	if len(q.Parts) == 1 && !q.Global {
		sym := fc.sc.lookup(last.Text)
		switch s := sym.(type) {
		case *FuncSet:
			f, ret := fc.resolveUser(x.Span(), last.Text, s.Funcs, x.TemplateArgs, x.Args, args, nil)
			return fc.finishUserCall(x, f, ret, nil)
		case *TypeSym:
			t := fc.typeFromSymCall(s, x)
			if isErr(t) {
				return errOp()
			}
			return fc.constructValue(x, t, x.Args, args)
		case *Var:
			if v := fc.expr(ne); !v.bad() {
				if st, isStruct := v.t.(*layout.Struct); isStruct {
					if res, handled := fc.operatorMethod(x, st, "operator()", v, x.Args, args); handled {
						return res
					}
				}
			}
			c.errorf(diag.CodeBadOperator, last.Span, "'%s' is a variable, not a function", last.Text)
			return errOp()
		}
		if op, handled := fc.intrinsicCall(x, last.Text, args); handled {
			return op
		}
		fc.undeclaredName(last, true)
		return errOp()
	}
	// Qualified: Type::member(...), ns::f(...), Type<args>::member(...).
	prefix := syntax.QualifiedName{Global: q.Global, Parts: q.Parts[:len(q.Parts)-1]}
	if t := fc.prefixType(prefix); t != nil {
		if isErr(t) {
			return errOp()
		}
		if cm, ok := t.(*layout.CooperativeMatrixType); ok {
			return fc.coopStatic(x, cm, last.Text, args)
		}
		if st, ok := t.(*layout.Struct); ok {
			if si := structInfo(st); si != nil {
				if set := lookupMethod(si, last.Text); set != nil {
					f, ret := fc.resolveUser(x.Span(), last.Text, set.Funcs, x.TemplateArgs, x.Args, args, nil)
					return fc.finishUserCall(x, f, ret, nil)
				}
				c.errorf(diag.CodeUndeclared, last.Span, "'%s' has no member function '%s'", st.Name, last.Text)
				return errOp()
			}
		}
		c.errorf(diag.CodeBadMember, last.Span, "'%s' has no function '%s'", t.String(), last.Text)
		return errOp()
	}
	sym := c.lookupQualified(fc.sc, q, false)
	switch s := sym.(type) {
	case *FuncSet:
		f, ret := fc.resolveUser(x.Span(), last.Text, s.Funcs, x.TemplateArgs, x.Args, args, nil)
		return fc.finishUserCall(x, f, ret, nil)
	case *TypeSym:
		if s.Type != nil {
			return fc.constructValue(x, s.Type, x.Args, args)
		}
	case nil:
		c.errorf(diag.CodeUndeclared, last.Span, "'%s' is not declared", q.String())
		return errOp()
	}
	c.errorf(diag.CodeBadOperator, last.Span, "'%s' is not a function", q.String())
	return errOp()
}

// typeFromSymCall resolves a type name used as a constructor, with template arguments if given.
func (fc *fnCtx) typeFromSymCall(s *TypeSym, x *syntax.CallExpr) layout.Type {
	if s.Tmpl != nil {
		return fc.c.instantiateStruct(fc.sc, s.Tmpl, x.TemplateArgs, x.Span(), fc.body)
	}
	return s.Type
}

// prefixType resolves the part of a qualified call name before the last "::" when it names a type,
// including built-in templates with arguments; nil when it is a namespace or unknown.
func (fc *fnCtx) prefixType(prefix syntax.QualifiedName) layout.Type {
	c := fc.c
	if len(prefix.Parts) == 0 {
		return nil
	}
	lastP := prefix.Parts[len(prefix.Parts)-1]
	if len(lastP.Args) > 0 || len(prefix.Parts) == 1 {
		nt := &syntax.NamedType{Name: prefix, Args: lastP.Args}
		nt.Name.Parts = append([]syntax.Ident(nil), prefix.Parts...)
		sym := c.lookupQualified(fc.sc, prefix, true)
		if sym == nil && len(prefix.Parts) == 1 {
			if _, ok := resourceKindByName(lastP.Text); ok || lastP.Text == "CooperativeMatrix" {
				return c.resolveNamed(fc.sc, nt, fc.body)
			}
			if _, _, _, k := splitShape(lastP.Text); k != shNone {
				return c.resolveNamed(fc.sc, nt, fc.body)
			}
			if _, ok := scalarByName(lastP.Text); ok {
				return c.resolveNamed(fc.sc, nt, fc.body)
			}
			return nil
		}
		if ts, ok := sym.(*TypeSym); ok {
			if ts.Tmpl != nil {
				return c.instantiateStruct(fc.sc, ts.Tmpl, lastP.Args, lastP.Span, fc.body)
			}
			return ts.Type
		}
		return nil
	}
	if ts, ok := c.lookupQualified(fc.sc, prefix, true).(*TypeSym); ok && ts.Type != nil {
		return ts.Type
	}
	return nil
}

func (fc *fnCtx) finishUserCall(x *syntax.CallExpr, f *Func, ret layout.Type, recv syntax.Expr) operand {
	if f == nil {
		return errOp()
	}
	fc.body.Calls[x] = &Callee{Func: f, Ret: ret, Receiver: recv}
	return operand{t: ret}
}

func (fc *fnCtx) callMethod(x *syntax.CallExpr, me *syntax.MemberExpr, args []operand) operand {
	c := fc.c
	recv := fc.expr(me.X)
	if recv.bad() {
		return errOp()
	}
	name := me.Member.Text
	switch t := recv.t.(type) {
	case *layout.Struct:
		si := structInfo(t)
		if si != nil {
			if set := lookupMethod(si, name); set != nil {
				f, ret := fc.resolveUser(x.Span(), name, set.Funcs, x.TemplateArgs, x.Args, args, nil)
				return fc.finishUserCall(x, f, ret, me.X)
			}
		}
		msg := "'" + t.Name + "' has no method '" + name + "'"
		var cand []string
		if si != nil {
			for s, n := si, 0; s != nil && n < 64; s, n = s.Base, n+1 {
				for _, nm := range s.scope.order {
					if _, ok := s.scope.names[nm].(*FuncSet); ok {
						cand = append(cand, nm)
					}
				}
			}
		}
		if s := suggest(name, cand); s != "" {
			msg += ". Did you mean '" + s + "'?"
		}
		c.errorf(diag.CodeBadMember, me.Member.Span, "%s", msg)
		return errOp()
	case *layout.ResourceType:
		return fc.resourceMethod(x, me, t, recv, args)
	case *layout.CooperativeMatrixType:
		return fc.coopMethod(x, me, t, recv, args)
	}
	c.errorf(diag.CodeBadMember, me.Member.Span, "'%s' has no method '%s'", recv.t.String(), name)
	return errOp()
}

// argCost scores converting arg to param; ok is false when impossible.
type argScore struct {
	cost int
	ok   bool
}

// resolveUser picks the overload of cands that fits the call, reporting argument-count, no-match and
// ambiguity errors, converts the arguments, and returns the function and its result type.
func (fc *fnCtx) resolveUser(sp diag.Span, name string, cands []*Func, targs []*syntax.TemplateArg, argExprs []syntax.Expr, args []operand, _ any) (*Func, layout.Type) {
	c := fc.c
	if anyBad(args) {
		// Still resolve when there is one candidate so the result type is known.
		if len(cands) == 1 && cands[0].tmpl == nil {
			return cands[0], cands[0].Ret
		}
		return nil, tErr
	}
	type viable struct {
		f      *Func
		scores []argScore
	}
	var vs []viable
	arityMiss := 0
	var expected []string
	for _, cand := range cands {
		f := cand
		if cand.tmpl != nil {
			inst := fc.deduceTemplate(cand, targs, args, sp)
			if inst == nil {
				continue
			}
			f = inst
		}
		req := 0
		for i := range f.Params {
			if f.Decl == nil || i >= len(f.Decl.Params) || f.Decl.Params[i].Default == nil {
				req = i + 1
			}
		}
		if len(args) < req || len(args) > len(f.Params) {
			arityMiss++
			expected = append(expected, itoa(len(f.Params)))
			continue
		}
		sc := make([]argScore, len(args))
		ok := true
		for i, a := range args {
			p := f.Params[i]
			cost, _, can := argConv(a, p.Type)
			if p.Mods&syntax.ModOut != 0 && !a.lv {
				can = false
			}
			sc[i] = argScore{cost, can}
			if !can {
				ok = false
			}
		}
		if ok {
			vs = append(vs, viable{f, sc})
		}
	}
	if len(vs) == 0 {
		if arityMiss == len(cands) {
			want := "a different number of arguments"
			if len(expected) > 0 {
				want = strings.Join(dedupStrings(expected), " or ") + " argument(s)"
			}
			c.errorf(diag.CodeArgumentCount, sp, "'%s' is called with %d argument%s but takes %s", name, len(args), plural(len(args)), want)
			return nil, tErr
		}
		c.errorf(diag.CodeNoOverload, sp, "no overload of '%s' accepts (%s); the candidates are:%s", name, argTypeList(args), candidateList(cands))
		return nil, tErr
	}
	// Dominance: drop candidates that another candidate beats.
	best := make([]int, 0, len(vs))
	for i := range vs {
		beaten := false
		for j := range vs {
			if i != j && dominates(vs[j].scores, vs[i].scores) {
				beaten = true
				break
			}
		}
		if !beaten {
			best = append(best, i)
		}
	}
	if len(best) != 1 {
		var names []string
		for _, i := range best {
			names = append(names, funcSignature(vs[i].f))
		}
		c.errorf(diag.CodeAmbiguousCall, sp, "the call to '%s' is ambiguous between %s; add a cast to one argument to pick one", name, strings.Join(names, " and "))
		return nil, tErr
	}
	pick := vs[best[0]].f
	for i, a := range args {
		p := pick.Params[i]
		fc.convertTo(argExprs[i], a, p.Type)
	}
	pick.called = true
	if fc.fn != nil {
		fc.fn.Calls = append(fc.fn.Calls, pick)
	}
	return pick, pick.Ret
}

func dedupStrings(s []string) []string {
	var out []string
	for _, x := range s {
		dup := false
		for _, y := range out {
			if x == y {
				dup = true
			}
		}
		if !dup {
			out = append(out, x)
		}
	}
	return out
}

// argConv scores an argument for a parameter type: out and inout need the exact storage type.
func argConv(a operand, p layout.Type) (int, bool, bool) {
	if a.heap {
		switch p.(type) {
		case *layout.ResourceType, *layout.SamplerType:
			return 1, false, true
		}
		return 0, false, false
	}
	if _, isHeap := a.t.(*layout.DescriptorHeapType); isHeap {
		return 0, false, false
	}
	return convCost(a.t, p)
}

// dominates reports whether a is at least as good as b on every argument and better on one.
func dominates(a, b []argScore) bool {
	better := false
	for i := range a {
		if a[i].cost > b[i].cost {
			return false
		}
		if a[i].cost < b[i].cost {
			better = true
		}
	}
	return better
}

func argTypeList(args []operand) string {
	parts := make([]string, len(args))
	for i, a := range args {
		parts[i] = displayType(a.t)
	}
	return strings.Join(parts, ", ")
}

func displayType(t layout.Type) string {
	if s, ok := t.(*layout.ScalarType); ok {
		switch s.ScalarKind() {
		case layout.LiteralInt:
			return "int"
		case layout.LiteralFloat:
			return "float"
		}
	}
	if t == nil {
		return "?"
	}
	return t.String()
}

func funcSignature(f *Func) string {
	parts := make([]string, len(f.Params))
	for i, p := range f.Params {
		parts[i] = displayType(p.Type)
	}
	return f.Name + "(" + strings.Join(parts, ", ") + ")"
}

func candidateList(cands []*Func) string {
	var b strings.Builder
	for _, c := range cands {
		b.WriteString(" ")
		if c.tmpl != nil {
			b.WriteString(c.Name + "<...>")
		} else {
			b.WriteString(funcSignature(c))
		}
	}
	return b.String()
}

// ---- templates ----

// unify matches a parameter type containing template placeholders against an argument type.
func unify(p, a layout.Type, binds []layout.Type, depth int) bool {
	if depth > 32 {
		return false
	}
	switch x := p.(type) {
	case *layout.TemplateParam:
		if x.Index < 0 || x.Index >= len(binds) {
			return false
		}
		a = decayLiteral(a)
		if binds[x.Index] == nil {
			binds[x.Index] = a
			return true
		}
		return layout.Equal(binds[x.Index], a)
	case *layout.VectorType:
		if y, ok := a.(*layout.VectorType); ok && y.Count == x.Count {
			return unify(x.Elem, y.Elem, binds, depth+1)
		}
		return false
	case *layout.MatrixType:
		if y, ok := a.(*layout.MatrixType); ok && y.Rows == x.Rows && y.Cols == x.Cols {
			return unify(x.Elem, y.Elem, binds, depth+1)
		}
		return false
	case *layout.ArrayType:
		if y, ok := a.(*layout.ArrayType); ok && (x.Length == 0 || x.Length == y.Length) {
			return unify(x.Elem, y.Elem, binds, depth+1)
		}
		return false
	case *layout.Struct:
		if xi, yi := structInfo(x), structInfo(a); xi != nil && yi != nil && xi.Template != nil && xi.Template == yi.Template && len(xi.Args) == len(yi.Args) {
			for i := range xi.Args {
				if xi.Args[i] != nil && !unify(xi.Args[i], yi.Args[i], binds, depth+1) {
					return false
				}
			}
			return true
		}
		return layout.Equal(p, a)
	case *layout.ResourceType:
		if y, ok := a.(*layout.ResourceType); ok && x.Resource == y.Resource && x.Element != nil && y.Element != nil {
			return unify(x.Element, y.Element, binds, depth+1)
		}
		return layout.Equal(p, a)
	}
	if containsPlaceholder(p, 0) {
		return false
	}
	_, _, ok := convCost(a, p)
	return ok
}

func containsPlaceholder(t layout.Type, depth int) bool {
	if depth > 16 {
		return false
	}
	switch x := t.(type) {
	case *layout.TemplateParam:
		return true
	case *layout.VectorType:
		return containsPlaceholder(x.Elem, depth+1)
	case *layout.MatrixType:
		return containsPlaceholder(x.Elem, depth+1)
	case *layout.ArrayType:
		return containsPlaceholder(x.Elem, depth+1)
	}
	return false
}

func decayLiteral(t layout.Type) layout.Type {
	if s, ok := t.(*layout.ScalarType); ok {
		switch s.ScalarKind() {
		case layout.LiteralInt:
			return tInt
		case layout.LiteralFloat:
			return tFloat
		}
	}
	return t
}

// bindTemplateScope builds the scope a template's body and signature are resolved in.
func (c *checker) bindTemplateScope(parent *scope, params []*syntax.TemplateParam, types []layout.Type, vals []int64, haveVal []bool) *scope {
	bs := newScope(parent)
	for i, p := range params {
		if p.Name == nil {
			continue
		}
		if p.IsType {
			bs.declare(p.Name.Text, &TypeSym{Name: p.Name.Text, Type: types[i]})
		} else if haveVal[i] {
			bs.declare(p.Name.Text, &Var{Name: p.Name.Text, Type: tInt, Kind: VarEnumerator, Const: &ConstValue{Kind: layout.Int, Int: vals[i]}})
		}
	}
	return bs
}

// deduceTemplate binds a function template's parameters from explicit arguments and call arguments and
// returns the instance, or nil when the template does not fit.
func (fc *fnCtx) deduceTemplate(f *Func, targs []*syntax.TemplateArg, args []operand, sp diag.Span) *Func {
	c := fc.c
	tm := f.tmpl
	n := len(tm.params)
	types := make([]layout.Type, n)
	vals := make([]int64, n)
	haveVal := make([]bool, n)
	if len(targs) > n {
		return nil
	}
	for i, a := range targs {
		p := tm.params[i]
		if p.IsType {
			t := c.templateArgType(fc.sc, a, fc.body)
			if isErr(t) {
				return nil
			}
			types[i] = t
		} else {
			v, ok := c.templateArgInt(fc.sc, a, fc.body, "a template value argument")
			if !ok {
				return nil
			}
			vals[i], haveVal[i] = v, true
		}
	}
	// A value parameter that sizes an array parameter (T a[N]) is deduced from the argument's array length.
	for i := 0; i < len(args) && i < len(tm.decl.Params); i++ {
		at := args[i].t
		for _, d := range tm.decl.Params[i].Dims {
			arr, isArr := at.(*layout.ArrayType)
			if !isArr {
				break
			}
			if ne, isName := d.(*syntax.NameExpr); isName && len(ne.Name.Parts) == 1 {
				for j, p := range tm.params {
					if !p.IsType && !haveVal[j] && p.Name != nil && p.Name.Text == ne.Name.Parts[0].Text && arr.Length > 0 {
						vals[j], haveVal[j] = int64(arr.Length), true
					}
				}
			}
			at = arr.Elem
		}
	}
	// Placeholder scope for deduction: type parameters become placeholders, values stand in as 1.
	c.silent++
	ds := newScope(tm.scope)
	for i, p := range tm.params {
		if p.Name == nil {
			continue
		}
		switch {
		case p.IsType && types[i] != nil:
			ds.declare(p.Name.Text, &TypeSym{Name: p.Name.Text, Type: types[i]})
		case p.IsType:
			ds.declare(p.Name.Text, &TypeSym{Name: p.Name.Text, Type: &layout.TemplateParam{Name: p.Name.Text, Index: i}})
		case haveVal[i]:
			ds.declare(p.Name.Text, &Var{Name: p.Name.Text, Type: tInt, Kind: VarEnumerator, Const: &ConstValue{Kind: layout.Int, Int: vals[i]}})
		default:
			ds.declare(p.Name.Text, &Var{Name: p.Name.Text, Type: tInt, Kind: VarEnumerator, Const: &ConstValue{Kind: layout.Int, Int: 1}})
		}
	}
	scratch := newBody()
	ok := true
	if len(args) > len(tm.decl.Params) {
		ok = false
	}
	for i := 0; ok && i < len(args) && i < len(tm.decl.Params); i++ {
		pd := tm.decl.Params[i]
		pt := c.resolveTypeExpr(ds, pd.Type, scratch)
		pt = c.applyDims(ds, pt, pd.Dims, scratch, pd.Span())
		if isErr(pt) {
			ok = false
			break
		}
		if !unify(pt, args[i].t, types, 0) {
			ok = false
		}
	}
	c.silent--
	if !ok {
		return nil
	}
	// Defaults for what is still unbound.
	for i, p := range tm.params {
		switch {
		case p.IsType && types[i] == nil:
			if p.DefaultType == nil {
				return nil
			}
			bs := c.bindTemplateScope(tm.scope, tm.params, types, vals, haveVal)
			types[i] = c.resolveTypeExpr(bs, p.DefaultType, scratch)
		case !p.IsType && !haveVal[i]:
			if p.DefaultValue == nil {
				return nil
			}
			bs := c.bindTemplateScope(tm.scope, tm.params, types, vals, haveVal)
			v, ok := c.newCtx(bs, scratch).constIntExpr(p.DefaultValue, "a template default")
			if !ok {
				return nil
			}
			vals[i], haveVal[i] = v, true
		}
	}
	return c.instantiateFunc(f, types, vals, haveVal, sp)
}

func (c *checker) instKey(f *Func, types []layout.Type, vals []int64, haveVal []bool) string {
	var b strings.Builder
	b.WriteString("F")
	b.WriteString(itoa(c.funcID(f)))
	for i := range types {
		b.WriteString(",")
		if types[i] != nil {
			b.WriteString(c.typeKey(types[i]))
		} else if haveVal[i] {
			b.WriteString(itoa64(vals[i]))
		}
	}
	return b.String()
}

func (c *checker) funcID(f *Func) int {
	if id, ok := c.ids[f]; ok {
		return id
	}
	c.ids[f] = len(c.ids)
	return c.ids[f]
}

func (c *checker) curDepth() int {
	if c.inst == nil {
		return 0
	}
	return c.inst.depth
}

// instantiateFunc creates (or finds) the instance of a function template for the given arguments and
// queues its body.
func (c *checker) instantiateFunc(f *Func, types []layout.Type, vals []int64, haveVal []bool, sp diag.Span) *Func {
	key := c.instKey(f, types, vals, haveVal)
	if inst, ok := c.instCache[key].(*Func); ok {
		return inst
	}
	if c.curDepth()+1 > c.opts.MaxInstantiationDepth {
		c.errorf(diag.CodeLimit, sp, "template instantiation of '%s' is nested more than %d levels deep; check for unbounded recursion such as f<N + 1> calling itself", f.Name, c.opts.MaxInstantiationDepth)
		return nil
	}
	if c.instCount++; c.instCount > c.opts.MaxTemplateInstantiations {
		c.errorf(diag.CodeLimit, sp, "more than %d distinct template instantiations (Limits.MaxTemplateInstantiations); use fewer distinct template arguments", c.opts.MaxTemplateInstantiations)
		return nil
	}
	tm := f.tmpl
	bs := c.bindTemplateScope(tm.scope, tm.params, types, vals, haveVal)
	desc := f.Name + "<" + c.describeArgs(types, vals, haveVal) + ">"
	frame := &instFrame{site: sp, describe: desc, parent: c.inst, depth: c.curDepth() + 1}
	saved := c.inst
	c.inst = frame
	inst := c.buildFunc(bs, tm.decl, tm.owner, f.Name)
	c.inst = saved
	if inst == nil {
		return nil
	}
	inst.TemplateArgs = types
	c.instCache[key] = inst
	if tm.decl.Body != nil {
		c.queueBody(inst, frame)
	}
	return inst
}

func (c *checker) describeArgs(types []layout.Type, vals []int64, haveVal []bool) string {
	parts := make([]string, len(types))
	for i := range types {
		switch {
		case types[i] != nil:
			parts[i] = types[i].String()
		case haveVal[i]:
			parts[i] = itoa64(vals[i])
		}
	}
	return strings.Join(parts, ", ")
}

// instantiateStruct creates (or finds) the struct type for a struct template and its arguments.
func (c *checker) instantiateStruct(sc *scope, tm *structTemplate, targs []*syntax.TemplateArg, sp diag.Span, body *Body) layout.Type {
	params := tm.decl.TemplateParams
	n := len(params)
	if len(targs) > n {
		c.errorf(diag.CodeBadType, sp, "'%s' takes at most %d template argument%s", tm.name, n, plural(n))
		return tErr
	}
	types := make([]layout.Type, n)
	vals := make([]int64, n)
	haveVal := make([]bool, n)
	for i, a := range targs {
		p := params[i]
		if p.IsType {
			t := c.templateArgType(sc, a, body)
			if isErr(t) {
				return tErr
			}
			types[i] = t
		} else {
			v, ok := c.templateArgInt(sc, a, body, "a template value argument")
			if !ok {
				return tErr
			}
			vals[i], haveVal[i] = v, true
		}
	}
	scratch := newBody()
	for i, p := range params {
		switch {
		case p.IsType && types[i] == nil:
			if p.DefaultType == nil {
				c.errorf(diag.CodeBadType, sp, "'%s' needs a template argument for '%s'", tm.name, nameOf(p))
				return tErr
			}
			bs := c.bindTemplateScope(tm.scope, params, types, vals, haveVal)
			types[i] = c.resolveTypeExpr(bs, p.DefaultType, scratch)
		case !p.IsType && !haveVal[i]:
			if p.DefaultValue == nil {
				c.errorf(diag.CodeBadType, sp, "'%s' needs a template argument for '%s'", tm.name, nameOf(p))
				return tErr
			}
			bs := c.bindTemplateScope(tm.scope, params, types, vals, haveVal)
			v, ok := c.newCtx(bs, scratch).constIntExpr(p.DefaultValue, "a template default")
			if !ok {
				return tErr
			}
			vals[i], haveVal[i] = v, true
		}
	}
	var kb strings.Builder
	kb.WriteString("T" + tm.name + itoa(c.ids2(tm)))
	for i := range params {
		kb.WriteString(",")
		if types[i] != nil {
			kb.WriteString(c.typeKey(types[i]))
		} else {
			kb.WriteString(itoa64(vals[i]))
		}
	}
	key := kb.String()
	if t, ok := c.instCache[key].(layout.Type); ok {
		return t
	}
	if c.curDepth()+1 > c.opts.MaxInstantiationDepth {
		c.errorf(diag.CodeLimit, sp, "template instantiation of '%s' is nested more than %d levels deep", tm.name, c.opts.MaxInstantiationDepth)
		return tErr
	}
	if c.instCount++; c.instCount > c.opts.MaxTemplateInstantiations {
		c.errorf(diag.CodeLimit, sp, "more than %d distinct template instantiations (Limits.MaxTemplateInstantiations); use fewer distinct template arguments", c.opts.MaxTemplateInstantiations)
		return tErr
	}
	name := tm.name + "<" + c.describeArgs(types, vals, haveVal) + ">"
	frame := &instFrame{site: sp, describe: name, parent: c.inst, depth: c.curDepth() + 1}
	saved := c.inst
	c.inst = frame
	bs := c.bindTemplateScope(tm.scope, params, types, vals, haveVal)
	c.preCache = key
	ts, st := c.buildStruct(nil, tm.decl, name, types, bs)
	st.Template = tm.decl
	st.Args = types
	c.inst = saved
	c.instCache[key] = ts.Type
	return ts.Type
}

func (c *checker) ids2(tm *structTemplate) int {
	if id, ok := c.ids[tm]; ok {
		return id
	}
	c.ids[tm] = len(c.ids)
	return c.ids[tm]
}

func nameOf(p *syntax.TemplateParam) string {
	if p.Name == nil {
		return "?"
	}
	return p.Name.Text
}
