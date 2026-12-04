package sema

import (
	"recursiveai.org/go/oneshader/internal/core"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

// declareFunc declares a free function or an out-of-class method definition and checks its body in
// order, so a body sees only what was declared before it. Struct methods are declared by completeStruct,
// which checks their bodies once every member is declared.
func (c *checker) declareFunc(sc *scope, fd *syntax.FuncDecl, owner *Struct) *Func {
	f := c.declareFuncSig(sc, fd, owner)
	if f != nil && fd.Body != nil && f.tmpl == nil {
		c.checkBody(f)
	}
	return f
}

func (c *checker) declareFuncSig(sc *scope, fd *syntax.FuncDecl, owner *Struct) *Func {
	if len(fd.Name.Parts) == 0 {
		return nil
	}
	name := fd.Name.Last()
	nameSpan := fd.Name.Parts[len(fd.Name.Parts)-1].Span
	target := sc
	if len(fd.Name.Parts) > 1 {
		prefix := syntax.QualifiedName{Global: fd.Name.Global, Parts: fd.Name.Parts[:len(fd.Name.Parts)-1]}
		switch s := c.lookupQualified(sc, prefix, true).(type) {
		case *TypeSym:
			if s.Struct != nil {
				owner, target = s.Struct, s.Struct.scope
			}
		case *Namespace:
			target = s.scope
		}
		if target == sc {
			c.errorf(core.SemUndeclared, fd.Name.Parts[0].Span, "'%s' is not declared; it must name a struct or namespace", prefix.String())
			return nil
		}
	}
	if len(fd.TemplateParams) > 0 {
		f := &Func{Name: name, Decl: fd, Owner: owner, scope: target, nameSpan: nameSpan, declared: true,
			tmpl: &funcTemplate{decl: fd, scope: target, params: fd.TemplateParams, owner: owner}}
		c.addToSet(target, f, nameSpan, true)
		return f
	}
	f := c.buildFunc(target, fd, owner, name)
	if f == nil {
		return nil
	}
	if fd.Mods&syntax.ModStatic != 0 {
		f.Static = true
	}
	if ex := c.addToSet(target, f, nameSpan, false); ex != nil {
		return ex
	}
	return nil
}

// addToSet adds f to the overload set of its name in sc. It returns the function to use: f, or an earlier
// prototype that f completes.
func (c *checker) addToSet(sc *scope, f *Func, nameSpan core.Span, isTemplate bool) *Func {
	existing := sc.local(f.Name)
	var set *FuncSet
	switch e := existing.(type) {
	case nil:
		set = &FuncSet{Name: f.Name}
		sc.declare(f.Name, set)
	case *FuncSet:
		set = e
	default:
		if !(sc.strct != nil && f.Owner != nil && f.Name == f.Owner.Type.Name) {
			c.errorf(core.SemRedefinition, nameSpan, "'%s' is already declared in this scope as something other than a function", f.Name)
			return nil
		}
		set = &FuncSet{Name: f.Name}
		sc.declare(f.Name, set)
	}
	if !isTemplate {
		for _, ex := range set.Funcs {
			if ex.tmpl != nil || !sameParams(ex, f) {
				continue
			}
			hasBody := f.Decl != nil && f.Decl.Body != nil
			if ex.defined || (ex.Decl != nil && ex.Decl.Body != nil) {
				if hasBody {
					c.errorf(core.SemRedefinition, nameSpan, "function '%s' is already defined with these parameters; remove one definition or change the parameter types", f.Name)
				}
				return ex
			}
			if hasBody {
				ex.Decl, ex.Params, ex.scope, ex.nameSpan = f.Decl, f.Params, f.scope, nameSpan
				ex.Static = ex.Static || f.Static
			}
			return ex
		}
	}
	set.Funcs = append(set.Funcs, f)
	if f.Owner != nil {
		if f.Owner.Methods == nil {
			f.Owner.Methods = map[string]*FuncSet{}
		}
		f.Owner.Methods[f.Name] = set
	}
	c.allFuncs = append(c.allFuncs, f)
	return f
}

func sameParams(a, b *Func) bool {
	if len(a.Params) != len(b.Params) {
		return false
	}
	for i := range a.Params {
		if !layout.Equal(a.Params[i].Type, b.Params[i].Type) {
			return false
		}
	}
	return true
}

// buildFunc resolves a function's signature in scope sc.
func (c *checker) buildFunc(sc *scope, fd *syntax.FuncDecl, owner *Struct, name string) *Func {
	f := &Func{Name: name, Decl: fd, Owner: owner, scope: sc, declared: true}
	if n := len(fd.Name.Parts); n > 0 {
		f.nameSpan = fd.Name.Parts[n-1].Span
	}
	switch {
	case fd.ReturnType != nil:
		f.Ret = c.resolveTypeExpr(sc, fd.ReturnType, c.initBody)
	case owner != nil:
		f.Ret = owner.Type
	default:
		f.Ret = tVoid
	}
	seen := map[string]bool{}
	for _, p := range fd.Params {
		t := c.resolveTypeExpr(sc, p.Type, c.initBody)
		if len(p.Dims) > 0 {
			t = c.applyDims(sc, t, p.Dims, c.initBody, p.Span())
		}
		if t.Kind() == layout.KindVoid {
			if p.Name == nil && len(fd.Params) == 1 {
				continue
			}
			sp := p.Span()
			if p.Name != nil {
				sp = p.Name.Span
			}
			c.errorf(core.SemBadVariable, sp, "a parameter cannot have type void")
			t = tErr
		}
		v := &Var{Type: t, Kind: VarParam, Mods: p.Mods, Func: f, Span: p.Span()}
		if p.Name != nil {
			v.Name, v.Span = p.Name.Text, p.Name.Span
			if seen[v.Name] {
				c.errorf(core.SemRedefinition, p.Name.Span, "parameter '%s' is already declared; give each parameter a different name", v.Name)
			}
			seen[v.Name] = true
		}
		if p.Default != nil && !isErr(t) {
			// A default argument is checked where the function is declared; the caller lowers it from there.
			v.Init = p.Default
			c.newCtx(sc, c.initBody).initializer(p.Default, t, nil)
		}
		f.Params = append(f.Params, v)
	}
	return f
}

func (c *checker) queueBody(f *Func, frame *instFrame) {
	c.work = append(c.work, func() {
		saved := c.inst
		c.inst = frame
		c.checkBody(f)
		c.inst = saved
	})
}

// checkBody checks a function's body.
func (c *checker) checkBody(f *Func) {
	if f.Decl == nil || f.Decl.Body == nil || f.Body != nil {
		return
	}
	fc := &fnCtx{c: c, fn: f, body: newBody(), ret: f.Ret}
	f.Body = fc.body
	f.defined = true
	bs := newScope(f.scope)
	bs.fn = f
	fc.sc = bs
	if f.Owner != nil && !f.Static {
		fc.this = f.Owner
	}
	for _, p := range f.Params {
		if p.Name == "" {
			continue
		}
		if _, dup := bs.names[p.Name]; !dup {
			bs.declare(p.Name, p)
		}
	}
	c.info.Funcs = append(c.info.Funcs, f)
	fc.stmts(f.Decl.Body.Stmts)
	if !isErr(f.Ret) && f.Ret.Kind() != layout.KindVoid && f.Decl.ReturnType != nil && !terminatesList(f.Decl.Body.Stmts) {
		c.errorf(core.SemMissingReturn, f.nameSpan, "function '%s' returns '%s' but not every path returns a value; add a return at the end", f.Name, f.Ret.String())
	}
}

// terminatesList reports whether control cannot fall off the end of the statements.
func terminatesList(ss []syntax.Stmt) bool {
	for _, s := range ss {
		if terminates(s) {
			return true
		}
	}
	return false
}

func terminates(s syntax.Stmt) bool {
	switch x := s.(type) {
	case *syntax.ReturnStmt, *syntax.DiscardStmt:
		return true
	case *syntax.BlockStmt:
		return terminatesList(x.Stmts)
	case *syntax.IfStmt:
		return x.Else != nil && terminates(x.Then) && terminates(x.Else)
	case *syntax.WhileStmt:
		return isTrueLiteral(x.Cond) && !hasBreak(x.Body, 0)
	case *syntax.ForStmt:
		return (x.Cond == nil || isTrueLiteral(x.Cond)) && !hasBreak(x.Body, 0)
	case *syntax.DoWhileStmt:
		return terminates(x.Body) || (isTrueLiteral(x.Cond) && !hasBreak(x.Body, 0))
	case *syntax.SwitchStmt:
		hasDefault := false
		for _, sec := range x.Sections {
			for _, l := range sec.Labels {
				if l.IsDefault {
					hasDefault = true
				}
			}
		}
		if !hasDefault {
			return false
		}
		for i, sec := range x.Sections {
			if hasBreakList(sec.Stmts, 0) {
				return false
			}
			if i == len(x.Sections)-1 && !terminatesList(sec.Stmts) {
				return false
			}
		}
		// Every section ends in a terminator or falls through to one that does.
		for _, sec := range x.Sections {
			if len(sec.Stmts) > 0 && !terminatesList(sec.Stmts) {
				return false
			}
		}
		return true
	}
	return false
}

func isTrueLiteral(e syntax.Expr) bool {
	for {
		p, ok := e.(*syntax.ParenExpr)
		if !ok {
			break
		}
		e = p.X
	}
	l, ok := e.(*syntax.LiteralExpr)
	if !ok {
		return false
	}
	return (l.Kind == syntax.LiteralBool && l.Text == "true") || (l.Kind == syntax.LiteralInt && l.Uint != 0)
}

// hasBreak reports whether s contains a break that leaves the enclosing loop or switch (not one inside a
// nested loop or switch).
func hasBreak(s syntax.Stmt, depth int) bool {
	if depth > 128 {
		return true
	}
	switch x := s.(type) {
	case *syntax.BreakStmt:
		return true
	case *syntax.BlockStmt:
		return hasBreakList(x.Stmts, depth+1)
	case *syntax.IfStmt:
		return hasBreak(x.Then, depth+1) || (x.Else != nil && hasBreak(x.Else, depth+1))
	}
	return false
}

func hasBreakList(ss []syntax.Stmt, depth int) bool {
	for _, s := range ss {
		if hasBreak(s, depth) {
			return true
		}
	}
	return false
}
