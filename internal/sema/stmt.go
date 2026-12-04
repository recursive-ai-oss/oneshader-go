package sema

import (
	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

func (fc *fnCtx) stmts(ss []syntax.Stmt) {
	for _, s := range ss {
		if fc.c.bag.Stopped() {
			return
		}
		fc.stmt(s)
	}
}

func (fc *fnCtx) push() *scope {
	old := fc.sc
	fc.sc = newScope(old)
	return old
}

func (fc *fnCtx) pop(old *scope) { fc.sc = old }

func (fc *fnCtx) stmtAttrs(attrs []*syntax.Attribute) {
	for _, a := range attrs {
		switch attrName(a) {
		case "unroll", "loop", "branch", "flatten", "forcecase", "call", "fastopt", "allow_uav_condition":
			if len(a.Args) > 0 && attrName(a) == "unroll" {
				fc.attrInt(a, 0, 0, 1)
			}
		default:
			fc.c.unknownAttr(a, "statement")
		}
	}
}

func (fc *fnCtx) stmt(s syntax.Stmt) {
	c := fc.c
	switch x := s.(type) {
	case *syntax.BlockStmt:
		fc.stmtAttrs(x.Attrs)
		old := fc.push()
		fc.stmts(x.Stmts)
		fc.pop(old)
	case *syntax.ExprStmt:
		fc.stmtAttrs(x.Attrs)
		fc.expr(x.X)
	case *syntax.DeclStmt:
		fc.declStmt(x)
	case *syntax.IfStmt:
		fc.stmtAttrs(x.Attrs)
		fc.condition(x.Cond)
		fc.scoped(x.Then)
		if x.Else != nil {
			fc.scoped(x.Else)
		}
	case *syntax.WhileStmt:
		fc.stmtAttrs(x.Attrs)
		fc.condition(x.Cond)
		fc.loops++
		fc.scoped(x.Body)
		fc.loops--
	case *syntax.DoWhileStmt:
		fc.stmtAttrs(x.Attrs)
		fc.loops++
		fc.scoped(x.Body)
		fc.loops--
		fc.condition(x.Cond)
	case *syntax.ForStmt:
		fc.stmtAttrs(x.Attrs)
		old := fc.push()
		if x.Init != nil {
			fc.stmt(x.Init)
		}
		if x.Cond != nil {
			fc.condition(x.Cond)
		}
		if x.Step != nil {
			fc.expr(x.Step)
		}
		fc.loops++
		fc.scoped(x.Body)
		fc.loops--
		fc.pop(old)
	case *syntax.SwitchStmt:
		fc.stmtAttrs(x.Attrs)
		fc.switchStmt(x)
	case *syntax.BreakStmt:
		if fc.loops == 0 && fc.switches == 0 {
			c.errorf(diag.CodeBadJump, x.Span(), "'break' is only allowed inside a loop or a switch")
		}
	case *syntax.ContinueStmt:
		if fc.loops == 0 {
			c.errorf(diag.CodeBadJump, x.Span(), "'continue' is only allowed inside a loop")
		}
	case *syntax.DiscardStmt:
		if fc.fn != nil {
			fc.fn.discards = append(fc.fn.discards, x.Span())
		}
	case *syntax.ReturnStmt:
		fc.returnStmt(x)
	}
}

func (fc *fnCtx) scoped(s syntax.Stmt) {
	old := fc.push()
	fc.stmt(s)
	fc.pop(old)
}

// condition checks a condition expression: a bool or a scalar number.
func (fc *fnCtx) condition(e syntax.Expr) {
	op := fc.expr(e)
	if op.bad() {
		return
	}
	k, _, _, _ := shapeOf(op.t)
	if k != shScalar {
		fc.c.errorf(diag.CodeTypeMismatch, e.Span(), "a condition must be a bool or a scalar number, not '%s'", op.t.String())
	}
}

func (fc *fnCtx) returnStmt(x *syntax.ReturnStmt) {
	c := fc.c
	void := fc.ret == nil || fc.ret.Kind() == layout.KindVoid
	if x.Value == nil {
		if !void && !isErr(fc.ret) {
			c.errorf(diag.CodeBadReturn, x.Span(), "this function returns '%s'; return a value", fc.ret.String())
		}
		return
	}
	op := fc.expr(x.Value)
	if void {
		c.errorf(diag.CodeBadReturn, x.Value.Span(), "this function returns void, so it cannot return a value; remove the value or change the return type")
		return
	}
	if il, ok := x.Value.(*syntax.InitListExpr); ok {
		fc.initList(il, fc.ret)
		return
	}
	fc.convertTo(x.Value, op, fc.ret)
}

func (fc *fnCtx) switchStmt(x *syntax.SwitchStmt) {
	c := fc.c
	sel := fc.expr(x.Selector)
	if !sel.bad() && !isIntegerLike(sel.t, false) && !isEnumType(sel.t) || (!sel.bad() && numComponents(sel.t) != 1) {
		c.errorf(diag.CodeTypeMismatch, x.Selector.Span(), "a switch needs an integer selector, not '%s'", sel.t.String())
	}
	fc.switches++
	seen := map[int64]bool{}
	hasDefault := false
	for _, sec := range x.Sections {
		for _, l := range sec.Labels {
			if l.IsDefault {
				if hasDefault {
					c.errorf(diag.CodeRedefinition, l.Span(), "a switch can have only one default label")
				}
				hasDefault = true
				continue
			}
			if l.Value == nil {
				continue
			}
			v, ok := fc.constIntExpr(l.Value, "a case label")
			if !ok {
				continue
			}
			if seen[v] {
				c.errorf(diag.CodeRedefinition, l.Value.Span(), "case %d appears twice in this switch", v)
			}
			seen[v] = true
		}
		old := fc.push()
		fc.stmts(sec.Stmts)
		fc.pop(old)
	}
	fc.switches--
}

// declStmt checks a declaration in statement position.
func (fc *fnCtx) declStmt(x *syntax.DeclStmt) {
	c := fc.c
	switch d := x.Decl.(type) {
	case *syntax.VarDecl:
		fc.localVar(d)
	case *syntax.StructDecl:
		c.declareStruct(fc.sc, d)
	case *syntax.EnumDecl:
		c.declareEnum(fc.sc, d, fc.body)
	case *syntax.TypedefDecl:
		c.declareTypedef(fc.sc, d, fc.body)
	case *syntax.FuncDecl:
		sp := d.Span()
		if n := len(d.Name.Parts); n > 0 {
			sp = d.Name.Parts[n-1].Span
		}
		c.errorf(diag.CodeUnsupported, sp, "functions cannot be declared inside another function; move this function to file scope")
	case *syntax.PragmaDecl:
		c.pragma(d)
	case *syntax.UsingDecl:
		c.using(fc.sc, d)
	}
}

func (fc *fnCtx) localVar(d *syntax.VarDecl) {
	c := fc.c
	base := c.resolveTypeExpr(fc.sc, d.Type, fc.body)
	for _, dc := range d.Declarators {
		if dc.Name == nil {
			continue
		}
		t := c.applyDims(fc.sc, base, dc.Dims, fc.body, dc.Name.Span)
		name := dc.Name.Text
		if t.Kind() == layout.KindVoid {
			c.errorf(diag.CodeBadVariable, dc.Name.Span, "variable '%s' cannot have type void", name)
			t = tErr
		}
		v := &Var{Name: name, Type: t, Kind: VarLocal, Mods: d.Mods, Span: dc.Name.Span, Decl: dc, Init: dc.Init, Func: fc.fn}
		if prev := fc.sc.local(name); prev != nil {
			c.errorf(diag.CodeRedefinition, dc.Name.Span, "'%s' is already declared in this scope; use another name", name)
		} else {
			// Declare before the initializer is checked only after it: "int a = a;" refers to an outer a.
		}
		if dc.Init != nil {
			fc.initializer(dc.Init, t, v)
		}
		if fc.sc.local(name) == nil {
			fc.sc.declare(name, v)
		}
		fc.body.Decls[dc] = v
		fc.body.Locals = append(fc.body.Locals, v)
	}
}
