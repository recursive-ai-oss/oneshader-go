package lower

import (
	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

// A resource variable names a binding, and the binding has to be known where the variable is used: SPIR-V
// cannot select or merge image or sampler values, and DXIL requires a unique global resource per handle.
// When a branch decides which resource a local variable names (Texture2D t = c ? a : b;, or an if/else that
// assigns it), the compiler keeps the decision as a tree of conditions over the candidate resources, and
// every use of the variable (a method call, an index, a call that passes it on) is lowered once per
// candidate under that candidate's condition. Derivative-taking calls such as Sample then run in
// control flow that depends on the condition, which is undefined for a condition that varies within a quad.

// maxSelLeaves bounds the candidates of one variable, so a chain of branches cannot grow the code of a use
// without limit.
const maxSelLeaves = 64

// resSel is a resource binding: a leaf (one resource pointer) or cond ? then : els.
type resSel struct {
	cond      ir.Value // a pointer to a bool holding the condition: the value itself may not dominate a later use
	then, els *resSel
	leaf      ir.Value
	n         int // leaves
}

func leafSel(p ir.Value) *resSel { return &resSel{leaf: p, n: 1} }

func selEqual(a, b *resSel) bool {
	if a == b {
		return true
	}
	if a == nil || b == nil || (a.cond == nil) != (b.cond == nil) {
		return false
	}
	if a.cond == nil {
		return a.leaf == b.leaf
	}
	return a.cond == b.cond && selEqual(a.then, b.then) && selEqual(a.els, b.els)
}

// mergeSel is c ? a : b; a nil side is an unassigned variable and leaves the other side as is.
func (fc *fn) mergeSel(c ir.Value, a, b *resSel) *resSel {
	switch {
	case a == nil:
		return b
	case b == nil || selEqual(a, b):
		return a
	}
	if a.n+b.n > maxSelLeaves {
		fc.l.refuse(fc.b.Pos, "a resource variable chosen by branches can name at most %d different resources; bind the resource in one place, or use an array or a bindless heap", maxSelLeaves)
		return a
	}
	return &resSel{cond: c, then: a, els: b, n: a.n + b.n}
}

// handleSel evaluates an expression denoting a resource, keeping a conditional as a selection.
func (fc *fn) handleSel(e syntax.Expr) *resSel {
	for {
		p, ok := e.(*syntax.ParenExpr)
		if !ok {
			break
		}
		e = p.X
	}
	switch x := e.(type) {
	case *syntax.CondExpr:
		if _, scalar := fc.tt(x.Cond).(*layout.ScalarType); scalar {
			c := fc.condSlot(fc.rvAs(x.Cond, layout.Scalar(layout.Bool)))
			a := fc.handleSel(x.Then)
			b := fc.handleSel(x.Else)
			return fc.mergeSel(c, a, b)
		}
	case *syntax.NameExpr:
		if v, ok := fc.body.Refs[x].(*sema.Var); ok {
			if s := fc.sels[v]; s != nil {
				return s
			}
		}
	}
	return leafSel(fc.handle(e))
}

// condSlot saves a branch condition where every later use of the selection can read it: the function's
// entry block holds the slot, and the store happens before the branch it decides.
func (fc *fn) condSlot(c ir.Value) ir.Value {
	slot := fc.alloca(fc.l.ts.Bool, "selc")
	fc.b.Store(slot, c)
	return slot
}

// binding returns what the local resource variable v names now, nil if nothing.
func (fc *fn) binding(v *sema.Var) *resSel {
	if s := fc.sels[v]; s != nil {
		return s
	}
	if p, ok := fc.vars[v]; ok {
		return leafSel(p)
	}
	return nil
}

func (fc *fn) setBinding(v *sema.Var, s *resSel) {
	switch {
	case s == nil:
		delete(fc.vars, v)
		delete(fc.sels, v)
	case s.cond == nil:
		fc.vars[v] = s.leaf
		delete(fc.sels, v)
	default:
		if fc.sels == nil {
			fc.sels = map[*sema.Var]*resSel{}
		}
		fc.sels[v] = s
		delete(fc.vars, v)
	}
}

// bindHandle makes the local resource variable v name the resource e denotes.
func (fc *fn) bindHandle(v *sema.Var, e syntax.Expr) {
	fc.setBinding(v, fc.handleSel(e))
}

// snapshot records the bindings of the first n tracked resource variables.
func (fc *fn) snapshot(n int) []*resSel {
	out := make([]*resSel, n)
	for i := 0; i < n; i++ {
		out[i] = fc.binding(fc.hvars[i])
	}
	return out
}

func (fc *fn) restore(s []*resSel) {
	for i, b := range s {
		fc.setBinding(fc.hvars[i], b)
	}
}

// selUse returns a resource variable with a selection binding that e uses directly: as the object of a
// method call, as an argument of a call, or as the indexed object. nil if e uses none.
func (fc *fn) selUse(e syntax.Expr) *sema.Var {
	named := func(x syntax.Expr) *sema.Var {
		for {
			p, ok := x.(*syntax.ParenExpr)
			if !ok {
				break
			}
			x = p.X
		}
		if n, ok := x.(*syntax.NameExpr); ok {
			if v, ok := fc.body.Refs[n].(*sema.Var); ok && fc.sels[v] != nil {
				return v
			}
		}
		return nil
	}
	switch x := e.(type) {
	case *syntax.CallExpr:
		if m, ok := x.Callee.(*syntax.MemberExpr); ok {
			if v := named(m.X); v != nil {
				return v
			}
		}
		for _, a := range x.Args {
			if v := named(a); v != nil {
				return v
			}
		}
	case *syntax.IndexExpr:
		return named(x.X)
	case *syntax.AssignExpr:
		t := x.Target
		for {
			p, ok := t.(*syntax.ParenExpr)
			if !ok {
				break
			}
			t = p.X
		}
		if ie, ok := t.(*syntax.IndexExpr); ok {
			return named(ie.X)
		}
	}
	return nil
}

// expandSel lowers e once for each resource v may name, in the branch where v names it.
func (fc *fn) expandSel(e syntax.Expr, v *sema.Var) ir.Value {
	tree := fc.sels[v]
	var tmp ir.Value
	var rt *ir.Type
	if t := fc.tt(e); t != nil {
		if it := fc.it(t); it.Kind != ir.KVoid {
			rt = it
			tmp = fc.alloca(rt, "sel")
		}
	}
	var walk func(s *resSel)
	walk = func(s *resSel) {
		if s.cond == nil {
			fc.setBinding(v, s)
			if val := fc.expr(e); val != nil && tmp != nil {
				fc.b.Store(tmp, val)
			}
			return
		}
		a, b, merge := fc.newBlock("selthen"), fc.newBlock("selelse"), fc.newBlock("endsel")
		fc.b.Selection(merge, ir.HintNone)
		fc.b.CondBr(fc.b.Load(s.cond), a, b)
		fc.b.SetBlock(a)
		walk(s.then)
		fc.b.Br(merge)
		fc.b.SetBlock(b)
		walk(s.els)
		fc.b.Br(merge)
		fc.b.SetBlock(merge)
	}
	walk(tree)
	fc.setBinding(v, tree)
	if tmp == nil {
		return nil
	}
	return fc.b.Load(tmp)
}
