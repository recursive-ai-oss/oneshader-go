package lower

import (
	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

type loopCtx struct{ brk, cont *ir.Block }

// fn is the state of lowering one function body.
type fn struct {
	l      *lowerer
	sf     *sema.Func
	body   *sema.Body
	f      *ir.Func
	b      *ir.Builder
	vars   map[*sema.Var]ir.Value
	this   ir.Value
	ret    *ir.Type
	loop   []loopCtx
	cur0   *ir.Block          // the block a function that falls off its end is in
	nuVars map[*sema.Var]bool // locals holding a NonUniformResourceIndex value
	nest   int                // structured nesting depth (if, loops, switch) of the statement being lowered
	// nestOf is the nesting depth where a rebindable resource variable was declared.
	nestOf map[*sema.Var]int
	// rigid counts the enclosing loops and switches; a resource variable can be rebound inside an if (the
	// bindings merge at its end) but not inside these. rigidOf is the count where the variable was declared.
	rigid   int
	rigidOf map[*sema.Var]int
	// hvars lists the local resource variables in declaration order; sels holds those bound to a selection.
	hvars []*sema.Var
	sels  map[*sema.Var]*resSel
}

// funcFor returns the IR function of a front-end function, scheduling its body.
func (l *lowerer) funcFor(sf *sema.Func) *ir.Func {
	if f, ok := l.funcs[sf]; ok {
		return f
	}
	ret := l.ts.Void
	if sf.Ret != nil {
		ret = l.irType(sf.Ret)
	}
	var ps []*ir.Param
	if sf.Owner != nil && !sf.Static {
		ps = append(ps, &ir.Param{Name: "this", Ty: l.ts.Pointer(ir.SpaceFunction, l.irType(sf.Owner.Type))})
	}
	for _, p := range sf.Params {
		t := l.irType(p.Type)
		if pt := l.handleParamType(p.Type); pt != nil {
			t = pt
		} else if p.Mods&syntax.ModOut != 0 {
			t = l.ts.Pointer(ir.SpaceFunction, t)
		}
		ps = append(ps, &ir.Param{Name: p.Name, Ty: t})
	}
	name := sf.Name
	if sf.Owner != nil {
		name = sf.Owner.Type.Name + "." + name
	}
	f := l.m.AddFunc(l.uniqueName(name), ret, ps...)
	l.funcs[sf] = f
	l.pending = append(l.pending, sf)
	return f
}

func (l *lowerer) uniqueName(n string) string {
	if l.funcNames == nil {
		l.funcNames = map[string]bool{}
	}
	for ; l.funcSeen < len(l.m.Funcs); l.funcSeen++ { // entry wrappers are added outside uniqueName
		l.funcNames[l.m.Funcs[l.funcSeen].Name] = true
	}
	taken := func(s string) bool { return l.funcNames[s] }
	if !taken(n) {
		return n
	}
	// Names are never freed, so every suffix below the last one used for n is still taken: resume there.
	// Starting at 2 each time made twenty thousand instances of one template quadratic.
	if l.suffix == nil {
		l.suffix = map[string]int{}
	}
	i := l.suffix[n]
	if i < 2 {
		i = 2
	}
	for ; ; i++ {
		c := n + "." + itoa(i)
		if !taken(c) {
			l.suffix[n] = i
			return c
		}
	}
}

func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	var b [20]byte
	p := len(b)
	for i > 0 {
		p--
		b[p] = byte('0' + i%10)
		i /= 10
	}
	return string(b[p:])
}

func (l *lowerer) newFn(sf *sema.Func, f *ir.Func) *fn {
	fc := &fn{l: l, sf: sf, body: sf.Body, f: f, b: l.newBuilder(), vars: map[*sema.Var]ir.Value{}, ret: f.Ret}
	if sf.Decl != nil && sf.Decl.Mods&syntax.ModPrecise != 0 {
		fc.b.Precise = true // a precise function marks all its arithmetic
	}
	if sf.Decl != nil {
		f.Pos = pos(sf.Decl.Span())
	}
	fc.b.SetFunc(f)
	fc.b.SetBlock(f.NewBlock("entry"))
	return fc
}

// lowerFunc fills in the body of a scheduled function.
func (l *lowerer) lowerFunc(sf *sema.Func) {
	f := l.funcs[sf]
	if sf.Body == nil || sf.Decl == nil || sf.Decl.Body == nil {
		l.fail(core0(sf), "function '%s' has no body", sf.Name)
		return
	}
	fc := l.newFn(sf, f)
	pi := 0
	if sf.Owner != nil && !sf.Static {
		fc.this = f.Params[0]
		pi = 1
	}
	for i, p := range sf.Params {
		ip := f.Params[pi+i]
		if p.Mods&syntax.ModOut != 0 || l.handleParamType(p.Type) != nil {
			fc.vars[p] = ip
			continue
		}
		a := fc.alloca(ip.Ty, p.Name)
		fc.b.Store(a, ip)
		fc.vars[p] = a
	}
	fc.block(sf.Decl.Body)
	fc.cur0 = fc.b.B
	fc.endFunction()
	l.builderErr(fc.b)
}

// endFunction terminates the current block if control can fall off the end.
func (fc *fn) endFunction() {
	for _, blk := range fc.f.Blocks {
		if blk.Terminator() != nil {
			continue
		}
		fc.b.SetBlock(blk)
		if fc.ret.Kind == ir.KVoid {
			fc.b.Ret(nil)
		} else if blk == fc.cur0 {
			fc.b.Ret(fc.l.m.Undef(fc.ret))
		} else {
			fc.b.Unreachable()
		}
	}
	orderBlocks(fc.f)
}

// orderBlocks puts blocks in reverse postorder so every block follows its dominator; unreachable blocks
// keep their relative order at the end.
func orderBlocks(f *ir.Func) {
	seen := map[*ir.Block]bool{}
	var post []*ir.Block
	type frame struct {
		b *ir.Block
		i int
	}
	stack := []frame{{f.Blocks[0], 0}}
	seen[f.Blocks[0]] = true
	for len(stack) > 0 {
		t := &stack[len(stack)-1]
		succ := t.b.Successors()
		if t.i < len(succ) {
			s := succ[t.i]
			t.i++
			if !seen[s] {
				seen[s] = true
				stack = append(stack, frame{s, 0})
			}
			continue
		}
		post = append(post, t.b)
		stack = stack[:len(stack)-1]
	}
	out := make([]*ir.Block, 0, len(f.Blocks))
	for i := len(post) - 1; i >= 0; i-- {
		out = append(out, post[i])
	}
	for _, b := range f.Blocks {
		if !seen[b] {
			out = append(out, b)
		}
	}
	f.Blocks = out
}

// dead starts a fresh block after a terminator so following (unreachable) code has somewhere to go.
func (fc *fn) dead() {
	fc.b.SetBlock(fc.b.NewBlock("dead"))
}

func (fc *fn) term() bool { return fc.b.B.Terminator() != nil }

func (fc *fn) block(s syntax.Stmt) {
	if s == nil || fc.b.Err() != nil {
		return
	}
	if sp := s.Span(); sp.Line != 0 {
		fc.b.Pos = pos(sp)
	}
	switch x := s.(type) {
	case *syntax.BlockStmt:
		for _, st := range x.Stmts {
			fc.block(st)
		}
	case *syntax.DeclStmt:
		fc.declStmt(x)
	case *syntax.ExprStmt:
		fc.stmtExpr(x.X)
	case *syntax.ReturnStmt:
		fc.returnStmt(x)
	case *syntax.IfStmt:
		fc.ifStmt(x)
	case *syntax.ForStmt:
		fc.forStmt(x)
	case *syntax.WhileStmt:
		fc.whileStmt(x)
	case *syntax.DoWhileStmt:
		fc.doWhile(x)
	case *syntax.SwitchStmt:
		fc.switchStmt(x)
	case *syntax.BreakStmt:
		if n := len(fc.loop); n > 0 {
			fc.b.Br(fc.loop[n-1].brk)
			fc.dead()
		}
	case *syntax.ContinueStmt:
		for i := len(fc.loop) - 1; i >= 0; i-- {
			if fc.loop[i].cont != nil {
				fc.b.Br(fc.loop[i].cont)
				fc.dead()
				break
			}
		}
	case *syntax.DiscardStmt:
		fc.b.Kill()
		fc.dead()
	case *syntax.EmptyStmt:
	default:
		fc.l.fail(s.Span(), "unsupported statement")
	}
}

func core0(sf *sema.Func) (sp coreSpan) {
	if sf.Decl != nil {
		return sf.Decl.Span()
	}
	return
}

func (fc *fn) declStmt(x *syntax.DeclStmt) {
	vd, ok := x.Decl.(*syntax.VarDecl)
	if !ok {
		return
	}
	for _, dc := range vd.Declarators {
		v := fc.body.Decls[dc]
		if v == nil {
			continue
		}
		t := fc.l.irType(v.Type)
		if v.Mods&syntax.ModStatic != 0 {
			g := fc.l.m.AddGlobal(fc.sf.Name+"."+v.Name, ir.SpacePrivate, t)
			// A static local keeps its value between calls and starts at its constant initializer, or at zero.
			var cv *sema.ConstValue
			if dc.Init != nil {
				cv = fc.body.Consts[dc.Init]
			}
			switch {
			case v.Const != nil:
				g.Init = fc.l.constOf(t, v.Const)
			case cv != nil:
				g.Init = fc.l.constOf(t, cv)
			default:
				g.Init = fc.l.zero(t)
			}
			fc.vars[v] = g
			continue
		}
		if fc.l.handleParamType(v.Type) != nil {
			if fc.nestOf == nil {
				fc.nestOf = map[*sema.Var]int{}
			}
			fc.nestOf[v] = fc.nest
			if fc.rigidOf == nil {
				fc.rigidOf = map[*sema.Var]int{}
			}
			fc.rigidOf[v] = fc.rigid
			fc.hvars = append(fc.hvars, v)
		}
		if _, isRes := v.Type.(*layout.ResourceType); isRes {
			if dc.Init != nil {
				fc.bindHandle(v, dc.Init)
			}
			continue
		}
		if _, isSmp := v.Type.(*layout.SamplerType); isSmp {
			if dc.Init != nil {
				fc.bindHandle(v, dc.Init)
			}
			continue
		}
		a := fc.alloca(t, v.Name)
		fc.vars[v] = a
		if dc.Init != nil {
			fc.noteNonUniform(v, dc.Init)
			was := fc.b.Precise
			fc.b.Precise = v.Mods&syntax.ModPrecise != 0
			fc.b.Store(a, fc.initValue(dc.Init, v.Type))
			fc.b.Precise = was
		} else {
			fc.b.Store(a, fc.l.m.Null(t))
		}
	}
}

func (fc *fn) returnStmt(x *syntax.ReturnStmt) {
	if x.Value == nil {
		fc.b.Ret(nil)
	} else {
		fc.b.Ret(fc.rv(x.Value))
	}
	fc.dead()
}

func (fc *fn) newBlock(n string) *ir.Block { return fc.b.NewBlock(n) }

func hintOf(attrs []*syntax.Attribute, loop bool) ir.Hint {
	for _, a := range attrs {
		if len(a.Name.Parts) != 1 {
			continue
		}
		switch a.Name.Parts[0].Text {
		case "unroll":
			return ir.HintUnroll
		case "loop":
			return ir.HintDontUnroll
		case "flatten":
			return ir.HintFlatten
		case "branch":
			return ir.HintDontFlatten
		}
	}
	return ir.HintNone
}

func (fc *fn) ifStmt(x *syntax.IfStmt) {
	fc.nest++
	defer func() { fc.nest-- }()
	c := fc.rvAs(x.Cond, layout.Scalar(layout.Bool))
	then, merge := fc.newBlock("then"), fc.newBlock("endif")
	els := merge
	if x.Else != nil {
		els = fc.newBlock("else")
	}
	// Resource variables rebound in a branch name, after the if, whichever resource the branch taken chose.
	nh := len(fc.hvars)
	var before, afterThen []*resSel
	var slot ir.Value
	if nh > 0 {
		before = fc.snapshot(nh)
		slot = fc.condSlot(c)
	}
	fc.b.Selection(merge, hintOf(x.Attrs, false))
	fc.b.CondBr(c, then, els)
	fc.b.SetBlock(then)
	fc.block(x.Then)
	thenEnds := fc.term()
	if !thenEnds {
		fc.b.Br(merge)
	}
	afterElse := before
	elseEnds := false
	if nh > 0 {
		afterThen = fc.snapshot(nh)
		fc.restore(before)
	}
	if x.Else != nil {
		fc.b.SetBlock(els)
		fc.block(x.Else)
		elseEnds = fc.term()
		if !elseEnds {
			fc.b.Br(merge)
		}
		if nh > 0 {
			afterElse = fc.snapshot(nh)
		}
	}
	fc.b.SetBlock(merge)
	for i := 0; i < nh; i++ {
		var m *resSel
		switch {
		case thenEnds && elseEnds:
			continue
		case thenEnds:
			m = afterElse[i]
		case elseEnds:
			m = afterThen[i]
		default:
			m = fc.mergeSel(slot, afterThen[i], afterElse[i])
		}
		fc.setBinding(fc.hvars[i], m)
	}
}

// loopShape lowers header/condition/body/continue blocks shared by the loops.
func (fc *fn) loopShape(attrs []*syntax.Attribute, cond syntax.Expr, body syntax.Stmt, step syntax.Expr, bodyFirst bool) {
	fc.nest++
	fc.rigid++
	defer func() { fc.nest--; fc.rigid-- }()
	header, condB, bodyB, cont, merge := fc.newBlock("loop"), fc.newBlock("cond"), fc.newBlock("body"), fc.newBlock("cont"), fc.newBlock("endloop")
	fc.b.Br(header)
	fc.b.SetBlock(header)
	fc.b.Loop(merge, cont, hintOf(attrs, true))
	if bodyFirst {
		fc.b.Br(bodyB)
	} else {
		fc.b.Br(condB)
	}
	if !bodyFirst {
		fc.b.SetBlock(condB)
		if cond != nil {
			fc.b.CondBr(fc.rvAs(cond, layout.Scalar(layout.Bool)), bodyB, merge)
		} else {
			fc.b.Br(bodyB)
		}
	}
	fc.b.SetBlock(bodyB)
	target := cont
	if bodyFirst {
		target = condB // continue in a do-while goes to the condition
	}
	fc.loop = append(fc.loop, loopCtx{merge, target})
	fc.block(body)
	fc.loop = fc.loop[:len(fc.loop)-1]
	if !fc.term() {
		fc.b.Br(target)
	}
	if bodyFirst {
		fc.b.SetBlock(condB)
		fc.b.CondBr(fc.rvAs(cond, layout.Scalar(layout.Bool)), cont, merge)
	}
	fc.b.SetBlock(cont)
	if step != nil {
		fc.stmtExpr(step)
	}
	fc.b.Br(header)
	fc.b.SetBlock(merge)
}

func (fc *fn) forStmt(x *syntax.ForStmt) {
	if x.Init != nil {
		fc.block(x.Init)
	}
	fc.loopShape(x.Attrs, x.Cond, x.Body, x.Step, false)
}

func (fc *fn) whileStmt(x *syntax.WhileStmt) { fc.loopShape(x.Attrs, x.Cond, x.Body, nil, false) }

func (fc *fn) doWhile(x *syntax.DoWhileStmt) { fc.loopShape(x.Attrs, x.Cond, x.Body, nil, true) }

func (fc *fn) switchStmt(x *syntax.SwitchStmt) {
	fc.nest++
	fc.rigid++
	defer func() { fc.nest--; fc.rigid-- }()
	sel := fc.rv(x.Selector)
	merge := fc.newBlock("endswitch")
	var def *ir.Block
	var vals []int64
	var targets []*ir.Block
	secBlocks := make([]*ir.Block, len(x.Sections))
	for i, s := range x.Sections {
		secBlocks[i] = fc.newBlock("case")
		for _, lb := range s.Labels {
			if lb.IsDefault {
				def = secBlocks[i]
				continue
			}
			if c := fc.body.Consts[lb.Value]; c != nil {
				vals = append(vals, intOf(c))
				targets = append(targets, secBlocks[i])
			}
		}
	}
	if def == nil {
		def = merge
	}
	fc.b.Selection(merge, ir.HintNone)
	fc.b.Switch(sel, def, vals, targets)
	// a switch's break leaves to merge; continue still belongs to an enclosing loop.
	fc.loop = append(fc.loop, loopCtx{brk: merge})
	for i, s := range x.Sections {
		fc.b.SetBlock(secBlocks[i])
		for _, st := range s.Stmts {
			fc.block(st)
		}
		if !fc.term() {
			if i+1 < len(x.Sections) {
				fc.b.Br(secBlocks[i+1])
			} else {
				fc.b.Br(merge)
			}
		}
	}
	fc.loop = fc.loop[:len(fc.loop)-1]
	fc.b.SetBlock(merge)
}

// alloca makes a function-space variable in the entry block, where the IR wants them.
func (fc *fn) alloca(t *ir.Type, name string) ir.Value {
	entry := fc.f.Blocks[0]
	n := len(entry.Insts)
	cur := fc.b.B
	fc.b.SetBlock(entry)
	a := fc.b.Alloca(t, name)
	fc.b.SetBlock(cur)
	if len(entry.Insts) > n {
		entry.Insts = entry.Insts[:n]
	}
	k := 0
	for k < len(entry.Insts) && entry.Insts[k].Op == ir.OpAlloca {
		k++
	}
	entry.Insts = append(entry.Insts, nil)
	copy(entry.Insts[k+1:], entry.Insts[k:])
	entry.Insts[k] = a
	return a
}
