package sema

import (
	"fmt"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/internal/core"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

type checker struct {
	bag    *diag.Bag
	opts   Options
	info   *Info
	global *scope
	ids    map[any]int
	// initBody receives annotations for global declarations and initializers.
	initBody *Body
	// work holds template bodies and instances waiting to be checked.
	work []func()
	// inst is the instantiation being checked, for the "instantiated from" note.
	inst        *instFrame
	last        diag.Diagnostic
	packing     layout.MatrixPacking
	allFuncs    []*Func
	instCache   map[string]any
	preCache    string
	instCount   int
	usedGlobals map[*Func][]*Var
	globalUses  map[*Var]bool
	enumSyms    []*enumSym
	silent      int
	specSeen    map[int]bool
}

type instFrame struct {
	depth    int
	site     diag.Span
	noted    bool
	parent   *instFrame
	describe string
}

// Check checks unit, reporting to bag, and returns what it learned. It never panics on malformed
// trees: the parser's Bad nodes are skipped.
func Check(unit *syntax.Unit, bag *diag.Bag, opts Options) *Info {
	if opts.MaxInstantiationDepth <= 0 {
		opts.MaxInstantiationDepth = 64
	}
	if opts.MaxTemplateInstantiations <= 0 {
		opts.MaxTemplateInstantiations = core.DefaultMaxTemplateInstantiations
	}
	if opts.MaxArrayBytes <= 0 {
		opts.MaxArrayBytes = core.DefaultMaxArrayBytes
	}
	c := &checker{bag: bag, opts: opts, ids: map[any]int{}, instCache: map[string]any{},
		usedGlobals: map[*Func][]*Var{}, globalUses: map[*Var]bool{}, packing: opts.DefaultMatrixPacking}
	c.info = &Info{Unit: unit, Opts: opts}
	c.initBody = newBody()
	c.info.Init = c.initBody
	c.global = newScope(nil)
	if unit != nil {
		c.declareDecls(c.global, unit.Decls, nil)
	}
	c.implicitGlobals()
	for len(c.work) > 0 && !bag.Stopped() {
		w := c.work[0]
		c.work = c.work[1:]
		w()
	}
	c.finish(unit)
	c.info.Packing = c.packing
	return c.info
}

// ---- diagnostics ----

func (c *checker) report(sev diag.Severity, code diag.Code, sp diag.Span, format string, args ...any) {
	if c.silent > 0 {
		return
	}
	msg := format
	if len(args) > 0 {
		msg = fmt.Sprintf(format, args...)
	}
	d := diag.Diagnostic{Severity: sev, Code: code, Message: msg, Span: sp}
	if d == c.last {
		return
	}
	c.last = d
	c.bag.Add(d)
	if sev == diag.Error && c.inst != nil && !c.inst.noted && c.inst.site.IsKnown() {
		c.inst.noted = true
		c.bag.Add(diag.Diagnostic{Severity: diag.Info, Code: diag.CodeInstantiation, Span: c.inst.site,
			Message: "while instantiating " + c.inst.describe})
	}
}

func (c *checker) errorf(code diag.Code, sp diag.Span, format string, args ...any) {
	c.report(diag.Error, code, sp, format, args...)
}

func (c *checker) warnf(code diag.Code, sp diag.Span, format string, args ...any) {
	c.report(diag.Warning, code, sp, format, args...)
}

// ---- declarations ----

// declareDecls declares and checks a list of declarations in order. owner is the struct whose members
// these are, nil at file and namespace level.
func (c *checker) declareDecls(sc *scope, decls []syntax.Decl, owner *Struct) {
	for _, d := range decls {
		c.declareDecl(sc, d, owner)
	}
}

func (c *checker) declareDecl(sc *scope, d syntax.Decl, owner *Struct) {
	switch x := d.(type) {
	case *syntax.PragmaDecl:
		c.pragma(x)
	case *syntax.UsingDecl:
		c.using(sc, x)
	case *syntax.NamespaceDecl:
		c.namespace(sc, x)
	case *syntax.StructDecl:
		c.declareStruct(sc, x)
	case *syntax.EnumDecl:
		c.declareEnum(sc, x, c.initBody)
	case *syntax.TypedefDecl:
		c.declareTypedef(sc, x, c.initBody)
	case *syntax.CBufferDecl:
		c.declareCBuffer(sc, x)
	case *syntax.VarDecl:
		c.declareGlobalVar(sc, x)
	case *syntax.FuncDecl:
		c.declareFunc(sc, x, owner)
	}
}

func (c *checker) pragma(p *syntax.PragmaDecl) {
	t := trimSpaces(p.Text)
	const key = "pack_matrix"
	if len(t) > len(key) && t[:len(key)] == key {
		rest := trimSpaces(t[len(key):])
		if len(rest) > 2 && rest[0] == '(' {
			rest = trimSpaces(rest[1:])
			switch {
			case hasPrefix(rest, "row_major"):
				c.packing = layout.RowMajor
			case hasPrefix(rest, "column_major"):
				c.packing = layout.ColumnMajor
			}
		}
	}
}

func hasPrefix(s, p string) bool { return len(s) >= len(p) && s[:len(p)] == p }

func trimSpaces(s string) string {
	i, j := 0, len(s)
	for i < j && (s[i] == ' ' || s[i] == '\t') {
		i++
	}
	for j > i && (s[j-1] == ' ' || s[j-1] == '\t' || s[j-1] == '\r' || s[j-1] == '\n') {
		j--
	}
	return s[i:j]
}

func (c *checker) using(sc *scope, u *syntax.UsingDecl) {
	if u.Namespace {
		if ns, _ := c.lookupQualified(sc, u.Name, true).(*Namespace); ns != nil {
			sc.usings = append(sc.usings, ns.scope)
		} else {
			c.errorf(diag.CodeUndeclared, u.Span(), "namespace '%s' is not declared", u.Name.String())
		}
		return
	}
	if sym := c.lookupQualified(sc, u.Name, true); sym != nil {
		sc.declare(u.Name.Last(), sym)
	} else {
		c.errorf(diag.CodeUndeclared, u.Span(), "'%s' is not declared", u.Name.String())
	}
}

func (c *checker) namespace(sc *scope, n *syntax.NamespaceDecl) {
	if n.Name == nil {
		return
	}
	var ns *Namespace
	if ex, ok := sc.local(n.Name.Text).(*Namespace); ok {
		ns = ex
	} else {
		if sc.local(n.Name.Text) != nil {
			c.errorf(diag.CodeRedefinition, n.Name.Span, "'%s' is already declared in this scope", n.Name.Text)
			return
		}
		ns = &Namespace{Name: n.Name.Text, scope: newScope(sc)}
		sc.declare(n.Name.Text, ns)
	}
	c.declareDecls(ns.scope, n.Members, nil)
}

// lookupQualified resolves A::B::c starting at scope sc. With typeOrNs the last component may be a
// namespace.
func (c *checker) lookupQualified(sc *scope, q syntax.QualifiedName, typeOrNs bool) any {
	cur := sc
	if q.Global {
		cur = c.global
	}
	var sym any
	for i, p := range q.Parts {
		if i == 0 && !q.Global {
			sym = cur.lookup(p.Text)
		} else {
			sym = nil
			if cur != nil {
				sym = cur.lookupIn(p.Text, 0)
			}
		}
		if sym == nil {
			return nil
		}
		if i == len(q.Parts)-1 {
			return sym
		}
		cur = c.scopeOf(sym)
		if cur == nil {
			return nil
		}
	}
	return sym
}

// scopeOf returns the scope whose names "sym::" reaches.
func (c *checker) scopeOf(sym any) *scope {
	switch x := sym.(type) {
	case *Namespace:
		return x.scope
	case *TypeSym:
		if x.Struct != nil {
			return x.Struct.scope
		}
		if x.Enum != nil {
			s := newScope(nil)
			for _, m := range x.Enum.Type.Members {
				s.declare(m.Name, x.Enum.Members[m.Name])
			}
			return s
		}
		if st, ok := x.Type.(*layout.Struct); ok {
			if si := structInfo(st); si != nil {
				return si.scope
			}
		}
	}
	return nil
}

// ---- structs ----

type structTemplate struct {
	decl  *syntax.StructDecl
	scope *scope
	name  string
}

func (c *checker) declareStruct(sc *scope, d *syntax.StructDecl) *TypeSym {
	if d.Name == nil {
		ts, _ := c.buildStruct(sc, d, "<anonymous>", nil, nil)
		return ts
	}
	name := d.Name.Text
	if len(d.TemplateParams) > 0 {
		ts := &TypeSym{Name: name, Tmpl: &structTemplate{decl: d, scope: sc, name: name}}
		if sc.local(name) != nil {
			c.errorf(diag.CodeRedefinition, d.Name.Span, "'%s' is already declared in this scope", name)
		} else {
			sc.declare(name, ts)
		}
		return ts
	}
	if ex, ok := sc.local(name).(*TypeSym); ok && ex.Struct != nil {
		if d.Forward {
			return ex
		}
		if ex.Struct.Decl == nil || ex.Struct.Decl.Forward {
			// Complete a forward declaration in place.
			c.completeStruct(sc, ex.Struct, d, nil)
			return ex
		}
		c.errorf(diag.CodeRedefinition, d.Name.Span, "struct '%s' is already defined in this scope", name)
		return ex
	} else if sc.local(name) != nil {
		c.errorf(diag.CodeRedefinition, d.Name.Span, "'%s' is already declared in this scope", name)
		return nil
	}
	ts, _ := c.buildStruct(sc, d, name, nil, nil)
	return ts
}

// buildStruct creates the struct, declares it in sc (when sc is non-nil and the name is real) and checks
// its members. args are the template arguments of an instance.
func (c *checker) buildStruct(sc *scope, d *syntax.StructDecl, name string, args []layout.Type, tscope *scope) (*TypeSym, *Struct) {
	lt := layout.NewStruct(name, nil)
	st := &Struct{Type: lt, Decl: d, Methods: map[string]*FuncSet{}, Statics: map[string]*Var{}}
	lt.Info = st
	if c.preCache != "" {
		// A template instance is findable while its fields are resolved, so a member that names it again finds this
		// one (and is reported as containing itself) instead of instantiating it again without end.
		c.instCache[c.preCache] = lt
		c.preCache = ""
	}
	ts := &TypeSym{Name: name, Type: lt, Struct: st}
	if tscope == nil && d.Name != nil && sc != nil {
		sc.declare(name, ts)
	}
	if d.Forward {
		st.scope = newScope(sc)
		st.scope.strct = st
		return ts, st
	}
	parent := sc
	if tscope != nil {
		parent = tscope
	}
	c.completeStruct(parent, st, d, args)
	return ts, st
}

// completeStruct fills in a struct's scope, fields and methods.
func (c *checker) completeStruct(sc *scope, st *Struct, d *syntax.StructDecl, args []layout.Type) {
	st.Decl = d
	ms := newScope(sc)
	ms.strct = st
	st.scope = ms
	st.building = true
	// Base structs.
	if len(d.Bases) > 1 {
		c.errorf(diag.CodeUnsupported, d.Bases[1].Span(), "a struct can have only one base struct; compose the other as a member instead")
	}
	var fields []layout.Field
	if len(d.Bases) > 0 {
		bt := c.resolveNamed(sc, d.Bases[0], c.initBody)
		if bs, ok := bt.(*layout.Struct); ok {
			if bi := structInfo(bs); bi != nil {
				st.Base = bi
				// The base is the first member, as DXC lays a derived struct out; its name is empty.
				fields = append(fields, layout.Field{Type: bs})
			}
		} else if !isErr(bt) {
			c.errorf(diag.CodeBadType, d.Bases[0].Span(), "'%s' is not a struct and cannot be a base", d.Bases[0].Name.String())
		}
	}
	fieldVars := map[string]*Var{}
	var methods []*syntax.FuncDecl
	for _, m := range d.Members {
		switch x := m.(type) {
		case *syntax.VarDecl:
			fields = c.structVar(ms, st, x, fields, fieldVars)
		case *syntax.FuncDecl:
			methods = append(methods, x)
		case *syntax.StructDecl:
			c.declareStruct(ms, x)
		case *syntax.EnumDecl:
			c.declareEnum(ms, x, c.initBody)
		case *syntax.TypedefDecl:
			c.declareTypedef(ms, x, c.initBody)
		case *syntax.UsingDecl:
			c.using(ms, x)
		}
	}
	st.Type.SetFields(fields)
	st.building = false
	if sz, ok := c.sizeBytes(st.Type); ok && sz > c.opts.MaxArrayBytes {
		c.errorf(diag.CodeLimit, d.Span(), "struct '%s' is %d bytes, more than the limit of %d (Limits.MaxArrayBytes); use smaller arrays", st.Type.Name, sz, c.opts.MaxArrayBytes)
	}
	st.hasRes = 2
	for i := range fields {
		if containsResource(fields[i].Type) {
			st.hasRes = 1
			break
		}
	}
	c.info.Structs = append(c.info.Structs, st)
	var defs []*Func
	for _, fd := range methods {
		if f := c.declareFuncSig(ms, fd, st); f != nil && fd.Body != nil && f.tmpl == nil {
			defs = append(defs, f)
		}
	}
	for _, f := range defs {
		c.checkBody(f)
	}
}

// structVar declares the members of one VarDecl inside a struct.
func (c *checker) structVar(ms *scope, st *Struct, v *syntax.VarDecl, fields []layout.Field, seen map[string]*Var) []layout.Field {
	base := c.resolveTypeExpr(ms, v.Type, c.initBody)
	for _, dc := range v.Declarators {
		if dc.Name == nil {
			continue
		}
		t := c.applyDims(ms, base, dc.Dims, c.initBody, dc.Name.Span)
		name := dc.Name.Text
		if v.Mods&syntax.ModStatic != 0 {
			vr := &Var{Name: name, Type: t, Kind: VarStaticField, Mods: v.Mods, Span: dc.Name.Span, Decl: dc, Init: dc.Init, Owner: st}
			if dc.Init != nil {
				fc := c.initCtx(ms)
				fc.initializer(dc.Init, t, vr)
			}
			if _, dup := st.Statics[name]; dup || ms.local(name) != nil {
				c.errorf(diag.CodeRedefinition, dc.Name.Span, "'%s' is already declared in this struct", name)
			} else {
				st.Statics[name] = vr
				ms.declare(name, vr)
			}
			continue
		}
		if isBuilding(t) {
			c.errorf(diag.CodeBadType, dc.Name.Span, "struct '%s' cannot contain itself; use an array index or another struct instead", st.Type.Name)
			t = tErr
		}
		if isIncomplete(t) {
			c.errorf(diag.CodeBadType, dc.Name.Span, "member '%s' has a struct type that is declared but not yet defined; define the struct before this one", name)
			t = tErr
		}
		if containsResource(t) {
			c.errorf(diag.CodeBadVariable, dc.Name.Span, "'%s' cannot be a member: resources (textures, samplers, buffers) cannot live in a struct; declare them as globals or pass them as parameters", name)
		}
		if t.Kind() == layout.KindVoid {
			c.errorf(diag.CodeBadVariable, dc.Name.Span, "'%s' cannot have type void", name)
			t = tErr
		}
		if _, dup := seen[name]; dup {
			c.errorf(diag.CodeRedefinition, dc.Name.Span, "member '%s' is already declared in struct '%s'", name, st.Type.Name)
			continue
		}
		f := layout.Field{Name: name, Type: t}
		c.fieldAnnotations(ms, v, dc, &f)
		if dc.BitWidth != nil {
			fc := c.initCtx(ms)
			if w, ok := fc.constIntExpr(dc.BitWidth, "bit-field width"); ok {
				st, isInt := t.(*layout.ScalarType)
				bits := 0
				if isInt && st.IsInteger() && !st.IsLiteral() {
					bits = 8 * st.StorageBytes(false)
				}
				switch {
				case bits == 0 && t != tErr:
					c.errorf(diag.CodeBadType, dc.Name.Span, "bit-field '%s' must have an integer type (int, uint, int16_t, uint16_t, int64_t or uint64_t), not %s", name, t.String())
				case bits > 0 && (w < 1 || w > int64(bits)):
					c.errorf(diag.CodeBadType, dc.Name.Span, "bit-field '%s' has width %d; the width of a %s bit-field is from 1 to %d", name, w, t.String(), bits)
				default:
					f.BitWidth = int(w)
				}
			}
		}
		vr := &Var{Name: name, Type: t, Kind: VarField, Mods: v.Mods, Span: dc.Name.Span, Decl: dc, Owner: st, Index: len(fields),
			Semantic: f.Semantic}
		seen[name] = vr
		ms.declare(name, vr)
		fields = append(fields, f)
	}
	return fields
}

// fieldAnnotations reads modifiers, attributes and annotations that belong to a struct field.
func (c *checker) fieldAnnotations(sc *scope, v *syntax.VarDecl, dc *syntax.Declarator, f *layout.Field) {
	switch {
	case v.Mods&syntax.ModRowMajor != 0:
		f.Packing = layout.PackRowMajor
	case v.Mods&syntax.ModColumnMajor != 0:
		f.Packing = layout.PackColumnMajor
	}
	switch {
	case v.Mods&syntax.ModNoInterpolation != 0:
		f.Interp = layout.InterpFlat
	case v.Mods&syntax.ModNoPerspective != 0:
		f.Interp = layout.InterpNoPerspective
	case v.Mods&syntax.ModCentroid != 0:
		f.Interp = layout.InterpCentroid
	case v.Mods&syntax.ModSample != 0:
		f.Interp = layout.InterpSample
	}
	fc := c.initCtx(sc)
	for _, a := range v.Attrs {
		switch attrName(a) {
		case "vk::location":
			if n, ok := fc.attrInt(a, 0, 1, 1); ok {
				x := int(n)
				f.Location = &x
			}
		case "vk::offset":
			if n, ok := fc.attrInt(a, 0, 1, 1); ok {
				x := int(n)
				f.Offset = &x
			}
		case "vk::builtin":
			f.Builtin = c.builtinAttr(a, f.Type)
		case "oneshader::format":
			f.VertexFormat = c.vertexFormatAttr(fc, a, f.Type)
		default:
			c.unknownAttr(a, "field")
		}
	}
	for _, an := range dc.Annotations {
		switch x := an.(type) {
		case *syntax.SemanticAnnotation:
			f.Semantic = x.Name
		case *syntax.PackOffsetAnnotation:
			c.errorf(diag.CodeBadLayout, x.Span(), "packoffset is only allowed on members of a cbuffer; use [[vk::offset(N)]] to place a struct member")
		case *syntax.RegisterAnnotation:
			c.errorf(diag.CodeBadResource, x.Span(), "register(...) is only allowed on globals, cbuffers and resources, not on a struct member")
		}
	}
}

// isIncomplete reports whether t is, or is an array of, a struct that is only forward-declared at this point.
func isIncomplete(t layout.Type) bool {
	for n := 0; n < 64; n++ {
		if x, ok := t.(*layout.ArrayType); ok {
			t = x.Elem
			continue
		}
		break
	}
	si := structInfo(t)
	return si != nil && si.Decl != nil && si.Decl.Forward
}

// isBuilding reports whether t is, or is an array of, a struct whose fields are still being resolved.
func isBuilding(t layout.Type) bool {
	for n := 0; n < 64; n++ {
		switch x := t.(type) {
		case *layout.ArrayType:
			t = x.Elem
			continue
		}
		break
	}
	si := structInfo(t)
	return si != nil && si.building
}

// containsResource reports whether t is a resource or sampler, or an array or completed struct holding one.
func containsResource(t layout.Type) bool {
	for n := 0; n < 64; n++ {
		switch x := t.(type) {
		case *layout.ResourceType, *layout.SamplerType:
			return true
		case *layout.ArrayType:
			t = x.Elem
			continue
		case *layout.Struct:
			si := structInfo(x)
			return si != nil && si.hasRes == 1
		}
		return false
	}
	return false
}

// ---- enums and typedefs ----

func (c *checker) declareEnum(sc *scope, d *syntax.EnumDecl, body *Body) {
	name := "<anonymous>"
	if d.Name != nil {
		name = d.Name.Text
	}
	under := tInt
	if d.Underlying != nil {
		if u, ok := c.resolveTypeExpr(sc, d.Underlying, body).(*layout.ScalarType); ok && u.IsInteger() {
			under = u
		} else if !isErr(c.resolveTypeExpr(sc, d.Underlying, body)) {
			c.errorf(diag.CodeBadType, d.Underlying.Span(), "an enum's underlying type must be an integer type")
		}
	}
	et := &layout.EnumType{Name: name, Underlying: under}
	es := &enumSym{Type: et, Members: map[string]*Var{}, Scoped: d.IsScoped}
	ts := &TypeSym{Name: name, Type: et, Enum: es}
	if d.Name != nil {
		if sc.local(name) != nil {
			c.errorf(diag.CodeRedefinition, d.Name.Span, "'%s' is already declared in this scope", name)
		} else {
			sc.declare(name, ts)
		}
	}
	fc := c.initCtx(sc)
	next := int64(0)
	for _, m := range d.Members {
		val := next
		if m.Value != nil {
			if cv, ok := fc.constIntExpr(m.Value, "enumerator value"); ok {
				val = cv
			}
		}
		next = val + 1
		if _, dup := es.Members[m.Name.Text]; dup {
			c.errorf(diag.CodeRedefinition, m.Name.Span, "enumerator '%s' is already declared in enum '%s'", m.Name.Text, name)
			continue
		}
		v := &Var{Name: m.Name.Text, Type: et, Kind: VarEnumerator, Span: m.Name.Span,
			Const: &ConstValue{Kind: layout.Int, Int: val}}
		es.Members[m.Name.Text] = v
		et.Members = append(et.Members, layout.EnumMember{Name: m.Name.Text, Value: val})
		if !d.IsScoped {
			if prev := sc.local(m.Name.Text); prev != nil {
				c.errorf(diag.CodeRedefinition, m.Name.Span, "'%s' is already declared in this scope", m.Name.Text)
			} else {
				sc.declare(m.Name.Text, v)
			}
		}
	}
	c.enumSyms = append(c.enumSyms, es)
}

func (c *checker) declareTypedef(sc *scope, d *syntax.TypedefDecl, body *Body) {
	base := c.resolveTypeExpr(sc, d.Type, body)
	for _, dc := range d.Declarators {
		if dc.Name == nil {
			continue
		}
		t := c.applyDims(sc, base, dc.Dims, body, dc.Name.Span)
		name := dc.Name.Text
		if ex, ok := sc.local(name).(*TypeSym); ok && ex.Type != nil {
			if !layout.Equal(ex.Type, t) {
				c.errorf(diag.CodeRedefinition, dc.Name.Span, "'%s' is already declared as a different type ('%s'); a typedef can be repeated only for the same type", name, ex.Type.String())
			}
			continue
		}
		if sc.local(name) != nil {
			c.errorf(diag.CodeRedefinition, dc.Name.Span, "'%s' is already declared in this scope", name)
			continue
		}
		ts := &TypeSym{Name: name, Type: t}
		if s, ok := t.(*layout.Struct); ok {
			ts.Struct = structInfo(s)
		}
		sc.declare(name, ts)
	}
}
