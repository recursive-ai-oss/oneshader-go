package syntax

import (
	"strconv"

	"recursiveai.org/go/oneshader/diag"
)

type declCtx uint8

const (
	ctxTop declCtx = iota
	ctxNamespace
	ctxStruct
	ctxCBuffer
	ctxLocal
)

var modifierWords = map[string]Modifiers{
	"static": ModStatic, "const": ModConst, "uniform": ModUniform, "volatile": ModVolatile,
	"extern": ModExtern, "shared": ModShared, "groupshared": ModGroupShared, "precise": ModPrecise,
	"inline": ModInline, "row_major": ModRowMajor, "column_major": ModColumnMajor,
	"nointerpolation": ModNoInterpolation, "linear": ModLinear, "centroid": ModCentroid,
	"sample": ModSample, "noperspective": ModNoPerspective, "unorm": ModUnorm, "snorm": ModSnorm,
	"globallycoherent": ModGloballyCoherent, "export": ModExport, "in": ModIn, "out": ModOut,
	"inout": ModInOut,
}

func (p *parser) parseUnit() *Unit {
	u := &Unit{}
	start := p.toks[0].Span
	for !p.eof() {
		if p.bag.Stopped() {
			break
		}
		before := p.pos
		if d := p.parseDecl(ctxTop, ""); d != nil {
			u.Decls = append(u.Decls, d)
		}
		if p.pos == before {
			p.pos++
		}
	}
	u.span = start
	if n := len(p.toks); n > 1 {
		last := p.toks[n-2].Span
		if last.File == start.File {
			u.span.Length = last.Offset + last.Length - start.Offset
		}
	}
	return u
}

// parseDecl parses one declaration (or returns nil for a stray ';' or an unexpected token it skipped).
func (p *parser) parseDecl(ctx declCtx, owner string) Decl {
	t := p.tok()
	if t.Kind == Pragma {
		p.pos++
		return &PragmaDecl{node: node{t.Span}, Text: t.Text}
	}
	if t.Kind == Semicolon {
		p.pos++
		return nil
	}
	start := p.startSpan()
	attrs := p.parseAttributes()
	var tparams []*TemplateParam
	if p.atWord("template") {
		tparams = p.parseTemplateParams()
	}
	if p.tok().Kind == Identifier {
		switch p.tok().Text {
		case "namespace":
			return p.parseNamespace(start, attrs)
		case "struct", "class":
			if p.isElaboratedUse() {
				p.pos++ // "struct S s;": S names an existing type
				break
			}
			return p.parseStructOrVar(ctx, start, attrs, tparams)
		case "enum":
			return p.parseEnumDecl(start, attrs)
		case "typedef":
			return p.parseTypedef(start, attrs)
		case "cbuffer", "tbuffer":
			return p.parseCBuffer(start, attrs)
		case "using":
			return p.parseUsing(start)
		}
	}
	return p.parseVarOrFunc(ctx, owner, start, attrs, tparams)
}

func (p *parser) parseModifiers() Modifiers {
	var m Modifiers
	for p.tok().Kind == Identifier {
		bit, ok := modifierWords[p.tok().Text]
		if !ok {
			break
		}
		m |= bit
		p.pos++
	}
	return m
}

func (p *parser) startsType() bool {
	t := p.tok()
	if t.Kind == ColonColon {
		return true
	}
	if t.Kind == Identifier && (t.Text == "struct" || t.Text == "class" || t.Text == "enum") {
		return true
	}
	return t.Kind == Identifier && !reservedWords[t.Text]
}

func (p *parser) parseIdent(what string) (Ident, bool) {
	t := p.tok()
	if t.Kind == Identifier && !reservedWords[t.Text] {
		p.pos++
		return Ident{Text: t.Text, Span: t.Span}, true
	}
	p.expected(what)
	return Ident{Span: t.Span}, false
}

// parseQualifiedName reads "[::]a::b::c" without template arguments.
func (p *parser) parseQualifiedName() QualifiedName {
	var q QualifiedName
	if p.accept(ColonColon) {
		q.Global = true
	}
	for {
		id, ok := p.parseIdent("a name")
		if ok {
			q.Parts = append(q.Parts, id)
		}
		if p.at(ColonColon) && p.peek(1).Kind == Identifier {
			p.pos++
			continue
		}
		return q
	}
}

// parseNamedType reads a type name with template arguments. When definite is false, '<' starts
// arguments only after a name known to be a template or a built-in generic type.
func (p *parser) parseNamedType(definite bool) *NamedType {
	start := p.startSpan()
	nt := &NamedType{}
	if p.accept(ColonColon) {
		nt.Name.Global = true
	}
	t := p.tok()
	if t.Kind != Identifier || reservedWords[t.Text] {
		p.errAt(diag.CodeSyntaxExpectedType, "expected a type name here", t.Span, p.pos)
		nt.span = start
		return nt
	}
	if (t.Text == "unsigned" || t.Text == "signed") && p.peek(1).Kind == Identifier && isIntWord(p.peek(1).Text) {
		nt.Name.Parts = append(nt.Name.Parts, Ident{Text: t.Text + " " + p.peek(1).Text, Span: t.Span})
		p.pos += 2
	} else {
		nt.Name.Parts = append(nt.Name.Parts, Ident{Text: t.Text, Span: t.Span})
		p.pos++
	}
	for {
		if p.at(Less) && (definite || p.allowsAngles(nt.Name.Last())) {
			nt.Args = p.parseTemplateArgs()
		}
		if p.at(ColonColon) && p.peek(1).Kind == Identifier {
			p.pos++
			id := p.next()
			nt.Name.Parts = append(nt.Name.Parts, Ident{Text: id.Text, Span: id.Span})
			nt.Args = nil // arguments of an outer qualifier are not kept
			continue
		}
		break
	}
	nt.node = p.finish(start)
	return nt
}

func isIntWord(s string) bool { return s == "int" || s == "short" || s == "long" || s == "char" }

// closeAngle consumes one '>' of a template argument list, splitting ">>", ">=" and ">>=" tokens.
func (p *parser) closeAngle() bool {
	t := p.tok()
	switch t.Kind {
	case Greater:
		p.pos++
		return true
	case GreaterGreater, GreaterEqual, GreaterGreaterEqual:
		p.undo = append(p.undo, undoRec{p.pos, *t})
		t.Text = t.Text[1:]
		switch t.Kind {
		case GreaterGreater:
			t.Kind = Greater
		case GreaterEqual:
			t.Kind = Equal
		default:
			t.Kind = GreaterEqual
		}
		t.Span.Column++
		t.Span.Offset++
		t.Span.Length--
		return true
	}
	return false
}

func (p *parser) parseTemplateArgs() []*TemplateArg {
	if !p.enter() {
		return nil
	}
	defer p.leave()
	p.pos++ // '<'
	var args []*TemplateArg
	for !p.stopped {
		if p.closeAngle() {
			return args
		}
		start := p.startSpan()
		a := &TemplateArg{}
		if end, ok := p.scanType(p.pos); ok && p.isTypeAt(p.pos, end) && p.afterArg(end) {
			a.Type = p.parseTypeSpec(true)
		} else {
			a.Value = p.parseBinary(9)
		}
		a.node = p.finish(start)
		args = append(args, a)
		if p.accept(Comma) {
			continue
		}
		if p.closeAngle() {
			return args
		}
		p.expected("'>' to close the template arguments")
		return args
	}
	return args
}

// afterArg reports whether the token at index i ends a template argument.
func (p *parser) afterArg(i int) bool {
	if i >= len(p.toks) {
		return false
	}
	switch p.toks[i].Kind {
	case Comma, Greater, GreaterGreater, GreaterEqual, GreaterGreaterEqual:
		return true
	}
	return false
}

// isTypeAt reports whether the name tokens in [from,end) name a known type.
func (p *parser) isTypeAt(from, end int) bool {
	var q QualifiedName
	for i := from; i < end; i++ {
		if p.toks[i].Kind == Identifier {
			q.Parts = append(q.Parts, Ident{Text: p.toks[i].Text})
			// Skip template arguments: only top-level names count.
			if i+1 < end && p.toks[i+1].Kind == Less {
				depth := 0
				for j := i + 1; j < end; j++ {
					switch p.toks[j].Kind {
					case Less:
						depth++
					case Greater:
						depth--
					case GreaterGreater:
						depth -= 2
					}
					if depth <= 0 {
						i = j
						break
					}
					if j == end-1 {
						i = end // the list is closed by the token at end (a ">>" shared with an outer list)
					}
				}
			}
		}
	}
	if len(q.Parts) == 2 && (q.Parts[0].Text == "unsigned" || q.Parts[0].Text == "signed") {
		return true
	}
	return p.isTypeName(q)
}

// parseTypeSpec reads a type: a named type, or a struct or enum declared in place.
func (p *parser) parseTypeSpec(definite bool) TypeExpr {
	if p.tok().Kind == Identifier {
		switch p.tok().Text {
		case "struct", "class":
			if p.isElaboratedUse() {
				p.pos++
				return p.parseNamedType(definite)
			}
			start := p.startSpan()
			d := p.parseStructDecl(start, nil, nil)
			return &DeclaredType{node: p.finish(start), Decl: d}
		case "enum":
			start := p.startSpan()
			d := p.parseEnumDeclBody(start, nil)
			return &DeclaredType{node: p.finish(start), Decl: d}
		}
	}
	return p.parseNamedType(definite)
}

// ---- attributes and annotations ----

func (p *parser) parseAttributes() []*Attribute {
	var attrs []*Attribute
	for p.at(LBracket) && !p.stopped {
		start := p.startSpan()
		double := p.peek(1).Kind == LBracket
		p.pos++
		if double {
			p.pos++
		}
		if !p.enter() {
			return attrs
		}
		for {
			a := &Attribute{DoubleBracket: double}
			astart := p.startSpan()
			if p.tok().Kind == Identifier {
				a.Name = p.parseQualifiedName()
			} else {
				p.expected("an attribute name")
			}
			if p.accept(LParen) {
				for !p.at(RParen) && !p.eof() {
					a.Args = append(a.Args, p.parseAssign())
					if !p.accept(Comma) {
						break
					}
				}
				p.expect(RParen, "')' to close the attribute arguments")
			}
			a.node = p.finish(astart)
			if !double {
				a.span = start
				a.node = p.finish(start)
			}
			attrs = append(attrs, a)
			if p.accept(Comma) {
				continue
			}
			break
		}
		p.leave()
		p.expect(RBracket, "']' to close the attribute")
		if double {
			p.expect(RBracket, "']]' to close the attribute")
		}
	}
	return attrs
}

// parseAnnotations reads ": semantic", ": register(...)" and ": packoffset(...)" annotations.
func (p *parser) parseAnnotations() []Annotation {
	var out []Annotation
	for p.at(Colon) {
		p.pos++
		a := p.parseAnnotation()
		if a == nil {
			break
		}
		out = append(out, a)
	}
	return out
}

func (p *parser) parseAnnotation() Annotation {
	t := p.tok()
	start := t.Span
	if t.Kind != Identifier {
		p.errAt(diag.CodeSyntaxBadAnnotation, "expected a semantic name, register(...) or packoffset(...) after ':'", t.Span, p.pos)
		return nil
	}
	switch {
	case t.Text == "register" && p.peek(1).Kind == LParen:
		p.pos += 2
		return p.parseRegister(start)
	case t.Text == "packoffset" && p.peek(1).Kind == LParen:
		p.pos += 2
		return p.parsePackOffset(start)
	}
	p.pos++
	return &SemanticAnnotation{node: node{start}, Name: t.Text}
}

func splitLetterNumber(s string) (letter byte, n int, ok bool) {
	if len(s) < 2 {
		return 0, 0, false
	}
	v, err := strconv.Atoi(s[1:])
	if err != nil || v < 0 || s[1] < '0' || s[1] > '9' {
		return 0, 0, false
	}
	return s[0], v, true
}

func (p *parser) skipAnnotationTail() {
	for !p.eof() && !p.at(RParen) && !p.at(Semicolon) && !p.at(RBrace) {
		p.pos++
	}
	p.accept(RParen)
}

func (p *parser) parseRegister(start Span) Annotation {
	r := &RegisterAnnotation{}
	bad := func(msg string) Annotation {
		p.errAt(diag.CodeSyntaxBadAnnotation, msg, p.tok().Span, p.pos)
		p.skipAnnotationTail()
		return nil
	}
	for {
		t := p.tok()
		if t.Kind != Identifier {
			return bad("expected a register such as t0, u1, b2 or s3 (optionally with a profile first and ', spaceN' after)")
		}
		switch l, n, ok := splitLetterNumber(t.Text); {
		case ok && l >= 'a' && l <= 'z' && r.Class == "":
			r.Class = string(l)
			r.Index = n
		case len(t.Text) > 5 && t.Text[:5] == "space":
			n, err := strconv.Atoi(t.Text[5:])
			if err != nil {
				return bad("expected spaceN with a number, as in register(t0, space1)")
			}
			r.Space = n
		case r.Class == "" && r.Profile == "":
			r.Profile = t.Text
		default:
			return bad("expected a register such as t0, u1, b2 or s3 (optionally with a profile first and ', spaceN' after)")
		}
		p.pos++
		if !p.accept(Comma) {
			break
		}
	}
	if r.Class == "" {
		return bad("register(...) needs a register such as t0, u1, b2 or s3")
	}
	if !p.expect(RParen, "')' to close register(...)") {
		p.skipAnnotationTail()
	}
	r.node = p.finish(start)
	return r
}

func (p *parser) parsePackOffset(start Span) Annotation {
	po := &PackOffsetAnnotation{}
	t := p.tok()
	l, n, ok := splitLetterNumber(t.Text)
	if t.Kind != Identifier || !ok || l != 'c' {
		p.errAt(diag.CodeSyntaxBadAnnotation, "expected packoffset(cN) or packoffset(cN.x) with a register number", t.Span, p.pos)
		p.skipAnnotationTail()
		return nil
	}
	p.pos++
	po.Register = n
	if p.accept(Dot) {
		c := p.tok()
		comp := -1
		if c.Kind == Identifier && len(c.Text) == 1 {
			switch c.Text[0] {
			case 'x', 'r':
				comp = 0
			case 'y', 'g':
				comp = 1
			case 'z', 'b':
				comp = 2
			case 'w', 'a':
				comp = 3
			}
		}
		if comp < 0 {
			p.errAt(diag.CodeSyntaxBadAnnotation, "expected a component x, y, z or w after the '.' in packoffset", c.Span, p.pos)
			p.skipAnnotationTail()
			return nil
		}
		po.Component = comp
		p.pos++
	}
	po.ByteOffset = 16*po.Register + 4*po.Component
	if !p.expect(RParen, "')' to close packoffset(...)") {
		p.skipAnnotationTail()
	}
	po.node = p.finish(start)
	return po
}

// ---- templates ----

func (p *parser) parseTemplateParams() []*TemplateParam {
	p.pos++ // template
	var out []*TemplateParam
	if !p.expect(Less, "'<' after template") {
		return out
	}
	if !p.enter() {
		return out
	}
	defer p.leave()
	for !p.stopped {
		if p.closeAngle() {
			return out
		}
		start := p.startSpan()
		tp := &TemplateParam{}
		if p.atWord("typename") || p.atWord("class") {
			p.pos++
			tp.IsType = true
			if id, ok := p.parseIdent("a template parameter name"); ok {
				tp.Name = &id
				p.types[id.Text] = true
			}
			if p.accept(Equal) {
				tp.DefaultType = p.parseTypeSpec(true)
			}
		} else {
			tp.ValueType = p.parseTypeSpec(true)
			if id, ok := p.parseIdent("a template parameter name"); ok {
				tp.Name = &id
			}
			if p.accept(Equal) {
				tp.DefaultValue = p.parseBinary(9)
			}
		}
		tp.node = p.finish(start)
		out = append(out, tp)
		if p.accept(Comma) {
			continue
		}
		if !p.closeAngle() {
			p.expected("'>' to close the template parameters")
		}
		return out
	}
	return out
}

// ---- struct, enum, typedef, namespace, cbuffer, using ----

// isElaboratedUse reports whether "struct" or "class" is followed by the name of an existing type and a
// declarator, as in "struct S s;".
func (p *parser) isElaboratedUse() bool {
	return p.peek(1).Kind == Identifier && !reservedWords[p.peek(1).Text] &&
		p.peek(2).Kind == Identifier && !reservedWords[p.peek(2).Text] && p.looksLikeDeclaratorAfterType(3)
}

// parseStructOrVar parses a struct declaration in a declaration position: the struct alone, or the
// struct followed by declarators of its type.
func (p *parser) parseStructOrVar(ctx declCtx, start Span, attrs []*Attribute, tparams []*TemplateParam) Decl {
	d := p.parseStructDecl(start, attrs, tparams)
	if d.Forward || p.accept(Semicolon) {
		return d
	}
	if p.startsDeclarator() {
		v := &VarDecl{Type: &DeclaredType{node: d.node, Decl: d}}
		v.Declarators = p.parseDeclarators()
		v.node = p.finish(start)
		if ctx != ctxLocal {
			p.endStatement("';' after the declaration")
			v.node = p.finish(start)
		}
		return v
	}
	p.expected("';' after the struct")
	return d
}

// parseStructDecl parses "struct|class [Name] [: Bases] { members }" or a forward declaration
// "struct Name;" (which consumes its semicolon).
func (p *parser) parseStructDecl(start Span, attrs []*Attribute, tparams []*TemplateParam) *StructDecl {
	d := &StructDecl{Attrs: attrs, TemplateParams: tparams, IsClass: p.tok().Text == "class"}
	p.pos++
	if p.tok().Kind == Identifier && !reservedWords[p.tok().Text] {
		id := p.next()
		d.Name = &Ident{Text: id.Text, Span: id.Span}
		p.types[id.Text] = true
		if len(tparams) > 0 {
			p.templates[id.Text] = true
		}
	}
	if p.at(Colon) {
		p.pos++
		for {
			p.acceptWord("public")
			p.acceptWord("private")
			p.acceptWord("protected")
			if !p.startsType() {
				p.errAt(diag.CodeSyntaxExpectedType, "expected a base type name after ':'", p.tok().Span, p.pos)
				break
			}
			d.Bases = append(d.Bases, p.parseNamedType(true))
			if !p.accept(Comma) {
				break
			}
		}
	}
	if !p.at(LBrace) {
		if p.at(Semicolon) && d.Name != nil {
			p.pos++
			d.Forward = true
			d.node = p.finish(start)
			return d
		}
		p.expected("'{' to start the struct body")
		d.node = p.finish(start)
		return d
	}
	p.pos++
	if !p.enter() {
		return d
	}
	owner := ""
	if d.Name != nil {
		owner = d.Name.Text
	}
	for !p.at(RBrace) && !p.eof() {
		before := p.pos
		p.skipAccessLabel()
		if p.at(RBrace) {
			break
		}
		if m := p.parseDecl(ctxStruct, owner); m != nil {
			d.Members = append(d.Members, m)
		}
		if p.pos == before {
			p.pos++
		}
	}
	p.leave()
	p.expect(RBrace, "'}' to close the struct")
	d.node = p.finish(start)
	return d
}

func (p *parser) skipAccessLabel() {
	t := p.tok()
	if t.Kind == Identifier && (t.Text == "public" || t.Text == "private" || t.Text == "protected") && p.peek(1).Kind == Colon {
		p.pos += 2
	}
}

// looksLikeDeclaratorAfterType reports whether the token n ahead starts a declarator's tail.
func (p *parser) looksLikeDeclaratorAfterType(n int) bool {
	switch p.peek(n).Kind {
	case Semicolon, Comma, LBracket, Equal, Colon:
		return true
	}
	return false
}

func (p *parser) parseEnumDecl(start Span, attrs []*Attribute) Decl {
	d := p.parseEnumDeclBody(start, attrs)
	if p.at(Semicolon) {
		p.pos++
		return d
	}
	if p.startsDeclarator() {
		v := &VarDecl{Type: &DeclaredType{node: d.(*EnumDecl).node, Decl: d}}
		v.Declarators = p.parseDeclarators()
		v.node = p.finish(start)
		p.endStatement("';' after the enum declaration")
		return v
	}
	p.expected("';' after the enum declaration")
	return d
}

func (p *parser) startsDeclarator() bool {
	t := p.tok()
	return t.Kind == Identifier && !reservedWords[t.Text]
}

func (p *parser) parseEnumDeclBody(start Span, attrs []*Attribute) Decl {
	d := &EnumDecl{Attrs: attrs}
	p.pos++ // enum
	if p.acceptWord("class") || p.acceptWord("struct") {
		d.IsScoped = true
	}
	if p.tok().Kind == Identifier && !reservedWords[p.tok().Text] {
		id := p.next()
		d.Name = &Ident{Text: id.Text, Span: id.Span}
		p.types[id.Text] = true
	}
	if p.accept(Colon) {
		d.Underlying = p.parseNamedType(true)
	}
	if !p.expect(LBrace, "'{' to start the enum body") {
		d.node = p.finish(start)
		return d
	}
	if !p.enter() {
		return d
	}
	for !p.at(RBrace) && !p.eof() {
		mstart := p.startSpan()
		id, ok := p.parseIdent("an enumerator name")
		if !ok {
			p.pos++
			continue
		}
		m := &EnumMember{Name: id}
		if p.accept(Equal) {
			m.Value = p.parseAssign()
		}
		m.node = p.finish(mstart)
		d.Members = append(d.Members, m)
		if !p.accept(Comma) {
			break
		}
	}
	p.leave()
	p.expect(RBrace, "'}' to close the enum")
	d.node = p.finish(start)
	return d
}

func (p *parser) parseTypedef(start Span, attrs []*Attribute) Decl {
	p.pos++ // typedef
	d := &TypedefDecl{Attrs: attrs}
	d.Mods = p.parseModifiers()
	if !p.startsType() {
		p.errAt(diag.CodeSyntaxExpectedType, "expected the type to give a new name to", p.tok().Span, p.pos)
		p.skipPastSemicolon()
		d.node = p.finish(start)
		return d
	}
	d.Type = p.parseTypeSpec(true)
	d.Mods |= p.parseModifiers()
	d.Declarators = p.parseDeclarators()
	for _, dc := range d.Declarators {
		if dc.Name != nil {
			p.types[dc.Name.Text] = true
		}
	}
	d.node = p.finish(start)
	p.endStatement("';' after the typedef")
	return d
}

func (p *parser) parseNamespace(start Span, attrs []*Attribute) Decl {
	p.pos++
	d := &NamespaceDecl{Attrs: attrs}
	if id, ok := p.parseIdent("a namespace name"); ok {
		for p.at(ColonColon) && p.peek(1).Kind == Identifier {
			p.pos++
			id.Text += "::" + p.next().Text
		}
		d.Name = &id
	}
	if !p.expect(LBrace, "'{' to start the namespace") {
		d.node = p.finish(start)
		return d
	}
	if !p.enter() {
		return d
	}
	for !p.at(RBrace) && !p.eof() {
		before := p.pos
		if m := p.parseDecl(ctxNamespace, ""); m != nil {
			d.Members = append(d.Members, m)
		}
		if p.pos == before {
			p.pos++
		}
	}
	p.leave()
	p.expect(RBrace, "'}' to close the namespace")
	d.node = p.finish(start)
	p.accept(Semicolon)
	return d
}

func (p *parser) parseCBuffer(start Span, attrs []*Attribute) Decl {
	d := &CBufferDecl{Attrs: attrs, IsTBuffer: p.tok().Text == "tbuffer"}
	p.pos++
	if id, ok := p.parseIdent("a name for the constant buffer"); ok {
		d.Name = &id
	}
	d.Annotations = p.parseAnnotations()
	if !p.expect(LBrace, "'{' to start the constant buffer") {
		d.node = p.finish(start)
		return d
	}
	if !p.enter() {
		return d
	}
	for !p.at(RBrace) && !p.eof() {
		before := p.pos
		if m := p.parseDecl(ctxCBuffer, ""); m != nil {
			d.Members = append(d.Members, m)
		}
		if p.pos == before {
			p.pos++
		}
	}
	p.leave()
	p.expect(RBrace, "'}' to close the constant buffer")
	d.node = p.finish(start)
	p.accept(Semicolon)
	return d
}

func (p *parser) parseUsing(start Span) Decl {
	p.pos++
	d := &UsingDecl{}
	if p.acceptWord("namespace") {
		d.Namespace = true
	}
	if p.tok().Kind == Identifier && p.peek(1).Kind == Equal {
		// using Alias = Type;
		id := p.next()
		p.pos++
		td := &TypedefDecl{}
		td.Type = p.parseTypeSpec(true)
		dc := &Declarator{Name: &Ident{Text: id.Text, Span: id.Span}, node: node{id.Span}}
		td.Declarators = []*Declarator{dc}
		p.types[id.Text] = true
		td.node = p.finish(start)
		p.endStatement("';' after using")
		return td
	}
	d.Name = p.parseQualifiedName()
	d.node = p.finish(start)
	p.endStatement("';' after using")
	return d
}

// ---- variables and functions ----

func (p *parser) parseVarOrFunc(ctx declCtx, owner string, start Span, attrs []*Attribute, tparams []*TemplateParam) Decl {
	mods := p.parseModifiers()
	// A constructor: the owner's name followed by '('.
	if ctx == ctxStruct && owner != "" && p.atWord(owner) && p.peek(1).Kind == LParen {
		fn := &FuncDecl{Attrs: attrs, TemplateParams: tparams, Mods: mods}
		id := p.next()
		fn.Name.Parts = []Ident{{Text: id.Text, Span: id.Span}}
		return p.finishFunction(fn, start)
	}
	if !p.startsType() {
		t := p.tok()
		p.errAt(diag.CodeSyntaxUnexpectedToken, "unexpected '"+tokenText(t)+"'; expected a declaration (a type, struct, cbuffer, namespace or function)", t.Span, p.pos)
		if len(attrs) == 0 && mods == 0 {
			if !p.eof() {
				p.pos++
			}
			return nil
		}
		d := &BadDecl{node: p.finish(start)}
		return d
	}
	typ := p.parseTypeSpec(true)
	mods |= p.parseModifiers()
	if _, isDeclared := typ.(*DeclaredType); isDeclared && p.at(Semicolon) {
		p.pos++
		return typ.(*DeclaredType).Decl
	}
	// A function: a (qualified) name followed by '('.
	if p.looksLikeFunction() {
		fn := &FuncDecl{Attrs: attrs, TemplateParams: tparams, Mods: mods, ReturnType: typ}
		fn.Name = p.parseFunctionName()
		if len(tparams) > 0 {
			p.templates[fn.Name.Last()] = true
		}
		return p.finishFunction(fn, start)
	}
	v := &VarDecl{Attrs: attrs, Mods: mods, Type: typ}
	v.Declarators = p.parseDeclarators()
	v.node = p.finish(start)
	if ctx == ctxLocal {
		// The caller ends the statement.
		return v
	}
	p.endStatement("';' after the declaration")
	v.node = p.finish(start)
	return v
}

func tokenText(t *Token) string {
	if t.Kind == EndOfFile {
		return "end of file"
	}
	if t.Text == "" {
		return t.Kind.String()
	}
	return t.Text
}

// looksLikeFunction reports whether a function name and '(' come next.
func (p *parser) looksLikeFunction() bool {
	i := p.pos
	if p.toks[i].Kind == ColonColon {
		i++
	}
	for {
		if i >= len(p.toks) || p.toks[i].Kind != Identifier {
			return false
		}
		if p.toks[i].Text == "operator" {
			return true
		}
		i++
		if p.toks[i].Kind == ColonColon {
			i++
			continue
		}
		return p.toks[i].Kind == LParen
	}
}

func (p *parser) parseFunctionName() QualifiedName {
	var q QualifiedName
	if p.accept(ColonColon) {
		q.Global = true
	}
	for {
		t := p.tok()
		if t.Kind != Identifier {
			p.expected("a function name")
			return q
		}
		p.pos++
		if t.Text == "operator" {
			text := "operator"
			if p.at(LParen) && p.peek(1).Kind == RParen {
				text += "()"
				p.pos += 2
			}
			for !p.at(LParen) && !p.eof() {
				text += p.tok().Text
				p.pos++
			}
			q.Parts = append(q.Parts, Ident{Text: text, Span: t.Span})
			return q
		}
		q.Parts = append(q.Parts, Ident{Text: t.Text, Span: t.Span})
		if p.at(ColonColon) {
			p.pos++
			continue
		}
		return q
	}
}

func (p *parser) finishFunction(fn *FuncDecl, start Span) Decl {
	if !p.expect(LParen, "'(' after the function name") {
		fn.node = p.finish(start)
		return fn
	}
	fn.Params = p.parseParams()
	p.acceptWord("const")
	fn.ReturnAnnotations = p.parseAnnotations()
	switch {
	case p.at(LBrace):
		fn.Body = p.parseBlock(nil)
	case p.at(Semicolon):
		p.pos++
	default:
		p.expected("'{' to start the function body or ';' for a prototype")
	}
	fn.node = p.finish(start)
	return fn
}

func (p *parser) parseParams() []*Param {
	var out []*Param
	if p.at(RParen) {
		p.pos++
		return out
	}
	if p.atWord("void") && p.peek(1).Kind == RParen {
		p.pos += 2
		return out
	}
	if !p.enter() {
		return out
	}
	defer p.leave()
	for !p.eof() {
		start := p.startSpan()
		pm := &Param{}
		pm.Attrs = p.parseAttributes()
		pm.Mods = p.parseModifiers()
		if !p.startsType() {
			p.errAt(diag.CodeSyntaxExpectedType, "expected a parameter type here", p.tok().Span, p.pos)
			for !p.eof() && !p.at(Comma) && !p.at(RParen) && !p.at(LBrace) && !p.at(Semicolon) {
				p.pos++
			}
		} else {
			pm.Type = p.parseTypeSpec(true)
			pm.Mods |= p.parseModifiers()
			if p.tok().Kind == Identifier && !reservedWords[p.tok().Text] {
				id := p.next()
				pm.Name = &Ident{Text: id.Text, Span: id.Span}
			}
			pm.Dims = p.parseDims()
			pm.Annotations = p.parseAnnotations()
			if p.accept(Equal) {
				pm.Default = p.parseAssign()
			}
		}
		pm.node = p.finish(start)
		out = append(out, pm)
		if p.accept(Comma) {
			continue
		}
		break
	}
	p.expect(RParen, "')' to close the parameter list")
	return out
}

// parseDims reads "[n][m]..."; an empty pair of brackets is a nil entry.
func (p *parser) parseDims() []Expr {
	var dims []Expr
	for p.at(LBracket) && !p.stopped {
		p.pos++
		if !p.enter() {
			return dims
		}
		if p.at(RBracket) {
			dims = append(dims, nil)
		} else {
			dims = append(dims, p.parseAssign())
		}
		p.leave()
		p.expect(RBracket, "']' to close the array size")
	}
	return dims
}

func (p *parser) parseDeclarators() []*Declarator {
	var out []*Declarator
	for {
		start := p.startSpan()
		dc := &Declarator{}
		id, ok := p.parseIdent("a name for the declaration")
		if !ok {
			dc.node = p.finish(start)
			out = append(out, dc)
			return out
		}
		dc.Name = &id
		dc.Dims = p.parseDims()
		for p.at(Colon) {
			if p.peek(1).Kind == IntLiteral {
				p.pos++
				dc.BitWidth = p.parseAssign()
				continue
			}
			p.pos++
			a := p.parseAnnotation()
			if a == nil {
				break
			}
			dc.Annotations = append(dc.Annotations, a)
		}
		if p.at(LBrace) {
			// A sampler's state block ("SamplerState s { Filter = ...; };"): the state is not used by any target.
			p.skipBraces()
		}
		if p.accept(Equal) {
			dc.Init = p.parseInitializer()
		}
		dc.node = p.finish(start)
		out = append(out, dc)
		if !p.accept(Comma) {
			return out
		}
	}
}

// parseInitializer reads an initializer: an expression or a braced list.
func (p *parser) parseInitializer() Expr {
	if p.at(LBrace) {
		return p.parseInitList()
	}
	return p.parseAssign()
}

func (p *parser) parseInitList() Expr {
	start := p.startSpan()
	p.pos++
	il := &InitListExpr{}
	if !p.enter() {
		il.node = p.finish(start)
		return il
	}
	for !p.at(RBrace) && !p.eof() {
		il.Elems = append(il.Elems, p.parseInitializer())
		if !p.accept(Comma) {
			break
		}
	}
	p.leave()
	p.expect(RBrace, "'}' to close the initializer list")
	il.node = p.finish(start)
	return il
}

// skipBraces consumes a balanced { ... } group without looking inside it.
func (p *parser) skipBraces() {
	depth := 0
	for !p.eof() {
		switch p.toks[p.pos].Kind {
		case LBrace:
			depth++
		case RBrace:
			depth--
		}
		p.pos++
		if depth == 0 {
			return
		}
	}
}
