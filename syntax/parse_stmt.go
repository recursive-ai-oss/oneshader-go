package syntax

import "recursiveai.org/go/oneshader/internal/core"

// parseBlock parses "{ statements }"; the current token is the '{'.
func (p *parser) parseBlock(attrs []*Attribute) *BlockStmt {
	start := p.startSpan()
	b := &BlockStmt{Attrs: attrs}
	p.pos++
	if !p.enter() {
		b.node = p.finish(start)
		return b
	}
	for !p.at(RBrace) && !p.eof() {
		if p.bag.Stopped() {
			break
		}
		before := p.pos
		if p.at(Pragma) {
			p.pos++
			continue
		}
		b.Stmts = append(b.Stmts, p.parseStmt())
		if p.pos == before {
			p.pos++
		}
	}
	p.leave()
	p.expect(RBrace, "'}' to close the block")
	b.node = p.finish(start)
	return b
}

func (p *parser) parseCondition(what string) Expr {
	p.expect(LParen, "'(' after "+what)
	if !p.enter() {
		return &BadExpr{node{p.startSpan()}}
	}
	c := p.parseExpr()
	p.leave()
	p.expect(RParen, "')' to close the "+what+" condition")
	return c
}

func (p *parser) parseStmt() Stmt {
	if !p.enter() {
		return &BadStmt{node{p.startSpan()}}
	}
	defer p.leave()
	start := p.startSpan()
	attrs := p.parseAttributes()
	t := p.tok()
	switch t.Kind {
	case LBrace:
		return p.parseBlock(attrs)
	case Semicolon:
		p.pos++
		return &EmptyStmt{p.finish(start)}
	case Identifier:
		switch t.Text {
		case "if":
			p.pos++
			s := &IfStmt{Attrs: attrs}
			s.Cond = p.parseCondition("if")
			s.Then = p.parseStmt()
			if p.acceptWord("else") {
				s.Else = p.parseStmt()
			}
			s.node = p.finish(start)
			return s
		case "for":
			return p.parseFor(start, attrs)
		case "while":
			p.pos++
			s := &WhileStmt{Attrs: attrs}
			s.Cond = p.parseCondition("while")
			s.Body = p.parseStmt()
			s.node = p.finish(start)
			return s
		case "do":
			p.pos++
			s := &DoWhileStmt{Attrs: attrs}
			s.Body = p.parseStmt()
			if p.acceptWord("while") {
				s.Cond = p.parseCondition("while")
			} else {
				p.expected("'while' after the body of the do loop")
				s.Cond = &BadExpr{node{p.startSpan()}}
			}
			p.endStatement("';' after do-while")
			s.node = p.finish(start)
			return s
		case "switch":
			return p.parseSwitch(start, attrs)
		case "break":
			p.pos++
			p.endStatement("';' after break")
			return &BreakStmt{p.finish(start)}
		case "continue":
			p.pos++
			p.endStatement("';' after continue")
			return &ContinueStmt{p.finish(start)}
		case "discard":
			p.pos++
			p.endStatement("';' after discard")
			return &DiscardStmt{p.finish(start)}
		case "return":
			p.pos++
			s := &ReturnStmt{}
			if !p.at(Semicolon) {
				s.Value = p.parseExpr()
			}
			p.endStatement("';' after return")
			s.node = p.finish(start)
			return s
		case "else", "case", "default":
			p.errAt(core.SyntaxUnexpectedToken, "unexpected '"+t.Text+"'; "+stmtHint(t.Text), t.Span, p.pos)
			p.pos++
			return &BadStmt{p.finish(start)}
		}
		if p.isDeclStart() {
			d := p.parseDecl(ctxLocal, "")
			if d == nil {
				return &EmptyStmt{p.finish(start)}
			}
			if v, ok := d.(*VarDecl); ok {
				if len(attrs) > 0 {
					v.Attrs = attrs
				}
				p.endStatement("';' after the declaration")
				v.node = p.finish(start)
			}
			return &DeclStmt{node: p.finish(start), Decl: d}
		}
	}
	s := &ExprStmt{Attrs: attrs}
	s.X = p.parseExpr()
	p.endStatement("';' after the expression")
	s.node = p.finish(start)
	return s
}

func stmtHint(word string) string {
	if word == "else" {
		return "an else needs a matching if directly before it"
	}
	return "'" + word + "' belongs inside a switch"
}

// isDeclStart reports whether the statement starting here is a declaration.
func (p *parser) isDeclStart() bool {
	t := p.tok()
	if t.Kind != Identifier {
		return false
	}
	switch t.Text {
	case "struct", "class", "enum", "typedef", "using":
		return true
	}
	if _, ok := modifierWords[t.Text]; ok {
		switch t.Text {
		case "sample", "linear", "centroid", "shared", "uniform", "in", "out", "inout", "precise", "unorm", "snorm":
			// These double as variable names; they are modifiers only before a type or another modifier.
			n := p.peek(1)
			if n.Kind != Identifier {
				return false
			}
			return true
		}
		return true
	}
	if reservedWords[t.Text] {
		return false
	}
	end, ok := p.scanType(p.pos)
	if !ok {
		return false
	}
	n := p.toks[end]
	return n.Kind == Identifier && !reservedWords[n.Text]
}

func (p *parser) parseFor(start Span, attrs []*Attribute) Stmt {
	p.pos++
	s := &ForStmt{Attrs: attrs}
	p.expect(LParen, "'(' after for")
	if !p.enter() {
		return &BadStmt{p.finish(start)}
	}
	istart := p.startSpan()
	switch {
	case p.at(Semicolon):
	case p.isDeclStart():
		d := p.parseDecl(ctxLocal, "")
		if d != nil {
			s.Init = &DeclStmt{node: p.finish(istart), Decl: d}
		}
	default:
		x := p.parseExpr()
		s.Init = &ExprStmt{node: p.finish(istart), X: x}
	}
	p.expect(Semicolon, "';' after the for initializer")
	if !p.at(Semicolon) {
		s.Cond = p.parseExpr()
	}
	p.expect(Semicolon, "';' after the for condition")
	if !p.at(RParen) {
		s.Step = p.parseExpr()
	}
	p.leave()
	p.expect(RParen, "')' to close the for header")
	s.Body = p.parseStmt()
	s.node = p.finish(start)
	return s
}

func (p *parser) parseSwitch(start Span, attrs []*Attribute) Stmt {
	p.pos++
	s := &SwitchStmt{Attrs: attrs}
	s.Selector = p.parseCondition("switch")
	if !p.expect(LBrace, "'{' to start the switch body") {
		s.node = p.finish(start)
		return s
	}
	if !p.enter() {
		return s
	}
	for !p.at(RBrace) && !p.eof() {
		sec := &SwitchSection{}
		sstart := p.startSpan()
		for p.atWord("case") || p.atWord("default") {
			lstart := p.startSpan()
			l := &SwitchLabel{IsDefault: p.tok().Text == "default"}
			p.pos++
			if !l.IsDefault {
				l.Value = p.parseCond()
			}
			p.expect(Colon, "':' after the case label")
			l.node = p.finish(lstart)
			sec.Labels = append(sec.Labels, l)
		}
		if len(sec.Labels) == 0 {
			p.errAt(core.SyntaxUnexpectedToken, "unexpected '"+tokenText(p.tok())+"' in a switch; statements go after a case or default label", p.tok().Span, p.pos)
		}
		for !p.at(RBrace) && !p.eof() && !p.atWord("case") && !p.atWord("default") {
			before := p.pos
			if p.at(Pragma) {
				p.pos++
				continue
			}
			sec.Stmts = append(sec.Stmts, p.parseStmt())
			if p.pos == before {
				p.pos++
			}
		}
		sec.node = p.finish(sstart)
		s.Sections = append(s.Sections, sec)
	}
	p.leave()
	p.expect(RBrace, "'}' to close the switch")
	s.node = p.finish(start)
	return s
}
