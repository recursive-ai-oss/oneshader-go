package syntax

import (
	"errors"
	"math"
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/diag"
)

func (p *parser) bad() *BadExpr { return &BadExpr{node{p.startSpan()}} }

// parseExpr parses an expression with the comma operator.
func (p *parser) parseExpr() Expr {
	start := p.startSpan()
	left := p.parseAssign()
	for p.at(Comma) && !p.stopped {
		p.pos++
		right := p.parseAssign()
		left = &CommaExpr{node: p.finish(start), L: left, R: right}
	}
	return left
}

var assignOps = map[Kind]string{
	Equal: "=", PlusEqual: "+=", MinusEqual: "-=", StarEqual: "*=", SlashEqual: "/=", PercentEqual: "%=",
	AmpEqual: "&=", PipeEqual: "|=", CaretEqual: "^=", LessLessEqual: "<<=", GreaterGreaterEqual: ">>=",
}

// parseAssign parses an assignment-level expression (no comma).
func (p *parser) parseAssign() Expr {
	if !p.enter() {
		return p.bad()
	}
	defer p.leave()
	start := p.startSpan()
	left := p.parseCond()
	if op, ok := assignOps[p.tok().Kind]; ok {
		p.pos++
		right := p.parseAssignRHS()
		return &AssignExpr{node: p.finish(start), Op: op, Target: left, Value: right}
	}
	return left
}

func (p *parser) parseAssignRHS() Expr {
	if p.at(LBrace) {
		return p.parseInitList()
	}
	return p.parseAssign()
}

func (p *parser) parseCond() Expr {
	start := p.startSpan()
	c := p.parseBinary(1)
	if !p.at(Question) {
		return c
	}
	p.pos++
	e := &CondExpr{Cond: c}
	e.Then = p.parseAssign()
	if !p.expect(Colon, "':' in the conditional expression") {
		e.Else = p.bad()
	} else {
		e.Else = p.parseAssign()
	}
	e.node = p.finish(start)
	return e
}

// chainTooLong reports (once, stopping the parse) that a run of operators on one operand is longer than
// the tree height allows: such a run builds a tree as tall as the run is long.
func (p *parser) chainTooLong(n int, at Span) bool {
	if n <= 16*p.maxNest {
		return false
	}
	p.errAt(diag.CodeSyntaxTooDeep, "this expression chains more than "+strconv.Itoa(16*p.maxNest)+
		" operators; split it into several statements", at, p.pos)
	p.stopped = true
	p.pos = len(p.toks) - 1
	return true
}

func binPrec(k Kind) int {
	switch k {
	case PipePipe:
		return 1
	case AmpAmp:
		return 2
	case Pipe:
		return 3
	case Caret:
		return 4
	case Amp:
		return 5
	case EqualEqual, BangEqual:
		return 6
	case Less, Greater, LessEqual, GreaterEqual:
		return 7
	case LessLess, GreaterGreater:
		return 8
	case Plus, Minus:
		return 9
	case Star, Slash, Percent:
		return 10
	}
	return 0
}

// parseBinary parses binary operators of precedence minPrec and above.
func (p *parser) parseBinary(minPrec int) Expr {
	start := p.startSpan()
	left := p.parseUnary()
	chain := 0
	for !p.stopped {
		t := p.tok()
		prec := binPrec(t.Kind)
		if prec == 0 || prec < minPrec {
			return left
		}
		p.pos++
		right := p.parseBinary(prec + 1)
		left = &BinaryExpr{node: p.finish(start), Op: t.Text, L: left, R: right}
		// A chain of operators builds a left-leaning tree; bound its height like any nesting.
		chain++
		if chain > 16*p.maxNest {
			p.errAt(diag.CodeSyntaxTooDeep, "this expression chains more than "+strconv.Itoa(16*p.maxNest)+
				" operators; split it into several statements", t.Span, p.pos)
			p.stopped = true
			p.pos = len(p.toks) - 1
			return left
		}
	}
	return left
}

type prefixItem struct {
	start Span
	op    string   // unary operator, or "" for a cast
	typ   TypeExpr // cast type
}

var unaryOps = map[Kind]string{
	Plus: "+", Minus: "-", Bang: "!", Tilde: "~", PlusPlus: "pre++", MinusMinus: "pre--",
}

func (p *parser) parseUnary() Expr {
	var items []prefixItem
	for !p.stopped {
		t := p.tok()
		if op, ok := unaryOps[t.Kind]; ok {
			items = append(items, prefixItem{start: t.Span, op: op})
			p.pos++
			if p.chainTooLong(len(items), t.Span) {
				return p.bad()
			}
			continue
		}
		if t.Kind == LParen && p.isCastAhead() {
			p.pos++
			typ := p.parseTypeSpec(true)
			p.expect(RParen, "')' to close the cast")
			items = append(items, prefixItem{start: t.Span, typ: typ})
			if p.chainTooLong(len(items), t.Span) {
				return p.bad()
			}
			continue
		}
		break
	}
	x := p.parsePostfix()
	for i := len(items) - 1; i >= 0; i-- {
		it := items[i]
		n := p.finish(it.start)
		if it.op != "" {
			x = &UnaryExpr{node: n, Op: it.op, X: x}
		} else {
			x = &CastExpr{node: n, Type: it.typ, X: x}
		}
	}
	return x
}

// isCastAhead reports whether the '(' here starts a cast: a known type in parentheses followed by
// something that can start an operand.
func (p *parser) isCastAhead() bool {
	end, ok := p.scanType(p.pos + 1)
	if !ok || p.toks[end].Kind != RParen || !p.isTypeAt(p.pos+1, end) {
		return false
	}
	n := p.peekAt(end + 1)
	switch n.Kind {
	case Identifier:
		return !(n.Text == "else")
	case IntLiteral, FloatLiteral, StringLiteral, CharLiteral, LParen, Bang, Tilde, PlusPlus, MinusMinus, Plus, Minus:
		return true
	}
	return false
}

func (p *parser) peekAt(i int) *Token {
	if i >= len(p.toks) {
		i = len(p.toks) - 1
	}
	return &p.toks[i]
}

func (p *parser) parsePostfix() Expr {
	start := p.startSpan()
	x := p.parsePrimary()
	for n := 1; !p.stopped; n++ {
		t := p.tok()
		if p.chainTooLong(n, t.Span) {
			return x
		}
		switch t.Kind {
		case Dot:
			p.pos++
			m := p.tok()
			if m.Kind != Identifier {
				p.expected("a member name after '.'")
				return x
			}
			p.pos++
			mem := &MemberExpr{X: x, Member: Ident{Text: m.Text, Span: m.Span}}
			mem.node = p.finish(start)
			x = mem
			if p.at(Less) && p.templateCallAhead() {
				call := &CallExpr{Callee: mem}
				call.TemplateArgs = p.parseTemplateArgs()
				p.expect(LParen, "'(' after the template arguments")
				call.Args = p.parseArgs()
				call.node = p.finish(start)
				x = call
			}
		case LBracket:
			p.pos++
			if !p.enter() {
				return x
			}
			idx := p.parseExpr()
			p.leave()
			p.expect(RBracket, "']' to close the index")
			x = &IndexExpr{node: p.finish(start), X: x, Index: idx}
		case LParen:
			p.pos++
			call := &CallExpr{Callee: x}
			call.Args = p.parseArgs()
			call.node = p.finish(start)
			x = call
		case PlusPlus:
			p.pos++
			x = &UnaryExpr{node: p.finish(start), Op: "post++", X: x}
		case MinusMinus:
			p.pos++
			x = &UnaryExpr{node: p.finish(start), Op: "post--", X: x}
		default:
			return x
		}
	}
	return x
}

// templateCallAhead reports whether the '<' here opens explicit template arguments of a call.
func (p *parser) templateCallAhead() bool {
	end, ok := p.scanAngles(p.pos)
	return ok && (p.peekAt(end).Kind == LParen || p.peekAt(end).Kind == ColonColon)
}

// parseArgs parses call arguments after the '(' up to and including the ')'.
func (p *parser) parseArgs() []Expr {
	var args []Expr
	if !p.enter() {
		return args
	}
	defer p.leave()
	if p.accept(RParen) {
		return args
	}
	for !p.stopped {
		args = append(args, p.parseInitializer())
		if p.accept(Comma) {
			continue
		}
		break
	}
	p.expect(RParen, "')' to close the argument list")
	return args
}

func (p *parser) parsePrimary() Expr {
	t := p.tok()
	start := t.Span
	switch t.Kind {
	case IntLiteral, FloatLiteral:
		p.pos++
		return p.numberLiteral(t)
	case StringLiteral:
		p.pos++
		txt := t.Text
		if len(txt) >= 2 {
			txt = txt[1 : len(txt)-1]
		}
		return &LiteralExpr{node: node{start}, Kind: LiteralString, Text: txt}
	case CharLiteral:
		p.pos++
		return &LiteralExpr{node: node{start}, Kind: LiteralChar, Text: t.Text}
	case LParen:
		p.pos++
		if !p.enter() {
			return p.bad()
		}
		x := p.parseExpr()
		p.leave()
		p.expect(RParen, "')' to close the parenthesis")
		return &ParenExpr{node: p.finish(start), X: x}
	case LBrace:
		return p.parseInitList()
	case InvalidNumber, UnterminatedString, UnterminatedChar:
		// The lexer has reported it already; keep the place in the tree without a second error.
		p.pos++
		return &BadExpr{node{start}}
	case Unknown:
		p.errAt(diag.CodeSyntaxStrayCharacter, "unexpected character '"+t.Text+"'; remove it", t.Span, p.pos)
		p.pos++
		return &BadExpr{node{start}}
	case Identifier:
		switch t.Text {
		case "true", "false":
			p.pos++
			return &LiteralExpr{node: node{start}, Kind: LiteralBool, Text: t.Text}
		case "this":
			p.pos++
			return &ThisExpr{node{start}}
		case "sizeof":
			return p.parseSizeof()
		}
		if reservedWords[t.Text] {
			p.errAt(diag.CodeSyntaxExpectedExpression, "expected an expression, found '"+t.Text+"'", t.Span, p.pos)
			return p.bad()
		}
		return p.parseNameExpr()
	case ColonColon:
		return p.parseNameExpr()
	}
	p.errAt(diag.CodeSyntaxExpectedExpression, "expected an expression here, found '"+tokenText(t)+"'", t.Span, p.pos)
	return p.bad()
}

func (p *parser) parseSizeof() Expr {
	start := p.startSpan()
	p.pos++
	s := &SizeofExpr{}
	if p.at(LParen) {
		if end, ok := p.scanType(p.pos + 1); ok && (p.toks[end].Kind == RParen || p.toks[end].Kind == LBracket) && p.isTypeAt(p.pos+1, end) {
			p.pos++
			s.Type = p.parseTypeSpec(true)
			s.Dims = p.parseDims()
			p.expect(RParen, "')' to close sizeof")
			s.node = p.finish(start)
			return s
		}
	}
	s.X = p.parseUnary()
	s.node = p.finish(start)
	return s
}

// parseNameExpr parses a name used as a value, a call, or a construction.
func (p *parser) parseNameExpr() Expr {
	start := p.startSpan()
	var q QualifiedName
	if p.accept(ColonColon) {
		q.Global = true
	}
	var targs []*TemplateArg
	for {
		t := p.tok()
		if t.Kind != Identifier || reservedWords[t.Text] {
			p.expected("a name after '::'")
			break
		}
		p.pos++
		q.Parts = append(q.Parts, Ident{Text: t.Text, Span: t.Span})
		if p.at(Less) && p.allowsAngles(t.Text) && p.templateCallAhead() {
			targs = p.parseTemplateArgs()
		}
		if p.at(ColonColon) && p.peek(1).Kind == Identifier {
			if targs != nil {
				q.Parts[len(q.Parts)-1].Args, targs = targs, nil
			}
			p.pos++
			continue
		}
		break
	}
	if p.at(LParen) {
		p.pos++
		if p.isTypeName(q) {
			nt := &NamedType{Name: q, Args: targs, node: p.finish(start)}
			c := &ConstructExpr{Type: nt}
			c.Args = p.parseArgs()
			c.node = p.finish(start)
			return c
		}
		call := &CallExpr{Callee: &NameExpr{node: p.finish(start), Name: q}, TemplateArgs: targs}
		call.Args = p.parseArgs()
		call.node = p.finish(start)
		return call
	}
	return &NameExpr{node: p.finish(start), Name: q}
}

// numberLiteral converts a literal token, reporting values that do not fit.
func (p *parser) numberLiteral(t *Token) Expr {
	lit := &LiteralExpr{node: node{t.Span}, Text: t.Text}
	s := t.Text
	if t.Kind == IntLiteral {
		lit.Kind = LiteralInt
		end := len(s)
		for end > 0 && strings.IndexByte("uUlL", s[end-1]) >= 0 {
			end--
		}
		// Hex digits can end in a letter that is also a suffix only for u and l, which are not hex digits.
		digits := s[:end]
		lit.Suffix = asciiLower(s[end:])
		base := 10
		switch {
		case len(digits) > 2 && digits[0] == '0' && (digits[1] == 'x' || digits[1] == 'X'):
			base = 16
			digits = digits[2:]
		case len(digits) > 1 && digits[0] == '0':
			base = 8
			digits = digits[1:]
		}
		v, err := strconv.ParseUint(digits, base, 64)
		switch {
		case err == nil:
			lit.Uint = v
		case errors.Is(err, strconv.ErrRange):
			p.errAt(diag.CodeSyntaxBadLiteral, "the integer literal "+s+" does not fit in 64 bits; use a smaller value", t.Span, p.pos-1)
		default:
			p.errAt(diag.CodeSyntaxBadLiteral, "the literal "+s+" has a digit that is not valid in "+baseName(base)+"; check the digits", t.Span, p.pos-1)
		}
		return lit
	}
	lit.Kind = LiteralFloat
	end := len(s)
	if end > 0 && strings.IndexByte("fFhHlL", s[end-1]) >= 0 {
		end--
		lit.Suffix = asciiLower(s[end:])
	}
	v, err := strconv.ParseFloat(s[:end], 64)
	if err != nil || math.IsInf(v, 0) {
		if errors.Is(err, strconv.ErrRange) && math.IsInf(v, 0) {
			p.errAt(diag.CodeSyntaxBadLiteral, "the float literal "+s+" is too large; use a smaller value", t.Span, p.pos-1)
		}
		v = 0
	}
	lit.Float = v
	return lit
}

func baseName(b int) string {
	switch b {
	case 8:
		return "an octal number"
	case 16:
		return "a hexadecimal number"
	}
	return "a decimal number"
}

// asciiLower lowercases A-Z only; literal suffixes are ASCII and must not fold other characters.
func asciiLower(s string) string {
	b := []byte(s)
	for i, c := range b {
		if c >= 'A' && c <= 'Z' {
			b[i] = c + 'a' - 'A'
		}
	}
	return string(b)
}
