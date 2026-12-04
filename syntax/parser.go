package syntax

import (
	"context"
	"strconv"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/internal/core"
)

type undoRec struct {
	idx int
	tok Token
}

type parser struct {
	toks    []Token
	pos     int
	bag     *diag.Bag
	maxNest int
	depth   int
	lastErr int
	spec    int
	failed  bool
	stopped bool
	undo    []undoRec

	types     map[string]bool
	templates map[string]bool
}

// ParseOptions configure Parse. The zero value is valid.
type ParseOptions struct {
	// MaxNesting bounds the nesting of blocks, parentheses and brackets (default 256); deeper input is the
	// error OSH0203 and parsing stops there.
	MaxNesting int
	// Bag, when set, receives the diagnostics so that several phases can share one error cap; Unit.Diagnostics
	// is then empty.
	Bag *diag.Bag
	// Context ends the parse early when it is done. Nil never stops. Ignored when Bag is set: the bag's own
	// Context applies.
	Context context.Context
}

// Parse builds the syntax tree of a preprocessed token list (which must end with EndOfFile; one is added
// if it does not). opts may be nil. The parser recovers from errors and keeps going, leaving Bad nodes
// where it skipped input; the errors are in Unit.Diagnostics (or in ParseOptions.Bag).
//
// Parse restores the tokens it split while reading ">>" in template argument lists, so the slice is
// unchanged on return.
func Parse(tokens []Token, opts *ParseOptions) *Unit {
	var o ParseOptions
	if opts != nil {
		o = *opts
	}
	bag := o.Bag
	own := bag == nil
	if own {
		bag = diag.NewBag(0)
		bag.Context = o.Context
	}
	maxNesting := o.MaxNesting
	if maxNesting <= 0 {
		maxNesting = core.DefaultMaxNesting
	}
	if len(tokens) == 0 || tokens[len(tokens)-1].Kind != EndOfFile {
		eof := Token{Kind: EndOfFile}
		if len(tokens) > 0 {
			eof.Span = tokens[len(tokens)-1].Span
			eof.Span.Offset += eof.Span.Length
			eof.Span.Column += eof.Span.Length
			eof.Span.Length = 0
		}
		tokens = append(tokens[:len(tokens):len(tokens)], eof)
	}
	p := &parser{toks: tokens, bag: bag, maxNest: maxNesting, lastErr: -1,
		types: map[string]bool{}, templates: map[string]bool{}}
	u := p.parseUnit()
	if own {
		u.Diagnostics = bag.Items
	}
	for i := len(p.undo) - 1; i >= 0; i-- {
		p.toks[p.undo[i].idx] = p.undo[i].tok
	}
	return u
}

// ---- token access ----

func (p *parser) tok() *Token { return &p.toks[p.pos] }

func (p *parser) peek(n int) *Token {
	i := p.pos + n
	if i >= len(p.toks) {
		i = len(p.toks) - 1
	}
	return &p.toks[i]
}

func (p *parser) at(k Kind) bool { return p.toks[p.pos].Kind == k }

func (p *parser) atWord(w string) bool {
	t := &p.toks[p.pos]
	return t.Kind == Identifier && t.Text == w
}

func (p *parser) eof() bool { return p.toks[p.pos].Kind == EndOfFile }

func (p *parser) next() *Token {
	t := &p.toks[p.pos]
	if t.Kind != EndOfFile {
		p.pos++
	}
	return t
}

func (p *parser) accept(k Kind) bool {
	if p.toks[p.pos].Kind == k {
		p.pos++
		return true
	}
	return false
}

func (p *parser) acceptWord(w string) bool {
	if p.atWord(w) {
		p.pos++
		return true
	}
	return false
}

// startSpan returns the span of the token at index i, used as the start of a node.
func (p *parser) startSpan() Span { return p.toks[p.pos].Span }

// finish sets the node's span from start to the last consumed token.
func (p *parser) finish(start Span) node {
	end := start
	if p.pos > 0 {
		last := p.toks[p.pos-1].Span
		if last.File == start.File && last.Offset+last.Length >= start.Offset {
			end.Length = last.Offset + last.Length - start.Offset
			return node{end}
		}
	}
	return node{end}
}

// ---- diagnostics and recovery ----

func (p *parser) errAt(code diag.Code, msg string, sp Span, tokIdx int) {
	if p.spec > 0 {
		p.failed = true
		return
	}
	if p.stopped || tokIdx == p.lastErr {
		return
	}
	p.lastErr = tokIdx
	p.bag.Add(diag.Diagnostic{Severity: diag.Error, Code: code, Message: msg, Span: sp})
}

// prevEnd is the position just after the previous token.
func (p *parser) prevEnd() Span {
	if p.pos == 0 {
		return p.toks[0].Span
	}
	s := p.toks[p.pos-1].Span
	s.Column += s.Length
	s.Offset += s.Length
	s.Length = 0
	return s
}

// expected reports a missing token: at the end of the previous token when the offending one starts a
// new line (where the writer forgot something), otherwise at the offending token.
func (p *parser) expected(what string) {
	t := &p.toks[p.pos]
	sp := t.Span
	if p.pos > 0 && (t.Kind == EndOfFile || t.Flags&AtLineStart != 0) {
		sp = p.prevEnd()
	}
	p.errAt(diag.CodeSyntaxExpected, "expected "+what+"; add it here", sp, p.pos)
}

func (p *parser) expect(k Kind, what string) bool {
	if p.accept(k) {
		return true
	}
	p.expected(what)
	return false
}

// enter counts one level of nesting; false means the limit is exceeded and parsing has been stopped.
func (p *parser) enter() bool {
	p.depth++
	if p.depth > p.maxNest {
		p.errAt(diag.CodeSyntaxTooDeep, "this nests more than "+strconv.Itoa(p.maxNest)+
			" levels deep; flatten the code or split it into functions", p.toks[p.pos].Span, p.pos)
		p.stopped = true
		p.pos = len(p.toks) - 1
		return false
	}
	return true
}

func (p *parser) leave() { p.depth-- }

// skipToSemicolon skips the rest of a broken statement: through the next ';', stopping before a '}' or
// at a token that starts a new line.
func (p *parser) skipPastSemicolon() {
	first := true
	for !p.eof() {
		t := p.tok()
		if t.Kind == Semicolon {
			p.pos++
			return
		}
		if t.Kind == RBrace || (!first && t.Flags&AtLineStart != 0) {
			return
		}
		first = false
		p.pos++
	}
}

// endStatement consumes the ';' that ends a statement or declaration. When it is missing it reports it
// once and skips the broken rest of the statement unless the next token starts a new line.
func (p *parser) endStatement(what string) {
	if p.accept(Semicolon) {
		return
	}
	p.expected(what)
	t := p.tok()
	if t.Kind != EndOfFile && t.Flags&AtLineStart == 0 {
		p.skipPastSemicolon()
	}
}

// ---- known names ----

var scalarTypes = map[string]bool{
	"bool": true, "int": true, "uint": true, "dword": true, "half": true, "float": true, "double": true,
	"min16float": true, "min10float": true, "min16int": true, "min12int": true, "min16uint": true,
	"int8_t": true, "uint8_t": true, "int16_t": true, "uint16_t": true, "int32_t": true, "uint32_t": true,
	"int64_t": true, "uint64_t": true, "float16_t": true, "float32_t": true, "float64_t": true,
	"bfloat16_t": true,
}

var plainBuiltinTypes = map[string]bool{
	"void": true, "string": true, "sampler": true, "SamplerState": true, "SamplerComparisonState": true,
	"ByteAddressBuffer": true, "RWByteAddressBuffer": true, "RaytracingAccelerationStructure": true,
	"vector": true, "matrix": true,
}

var genericBuiltinTypes = map[string]bool{
	"vector": true, "matrix": true, "Texture1D": true, "Texture1DArray": true, "Texture2D": true,
	"Texture2DArray": true, "Texture2DMS": true, "Texture2DMSArray": true, "Texture3D": true,
	"TextureCube": true, "TextureCubeArray": true, "RWTexture1D": true, "RWTexture1DArray": true,
	"RWTexture2D": true, "RWTexture2DArray": true, "RWTexture3D": true, "Buffer": true, "RWBuffer": true,
	"StructuredBuffer": true, "RWStructuredBuffer": true, "AppendStructuredBuffer": true,
	"ConsumeStructuredBuffer": true, "ConstantBuffer": true, "TextureBuffer": true,
	"RasterizerOrderedBuffer": true, "RasterizerOrderedStructuredBuffer": true,
	"RasterizerOrderedTexture1D": true, "RasterizerOrderedTexture1DArray": true,
	"RasterizerOrderedTexture2D": true, "RasterizerOrderedTexture2DArray": true,
	"RasterizerOrderedTexture3D": true, "CooperativeMatrix": true, "InputPatch": true, "OutputPatch": true,
	"PointStream": true, "LineStream": true, "TriangleStream": true, "FeedbackTexture2D": true,
}

// isBuiltinType reports whether name is a built-in type name: a scalar, a vector or matrix of one
// (float4, uint2x3), or a resource and sampler type.
func isBuiltinType(name string) bool {
	if scalarTypes[name] || plainBuiltinTypes[name] || genericBuiltinTypes[name] {
		return true
	}
	if strippedDigits(name) {
		return true
	}
	return false
}

// strippedDigits recognises scalar names followed by 1-4 or NxM.
func strippedDigits(name string) bool {
	n := len(name)
	if n < 2 {
		return false
	}
	end := n
	if name[end-1] >= '1' && name[end-1] <= '4' {
		end--
		if end >= 2 && name[end-1] == 'x' && name[end-2] >= '1' && name[end-2] <= '4' {
			end -= 2
		}
		return scalarTypes[name[:end]]
	}
	return false
}

func (p *parser) isTypeName(q QualifiedName) bool {
	if len(q.Parts) == 0 {
		return false
	}
	last := q.Last()
	if len(q.Parts) == 1 && !q.Global {
		if isBuiltinType(last) {
			return true
		}
	}
	return p.types[last]
}

func (p *parser) allowsAngles(name string) bool {
	return genericBuiltinTypes[name] || p.templates[name]
}

var reservedWords = map[string]bool{
	"if": true, "else": true, "for": true, "while": true, "do": true, "switch": true, "case": true,
	"default": true, "break": true, "continue": true, "return": true, "discard": true, "struct": true,
	"class": true, "enum": true, "typedef": true, "cbuffer": true, "tbuffer": true, "namespace": true,
	"template": true, "true": true, "false": true, "this": true, "sizeof": true, "using": true,
	"operator": true,
}

// scanType looks ahead from token index i for a type name and returns the index after it. It reads
// tokens only; it builds nothing and reports nothing.
func (p *parser) scanType(i int) (int, bool) {
	t := func(j int) *Token {
		if j >= len(p.toks) {
			j = len(p.toks) - 1
		}
		return &p.toks[j]
	}
	if t(i).Kind == ColonColon {
		i++
	}
	if t(i).Kind != Identifier || reservedWords[t(i).Text] {
		return i, false
	}
	if t(i).Text == "unsigned" && t(i+1).Kind == Identifier {
		i++
	}
	name := t(i).Text
	i++
	for {
		if t(i).Kind == Less && p.allowsAngles(name) {
			j, ok := p.scanAngles(i)
			if !ok {
				return i, false
			}
			i = j
		}
		if t(i).Kind == ColonColon && t(i+1).Kind == Identifier {
			name = t(i + 1).Text
			i += 2
			continue
		}
		return i, true
	}
}

// scanAngles skips a balanced <...> list starting at index i (a '<') and returns the index after the
// closing '>'. It gives up at ';', braces and the end of input.
func (p *parser) scanAngles(i int) (int, bool) {
	depth := 0
	for ; i < len(p.toks); i++ {
		switch p.toks[i].Kind {
		case Less:
			depth++
		case Greater:
			depth--
		case GreaterGreater:
			if depth == 1 {
				// The ">>" closes this list and the one around it; the token is left for the outer list.
				return i, true
			}
			depth -= 2
		case Semicolon, LBrace, RBrace, EndOfFile:
			return i, false
		}
		if depth == 0 {
			return i + 1, true
		}
		if depth < 0 {
			return i, false
		}
	}
	return i, false
}
