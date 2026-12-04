package preprocess

import (
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/syntax"
)

// defineTokens handles the tokens after "#define": name, optional parameter list, replacement list.
func (pp *pre) defineTokens(toks []syntax.Token, at diag.Span) {
	bad := func(msg string, sp diag.Span) {
		if !sp.IsKnown() {
			sp = at
		}
		pp.report(diag.Error, diag.CodeBadMacroName, msg, sp)
	}
	if len(toks) == 0 || toks[0].Kind != syntax.Identifier {
		sp := at
		if len(toks) > 0 {
			sp = toks[0].Span
		}
		bad("#define needs a macro name made of letters, digits and underscores, not starting with a digit", sp)
		return
	}
	m := &macro{name: toks[0].Text}
	rest := toks[1:]
	if len(rest) > 0 && rest[0].Kind == syntax.LParen && rest[0].Flags&syntax.LeadingSpace == 0 {
		m.fn = true
		i := 1
		closed := false
		if i < len(rest) && rest[i].Kind == syntax.RParen {
			closed = true
			i++
		} else {
			for i < len(rest) {
				t := rest[i]
				switch t.Kind {
				case syntax.Ellipsis:
					m.variadic = true
					m.params = append(m.params, "__VA_ARGS__")
					i++
				case syntax.Identifier:
					m.params = append(m.params, t.Text)
					i++
					if i < len(rest) && rest[i].Kind == syntax.Ellipsis { // name... (named variadic)
						m.variadic = true
						i++
					}
				default:
					bad("the parameter list of macro "+m.name+" has something that is not a parameter name; use names separated by commas", t.Span)
					return
				}
				if i < len(rest) && rest[i].Kind == syntax.Comma && !m.variadic {
					i++
					continue
				}
				if i < len(rest) && rest[i].Kind == syntax.RParen {
					closed = true
					i++
				}
				break
			}
		}
		if !closed {
			bad("the parameter list of macro "+m.name+" is missing its ')'", toks[0].Span)
			return
		}
		rest = rest[i:]
	}
	idx := map[string]int{}
	for i, p := range m.params {
		idx[p] = i
	}
	for i := 0; i < len(rest); i++ {
		t := rest[i]
		bt := bodyTok{tok: t, param: -1}
		switch {
		case m.fn && t.Kind == syntax.Hash:
			if i+1 < len(rest) && rest[i+1].Kind == syntax.Identifier {
				if pi, ok := idx[rest[i+1].Text]; ok {
					bt.param, bt.stringify, bt.tok = pi, true, rest[i+1]
					i++
					break
				}
			}
			pp.report(diag.Error, diag.CodeStringifyNeedsParameter,
				"'#' in a function-like macro must be followed by a parameter name; write \\# if you meant the character", t.Span)
			return
		case t.Kind == syntax.HashHash && i > 0 && i+1 < len(rest):
			bt.paste = true
		case t.Kind == syntax.Identifier && m.fn:
			if pi, ok := idx[t.Text]; ok {
				bt.param = pi
			}
		}
		m.body = append(m.body, bt)
	}
	if old, ok := pp.macros[m.name]; ok && old.builtin == 0 && !sameMacro(old, m) {
		sp := toks[0].Span
		pp.report(diag.Warning, diag.CodeMacroRedefined, "macro "+m.name+" is redefined with a different body; the new definition wins", sp)
	}
	pp.macros[m.name] = m
}

func sameMacro(a, b *macro) bool {
	if a.fn != b.fn || a.variadic != b.variadic || len(a.params) != len(b.params) || len(a.body) != len(b.body) {
		return false
	}
	for i := range a.params {
		if a.params[i] != b.params[i] {
			return false
		}
	}
	for i := range a.body {
		x, y := a.body[i], b.body[i]
		if x.tok.Text != y.tok.Text || x.param != y.param || x.stringify != y.stringify || x.paste != y.paste {
			return false
		}
		if i > 0 && x.tok.HasSpace() != y.tok.HasSpace() {
			return false
		}
	}
	return true
}

// ---- the token reader: a stack of replacement lists over the file's token stream ----

type rframe struct {
	toks  []syntax.Token
	i     int
	macro *macro // disabled while the frame is active
}

type reader struct {
	pp        *pre
	stack     []rframe
	main      bool
	baseDepth int
	inherit   []*macro
	// sub marks a reader over an argument that is being expanded in isolation: the tokens of its first
	// frame were already counted when the call collected them, so counting them again at every level of
	// nesting would make a deeply nested call run out of steps before it reaches the nesting limit.
	sub bool
	// nframes is the number of replacement lists on the stack that belong to a macro.
	nframes int
}

// raw returns the next unexpanded token: from the innermost replacement list, else from the file (main
// reader only), else EndOfFile.
func (r *reader) raw() syntax.Token {
	pp := r.pp
	for len(r.stack) > 0 {
		f := &r.stack[len(r.stack)-1]
		if f.i < len(f.toks) {
			t := f.toks[f.i]
			f.i++
			if !(r.sub && len(r.stack) == 1) && !pp.step(t.Span) {
				return syntax.Token{Kind: syntax.EndOfFile, Span: t.Span}
			}
			return t
		}
		if f.macro != nil {
			r.nframes--
		}
		r.stack = r.stack[:len(r.stack)-1]
	}
	if r.main {
		return pp.rawNext()
	}
	return syntax.Token{Kind: syntax.EndOfFile}
}

func (r *reader) pushBack(t syntax.Token) {
	r.stack = append(r.stack, rframe{toks: []syntax.Token{t}})
}

func (r *reader) disabled(m *macro) bool {
	for i := range r.stack {
		if r.stack[i].macro == m {
			return true
		}
	}
	for _, x := range r.inherit {
		if x == m {
			return true
		}
	}
	return false
}

func (r *reader) active() []*macro {
	out := append([]*macro(nil), r.inherit...)
	for i := range r.stack {
		if r.stack[i].macro != nil {
			out = append(out, r.stack[i].macro)
		}
	}
	return out
}

// maxFramesPerLevel bounds how many replacement lists may be open at once, as a multiple of
// Limits.MaxMacroNesting. A chain of object-like macros that each end in the next one is not recursion
// (the rescan is iterative), so it may run deeper than argument nesting, but never without bound.
const maxFramesPerLevel = 16

// tooDeep reports whether one more expansion would pass the nesting limits: calls nested inside
// arguments count against MaxMacroNesting, replacement lists open at once against sixteen times it.
func (r *reader) tooDeep() bool {
	max := r.pp.lim.MaxMacroNesting
	return r.baseDepth+1 > max || r.nframes+1 > max*maxFramesPerLevel
}

func (pp *pre) step(sp diag.Span) bool {
	pp.steps++
	if pp.steps > pp.lim.MaxExpansionSteps {
		pp.stop(diag.CodePreprocessorLimit, "macro expansion did more than "+strconv.Itoa(pp.lim.MaxExpansionSteps)+
			" steps; look for a macro that expands into itself repeatedly, or raise Limits.MaxExpansionSteps", sp)
		return false
	}
	return true
}

// next returns the next token with macros expanded.
func (r *reader) next() syntax.Token {
	pp := r.pp
	for {
		t := r.raw()
		if pp.stopped {
			return syntax.Token{Kind: syntax.EndOfFile, Span: t.Span}
		}
		if t.Kind != syntax.Identifier {
			return t
		}
		m := pp.macros[t.Text]
		if m == nil || r.disabled(m) {
			return t
		}
		if !pp.step(t.Span) {
			return syntax.Token{Kind: syntax.EndOfFile, Span: t.Span}
		}
		if m.builtin != 0 {
			return pp.builtin(m, t)
		}
		if r.tooDeep() {
			pp.stop(diag.CodeMacroNesting, "macro expansion nests more than "+strconv.Itoa(pp.lim.MaxMacroNesting)+
				" levels deep; look for macros that call each other in a long chain, or raise Limits.MaxMacroNesting", t.Span)
			return syntax.Token{Kind: syntax.EndOfFile, Span: t.Span}
		}
		if !m.fn {
			r.push(pp.objectBody(m, t), m)
			continue
		}
		n := r.raw()
		if n.Kind != syntax.LParen {
			if n.Kind != syntax.EndOfFile {
				r.pushBack(n)
			}
			return t
		}
		args, ok := r.collectArgs(m, t)
		if !ok {
			continue
		}
		repl := r.substitute(m, args, t)
		if pp.stopped {
			return syntax.Token{Kind: syntax.EndOfFile, Span: t.Span}
		}
		r.push(repl, m)
	}
}

func (r *reader) push(toks []syntax.Token, m *macro) {
	if m != nil {
		r.nframes++
	}
	r.stack = append(r.stack, rframe{toks: toks, macro: m})
}

// objectBody returns the replacement list of an object-like macro used at use.
func (pp *pre) objectBody(m *macro, use syntax.Token) []syntax.Token {
	out := make([]syntax.Token, len(m.body))
	for i, b := range m.body {
		out[i] = pp.fromBody(b.tok, use, i == 0)
	}
	return out
}

func (pp *pre) fromBody(t, use syntax.Token, first bool) syntax.Token {
	t.Span = use.Span
	t.Flags |= syntax.FromMacro
	t.Flags &^= syntax.AtLineStart
	if first {
		t.Flags = t.Flags&^syntax.LeadingSpace | use.Flags&syntax.LeadingSpace
	}
	return t
}

func (pp *pre) builtin(m *macro, use syntax.Token) syntax.Token {
	f := pp.cur()
	t := syntax.Token{Span: use.Span, Flags: syntax.FromMacro | use.Flags&syntax.LeadingSpace}
	if m.builtin == 1 {
		t.Kind = syntax.IntLiteral
		t.Text = strconv.Itoa(use.Span.Line + f.lineDelta)
		return t
	}
	t.Kind = syntax.StringLiteral
	t.Text = `"` + strings.NewReplacer(`\`, `\\`, `"`, `\"`).Replace(f.fileName) + `"`
	return t
}

// collectArgs reads the arguments of a call whose '(' was just consumed.
func (r *reader) collectArgs(m *macro, name syntax.Token) ([][]syntax.Token, bool) {
	pp := r.pp
	if args, ok, done := r.collectInFrame(m, name); done {
		return args, ok
	}
	var args [][]syntax.Token
	var cur []syntax.Token
	depth := 0
	for {
		t := r.raw()
		if pp.stopped {
			return nil, false
		}
		if !r.sub && !pp.step(t.Span) {
			return nil, false
		}
		switch t.Kind {
		case syntax.EndOfFile:
			pp.report(diag.Error, diag.CodeUnterminatedMacroCall,
				"the call to macro "+m.name+" is missing its ')'; close the argument list", name.Span)
			return nil, false
		case syntax.LParen:
			depth++
		case syntax.RParen:
			if depth == 0 {
				args = append(args, cur)
				return r.checkArgs(m, args, name)
			}
			depth--
		case syntax.Comma:
			if depth == 0 && !(m.variadic && len(args) == len(m.params)-1) {
				args = append(args, cur)
				cur = nil
				continue
			}
		}
		cur = append(cur, t)
	}
}

// collectInFrame reads the arguments of a call that lies wholly inside the innermost replacement list
// (or the argument being expanded), sharing that list's tokens instead of copying them: a call nested
// a hundred levels deep would otherwise hold a hundred copies of its arguments. Arguments are only
// read afterwards (substitute clones what it changes). done is false when the call runs past the end of
// the list, which the general loop then reads token by token.
func (r *reader) collectInFrame(m *macro, name syntax.Token) (args [][]syntax.Token, ok, done bool) {
	if len(r.stack) == 0 {
		return nil, false, false
	}
	pp := r.pp
	f := &r.stack[len(r.stack)-1]
	depth, start := 0, f.i
	for j := f.i; j < len(f.toks); j++ {
		switch f.toks[j].Kind {
		case syntax.LParen:
			depth++
		case syntax.RParen:
			if depth > 0 {
				depth--
				continue
			}
			args = append(args, f.toks[start:j:j])
			// The general loop charges a step for the token in raw and another in collectArgs.
			per := 0
			if !(r.sub && len(r.stack) == 1) {
				per++
			}
			if !r.sub {
				per++
			}
			if n := per * (j + 1 - f.i); n > 0 {
				pp.steps += n - 1
				if !pp.step(name.Span) {
					return nil, false, true
				}
			}
			f.i = j + 1
			args, ok = r.checkArgs(m, args, name)
			return args, ok, true
		case syntax.Comma:
			if depth == 0 && !(m.variadic && len(args) == len(m.params)-1) {
				args = append(args, f.toks[start:j:j])
				start = j + 1
			}
		}
	}
	return nil, false, false
}

func (r *reader) checkArgs(m *macro, args [][]syntax.Token, name syntax.Token) ([][]syntax.Token, bool) {
	n := len(m.params)
	if len(args) == 1 && len(args[0]) == 0 && (n == 0 || n == 1 && m.variadic) {
		if n == 0 {
			return nil, true
		}
		return args, true
	}
	if m.variadic && len(args) == n-1 {
		args = append(args, nil)
	}
	if len(args) != n {
		r.pp.report(diag.Error, diag.CodeMacroArgumentCount, "macro "+m.name+" takes "+strconv.Itoa(n)+
			" argument"+plural(n)+" but the call gives "+strconv.Itoa(len(args))+"; fix the call", name.Span)
		return nil, false
	}
	return args, true
}

func plural(n int) string {
	if n == 1 {
		return ""
	}
	return "s"
}

// substitute builds the replacement list of a function-like macro call.
func (r *reader) substitute(m *macro, args [][]syntax.Token, use syntax.Token) []syntax.Token {
	pp := r.pp
	expanded := make([][]syntax.Token, len(args))
	have := make([]bool, len(args))
	expand := func(i int) []syntax.Token {
		if !have[i] {
			expanded[i] = pp.expandSlice(args[i], r.baseDepth+1, r.active())
			have[i] = true
		}
		return expanded[i]
	}
	var out []syntax.Token
	pendingPaste := false
	leftEmpty := false
	for i, b := range m.body {
		if pp.stopped {
			return nil
		}
		if b.paste {
			pendingPaste = true
			continue
		}
		pasteAfter := i+1 < len(m.body) && m.body[i+1].paste
		var items []syntax.Token
		switch {
		case b.param >= 0 && b.stringify:
			items = []syntax.Token{stringify(args[b.param], use)}
		case b.param >= 0 && (pendingPaste || pasteAfter):
			items = cloneToks(args[b.param])
		case b.param >= 0:
			items = cloneToks(expand(b.param))
		default:
			items = []syntax.Token{pp.fromBody(b.tok, use, false)}
		}
		if pendingPaste {
			pendingPaste = false
			switch {
			case len(items) == 0:
			case leftEmpty || len(out) == 0:
				out = append(out, items...)
			default:
				merged, ok := pp.paste(out[len(out)-1], items[0], use)
				if !ok {
					return nil
				}
				out[len(out)-1] = merged
				out = append(out, items[1:]...)
			}
		} else {
			if len(out) == 0 && len(items) > 0 {
				items[0].Flags = items[0].Flags&^syntax.LeadingSpace | use.Flags&syntax.LeadingSpace
			}
			out = append(out, items...)
		}
		leftEmpty = pasteAfter && len(items) == 0
		if !pp.step(use.Span) || pp.tooBig(len(out), use.Span) {
			return nil
		}
	}
	return out
}

func cloneToks(t []syntax.Token) []syntax.Token { return append([]syntax.Token(nil), t...) }

// stringify makes the string literal "#param" produces: argument tokens joined by single spaces, with
// backslashes and quotes escaped inside string and character literals.
func stringify(arg []syntax.Token, use syntax.Token) syntax.Token {
	var b strings.Builder
	b.WriteByte('"')
	for i, t := range arg {
		if i > 0 && t.Flags&syntax.LeadingSpace != 0 {
			b.WriteByte(' ')
		}
		if t.Kind == syntax.StringLiteral || t.Kind == syntax.CharLiteral {
			for j := 0; j < len(t.Text); j++ {
				c := t.Text[j]
				if c == '\\' || c == '"' {
					b.WriteByte('\\')
				}
				b.WriteByte(c)
			}
		} else {
			b.WriteString(t.Text)
		}
	}
	b.WriteByte('"')
	return syntax.Token{Kind: syntax.StringLiteral, Text: b.String(), Span: use.Span, Flags: syntax.FromMacro}
}

// paste joins two tokens with the ## operator; the result must lex as one token.
func (pp *pre) paste(a, b, use syntax.Token) (syntax.Token, bool) {
	text := a.Text + b.Text
	lx := syntax.NewLexer("<paste>", []byte(text), nil)
	t := lx.Next()
	rest := lx.Next()
	if rest.Kind != syntax.EndOfFile || t.Kind == syntax.EndOfFile || t.Kind == syntax.InvalidNumber ||
		t.Kind == syntax.Unknown || t.Kind == syntax.UnterminatedString || t.Kind == syntax.UnterminatedChar {
		pp.report(diag.Error, diag.CodeBadPaste, "pasting '"+a.Text+"' and '"+b.Text+
			"' with ## does not make one valid token; check the macro", use.Span)
		return syntax.Token{}, false
	}
	t.Span = a.Span
	t.Flags = a.Flags
	return t, true
}

// expandSlice fully expands toks in isolation (arguments, #if and #line operands). inherit lists macros
// that are being expanded around it and so stay unexpanded.
func (pp *pre) expandSlice(toks []syntax.Token, depth int, inherit []*macro) []syntax.Token {
	if len(toks) == 0 {
		return nil
	}
	sub := &reader{pp: pp, baseDepth: depth, inherit: inherit, sub: true}
	sub.stack = []rframe{{toks: toks}}
	out := make([]syntax.Token, 0, len(toks))
	for {
		t := sub.next()
		if t.Kind == syntax.EndOfFile {
			return out
		}
		out = append(out, t)
		if pp.tooBig(len(out), t.Span) {
			return out
		}
	}
}

// tooBig stops the compile when one macro expansion held in memory passes a quarter of MaxOutputTokens.
// The tokens that go to the output are streamed; replacement lists and expanded arguments are not, so a
// macro that multiplies its argument would otherwise fill memory before the output limit was reached.
func (pp *pre) tooBig(n int, sp diag.Span) bool {
	max := pp.lim.MaxOutputTokens / 4
	if n <= max {
		return false
	}
	pp.stop(diag.CodePreprocessorLimit, "one macro expansion grew past "+strconv.Itoa(max)+
		" tokens; look for a macro that repeats its argument, or raise Limits.MaxOutputTokens", sp)
	return true
}
