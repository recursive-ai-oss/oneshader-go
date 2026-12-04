// Package preprocess is the HLSL preprocessor: it lexes a file, runs the directives (#include, #define,
// #if and the rest) and expands macros, producing the token list the parser reads.
//
// Text in a skipped conditional group is never lexed. Tokens that come from a macro expansion carry the
// position of the macro use, so a diagnostic points at what the author wrote. Source is untrusted:
// include depth, include count, expansion work, output size and macro nesting are bounded by Limits.
package preprocess

import (
	"context"
	"errors"
	"io/fs"
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/internal/core"
	"recursiveai.org/go/oneshader/syntax"
)

// Limits bounds what untrusted source can make the preprocessor do. A zero field means its default, and
// limits cannot be switched off. A negative field also means the default, except MaxIncludeCount and
// MaxIncludeDepth where a negative value allows no include.
type Limits struct {
	// MaxIncludeDepth is the deepest chain of nested #include directives (default 64). The main file is
	// depth 0; an include that would make the chain longer is OSH0122.
	MaxIncludeDepth int
	// MaxIncludeCount is the most files one run may open through #include, counting repeats (default
	// 4096). Exceeding it is OSH0128.
	MaxIncludeCount int
	// MaxExpansionSteps bounds the tokens the macro expander handles in one run (default 5,000,000).
	// Exceeding it is OSH0128.
	MaxExpansionSteps int
	// MaxOutputTokens bounds the tokens the run returns (default 2,000,000). Exceeding it is OSH0128.
	MaxOutputTokens int
	// MaxMacroNesting bounds how deeply macro expansions nest (default 128). Exceeding it is OSH0127.
	MaxMacroNesting int
	// MaxErrors is the error cap of the Bag the run creates when none is passed (default 100).
	MaxErrors int
}

// withDefaults returns l with every unset field replaced by its default; in the result the include limits
// are never negative (0 then means no includes).
func (l Limits) withDefaults() Limits {
	def := func(v *int, d int) {
		if *v <= 0 {
			*v = d
		}
	}
	switch {
	case l.MaxIncludeCount == 0:
		l.MaxIncludeCount = core.DefaultMaxIncludeCount
	case l.MaxIncludeCount < 0:
		l.MaxIncludeCount = 0
	}
	switch {
	case l.MaxIncludeDepth == 0:
		l.MaxIncludeDepth = core.DefaultMaxIncludeDepth
	case l.MaxIncludeDepth < 0:
		l.MaxIncludeDepth = 0
	}
	def(&l.MaxExpansionSteps, core.DefaultMaxExpansionSteps)
	def(&l.MaxOutputTokens, core.DefaultMaxOutputTokens)
	def(&l.MaxMacroNesting, core.DefaultMaxMacroNesting)
	def(&l.MaxErrors, core.DefaultMaxErrors)
	return l
}

// NoSPIRV is the SPIRVMinor value of a compile that does not target SPIR-V.
const NoSPIRV = -1

// Define is a macro defined before the first line of the source, as a -D option does.
type Define struct {
	// Name is the macro name; "F(x)" defines a function-like macro.
	Name string
	// Value is the replacement text. With HasValue false the macro is defined as 1.
	Value string
	// HasValue reports whether the macro was given a value; a macro defined without one is 1.
	HasValue bool
}

// Options configure one preprocessor run. The zero value is valid: HLSL 2021, no target, no defines, no
// includes, default limits.
type Options struct {
	// Defines are applied in order after the predefined macros, so a define may replace one.
	Defines []Define
	// HLSLVersion is the value of __HLSL_VERSION (default 2021).
	HLSLVersion int
	// TargetProfile, such as "cs_6_6", defines __SHADER_TARGET_STAGE, __SHADER_TARGET_MAJOR and
	// __SHADER_TARGET_MINOR. A profile that does not parse defines none of them.
	TargetProfile string
	// SPIRVMinor is the minor version of the SPIR-V 1.x module the compile targets, the value of
	// __SPIRV_MINOR_VERSION__; it also defines __spirv__ and __SPIRV_MAJOR_VERSION__ (1). The zero value is
	// SPIR-V 1.0, a SPIR-V compile like any other; NoSPIRV (any negative value) defines none of the three.
	SPIRVMinor int
	// Bag, when set, receives the diagnostics so that several phases can share one error cap; Result.Diagnostics
	// is then empty.
	Bag *diag.Bag
	// Context ends the run early when it is done (Result.Stopped is then true). Nil never stops. Ignored
	// when Bag is set: the bag's own Context applies.
	Context context.Context
	// Resolver finds #include files. With nil every #include is reported as not found.
	Resolver IncludeResolver
	// Limits bounds the run; zero fields take their defaults.
	Limits Limits
}

// Result is what the preprocessor produced.
type Result struct {
	// Tokens is the output, ending with an EndOfFile token. It holds Pragma tokens for #pragma lines other
	// than "once"; comments and directives are gone; unterminated-comment tokens are dropped.
	Tokens []syntax.Token
	// Files lists every file read: the main file first, then includes in the order first opened.
	Files []string
	// Sources holds the bytes of every file in Files, by name; it shares the caller's and the resolver's
	// slices rather than copying them.
	Sources map[string][]byte
	// Diagnostics lists what the run reported, in order. It is empty when Options.Bag is set: the
	// diagnostics are then in that bag.
	Diagnostics []diag.Diagnostic
	// Stopped is true when a limit or the Options.Context ended the run early; Tokens then holds what was
	// produced so far.
	Stopped bool
}

type macro struct {
	name     string
	fn       bool
	params   []string
	variadic bool
	body     []bodyTok
	builtin  int // 0 none, 1 __LINE__, 2 __FILE__
}

type bodyTok struct {
	tok       syntax.Token
	param     int  // index into params for a parameter use, else -1
	stringify bool // "#param"
	paste     bool // the "##" operator
}

type cond struct {
	span       diag.Span
	active     bool // this group's text is live (and so is every enclosing group)
	parentLive bool
	taken      bool
	seenElse   bool
}

type fileCtx struct {
	path      string
	lex       *syntax.Lexer
	conds     []cond
	lineDelta int
	fileName  string // presumed name after #line
	depth     int
}

type pre struct {
	opts    Options
	lim     Limits
	bag     *diag.Bag
	macros  map[string]*macro
	files   []*fileCtx
	seen    map[string]bool
	onceSet map[string]bool
	order   []string
	sources map[string][]byte
	steps   int
	out     []syntax.Token
	opened  int
	stopped bool
}

// Preprocess runs the preprocessor over src, which is the file named file. opts may be nil. It does not
// fail: errors are diagnostics in Result.Diagnostics (or in Options.Bag) and the output holds everything
// that could be read.
func Preprocess(file string, src []byte, opts *Options) *Result {
	var o Options
	if opts != nil {
		o = *opts
	}
	bag := o.Bag
	own := bag == nil
	if own {
		bag = diag.NewBag(o.Limits.MaxErrors)
		bag.Context = o.Context
	}
	pp := &pre{opts: o, lim: o.Limits.withDefaults(), bag: bag, macros: map[string]*macro{},
		seen: map[string]bool{file: true}, onceSet: map[string]bool{}, order: []string{file},
		sources: map[string][]byte{file: src}}
	pp.predefine()
	pp.files = []*fileCtx{{path: file, lex: syntax.NewLexer(file, src, bag), fileName: file}}
	pp.run()
	r := &Result{Tokens: pp.out, Files: pp.order, Sources: pp.sources, Stopped: pp.stopped || bag.Stopped()}
	if own {
		r.Diagnostics = bag.Items
	}
	return r
}

func (pp *pre) report(sev diag.Severity, code diag.Code, msg string, sp diag.Span) {
	pp.bag.Add(diag.Diagnostic{Severity: sev, Code: code, Message: msg, Span: sp})
}

func (pp *pre) stop(code diag.Code, msg string, sp diag.Span) {
	if !pp.stopped {
		pp.stopped = true
		pp.report(diag.Error, code, msg, sp)
	}
}

func (pp *pre) cur() *fileCtx { return pp.files[len(pp.files)-1] }

func (f *fileCtx) skipping() bool {
	return len(f.conds) > 0 && !f.conds[len(f.conds)-1].active
}

// predefine installs the predefined macros and the host defines.
func (pp *pre) predefine() {
	pp.macros["__LINE__"] = &macro{name: "__LINE__", builtin: 1}
	pp.macros["__FILE__"] = &macro{name: "__FILE__", builtin: 2}
	v := pp.opts.HLSLVersion
	if v == 0 {
		v = 2021
	}
	pp.defineText("__HLSL_VERSION", strconv.Itoa(v))
	if stage, major, minor, ok := parseProfile(pp.opts.TargetProfile); ok {
		pp.defineText("__SHADER_TARGET_STAGE", strconv.Itoa(stage))
		pp.defineText("__SHADER_TARGET_MAJOR", strconv.Itoa(major))
		pp.defineText("__SHADER_TARGET_MINOR", strconv.Itoa(minor))
	}
	if pp.opts.SPIRVMinor >= 0 {
		pp.defineText("__spirv__", "1")
		pp.defineText("__SPIRV_MAJOR_VERSION__", "1")
		pp.defineText("__SPIRV_MINOR_VERSION__", strconv.Itoa(pp.opts.SPIRVMinor))
	}
	for _, d := range pp.opts.Defines {
		val := d.Value
		if !d.HasValue {
			val = "1"
		}
		pp.defineText(d.Name, val)
	}
}

// parseProfile splits a profile such as "cs_6_6" into the DXIL program type and the shader model.
func parseProfile(p string) (stage, major, minor int, ok bool) {
	parts := strings.Split(p, "_")
	if len(parts) != 3 {
		return
	}
	switch parts[0] {
	case "ps":
		stage = 0
	case "vs":
		stage = 1
	case "gs":
		stage = 2
	case "hs":
		stage = 3
	case "ds":
		stage = 4
	case "cs":
		stage = 5
	default:
		return
	}
	var err1, err2 error
	major, err1 = strconv.Atoi(parts[1])
	minor, err2 = strconv.Atoi(parts[2])
	ok = err1 == nil && err2 == nil && major >= 0 && minor >= 0
	return
}

// defineText defines a macro from "name" and "replacement" text, as a command-line -D would.
func (pp *pre) defineText(name, value string) {
	src := []byte(name + " " + value)
	lx := syntax.NewLexer("<define>", src, nil)
	var toks []syntax.Token
	for {
		t := lx.NextInLine()
		if t.Kind == syntax.EndOfFile || t.Kind == syntax.EndOfLine {
			break
		}
		toks = append(toks, t)
	}
	pp.defineTokens(toks, diag.Span{})
}

// run is the main loop: read expanded tokens until the main file ends.
func (pp *pre) run() {
	r := &reader{pp: pp, main: true}
	for n := 0; ; n++ {
		t := r.next()
		if pp.stopped {
			break
		}
		if n&1023 == 1023 && pp.bag.Stopped() {
			break
		}
		if t.Kind == syntax.EndOfFile {
			pp.out = append(pp.out, t)
			return
		}
		if len(pp.out) >= pp.lim.MaxOutputTokens {
			pp.stop(diag.CodePreprocessorLimit, "the output has more than "+strconv.Itoa(pp.lim.MaxOutputTokens)+
				" tokens; raise Limits.MaxOutputTokens or shrink the macro expansions", t.Span)
			break
		}
		pp.out = append(pp.out, t)
	}
	eof := syntax.Token{Kind: syntax.EndOfFile}
	if n := len(pp.out); n > 0 {
		eof.Span = pp.out[n-1].Span
	}
	pp.out = append(pp.out, eof)
}

// rawNext returns the next token of the current file, running directives and skipping dead groups. At
// the end of every file it returns EndOfFile.
func (pp *pre) rawNext() syntax.Token {
	for {
		if pp.stopped {
			return syntax.Token{Kind: syntax.EndOfFile}
		}
		f := pp.cur()
		var t syntax.Token
		if f.skipping() {
			t = f.lex.SkipToDirective()
		} else {
			t = f.lex.Next()
		}
		switch t.Kind {
		case syntax.EndOfFile:
			pp.endFile(f, t)
			if len(pp.files) == 0 {
				pp.files = append(pp.files, f) // keep a context so later calls keep returning EOF
				return t
			}
			continue
		case syntax.Hash:
			if t.Flags&syntax.AtLineStart != 0 {
				if tok, ok := pp.directive(f, t); ok {
					return tok
				}
				continue
			}
		case syntax.UnterminatedComment:
			continue
		}
		return t
	}
}

// endFile closes the current file: unterminated conditionals are errors, and an included file is popped.
func (pp *pre) endFile(f *fileCtx, eof syntax.Token) {
	for _, c := range f.conds {
		pp.report(diag.Error, diag.CodeUnterminatedConditional,
			"this #if is never closed; add #endif before the end of the file", c.span)
	}
	f.conds = nil
	if len(pp.files) > 1 {
		pp.files = pp.files[:len(pp.files)-1]
	} else {
		pp.files = pp.files[:0]
	}
}

// readLine returns the remaining tokens of the directive line.
func readLine(f *fileCtx) []syntax.Token {
	var toks []syntax.Token
	for {
		t := f.lex.NextInLine()
		if t.Kind == syntax.EndOfLine || t.Kind == syntax.EndOfFile {
			return toks
		}
		if t.Kind == syntax.UnterminatedComment {
			continue
		}
		toks = append(toks, t)
	}
}

func joinTokens(toks []syntax.Token) string {
	var b strings.Builder
	for i, t := range toks {
		if i > 0 && t.Flags&syntax.LeadingSpace != 0 {
			b.WriteByte(' ')
		}
		b.WriteString(t.Text)
	}
	return b.String()
}

// directive runs the directive that begins at hash. It returns a token to emit for #pragma.
func (pp *pre) directive(f *fileCtx, hash syntax.Token) (syntax.Token, bool) {
	nameTok := f.lex.NextInLine()
	if nameTok.Kind == syntax.EndOfLine || nameTok.Kind == syntax.EndOfFile {
		return syntax.Token{}, false // a lone '#'
	}
	name := ""
	if nameTok.Kind == syntax.Identifier {
		name = nameTok.Text
	}
	if f.skipping() {
		switch name {
		case "if", "ifdef", "ifndef":
			readLine(f)
			f.conds = append(f.conds, cond{span: hash.Span, active: false, taken: true})
		case "elif":
			pp.doElif(f, hash, readLine(f))
		case "else":
			pp.doElse(f, hash, readLine(f))
		case "endif":
			pp.doEndif(f, hash, readLine(f))
		default:
			f.lex.SkipLine()
		}
		return syntax.Token{}, false
	}
	switch name {
	case "define":
		var toks []syntax.Token
		if first := f.lex.NextInLineQuiet(); first.Kind != syntax.EndOfLine && first.Kind != syntax.EndOfFile {
			toks = append([]syntax.Token{first}, readLine(f)...)
		}
		pp.defineTokens(toks, hash.Span)
	case "undef":
		toks := readLine(f)
		if len(toks) == 0 || toks[0].Kind != syntax.Identifier {
			pp.report(diag.Error, diag.CodeBadMacroName, "#undef needs a macro name", hash.Span)
		} else {
			delete(pp.macros, toks[0].Text)
		}
	case "include":
		pp.doInclude(f, hash, readLine(f))
	case "if":
		toks := readLine(f)
		v := pp.evalCondition(f, hash, toks)
		f.conds = append(f.conds, cond{span: hash.Span, active: v, parentLive: true, taken: v})
	case "ifdef", "ifndef":
		toks := readLine(f)
		if len(toks) == 0 || toks[0].Kind != syntax.Identifier {
			pp.report(diag.Error, diag.CodeBadMacroName, "#"+name+" needs a macro name", hash.Span)
			f.conds = append(f.conds, cond{span: hash.Span, parentLive: true, taken: false})
			break
		}
		_, def := pp.macros[toks[0].Text]
		if name == "ifndef" {
			def = !def
		}
		f.conds = append(f.conds, cond{span: hash.Span, active: def, parentLive: true, taken: def})
	case "elif":
		pp.doElif(f, hash, readLine(f))
	case "else":
		pp.doElse(f, hash, readLine(f))
	case "endif":
		pp.doEndif(f, hash, readLine(f))
	case "line":
		pp.doLine(f, hash, readLine(f))
	case "error", "warning":
		toks := readLine(f)
		msg := "#" + name
		if len(toks) > 0 {
			msg += ": " + joinTokens(toks)
		}
		if name == "error" {
			pp.report(diag.Error, diag.CodeErrorDirective, msg, hash.Span)
		} else {
			pp.report(diag.Warning, diag.CodeWarningDirective, msg, hash.Span)
		}
	case "pragma":
		toks := readLine(f)
		if len(toks) > 0 && toks[0].Kind == syntax.Identifier && toks[0].Text == "once" {
			pp.onceSet[f.path] = true
			return syntax.Token{}, false
		}
		text := joinTokens(toks)
		return syntax.Token{Kind: syntax.Pragma, Text: text, Span: hash.Span, Flags: hash.Flags}, true
	default:
		f.lex.SkipLine()
		shown := name
		if shown == "" {
			shown = nameTok.Text
		}
		pp.report(diag.Error, diag.CodeUnknownDirective, "unknown directive #"+shown+"; check the spelling", hash.Span)
	}
	return syntax.Token{}, false
}

func (pp *pre) doElif(f *fileCtx, hash syntax.Token, toks []syntax.Token) {
	if len(f.conds) == 0 {
		pp.report(diag.Error, diag.CodeStrayDirective, "#elif without a matching #if; remove it or add the #if", hash.Span)
		return
	}
	c := &f.conds[len(f.conds)-1]
	if c.seenElse {
		pp.report(diag.Error, diag.CodeElseAfterElse, "#elif after #else; put #elif before the #else", hash.Span)
		c.active = false
		return
	}
	if !c.parentLive || c.taken {
		c.active = false
		return
	}
	v := pp.evalCondition(f, hash, toks)
	c.active = v
	c.taken = v
}

func (pp *pre) doElse(f *fileCtx, hash syntax.Token, extra []syntax.Token) {
	if len(f.conds) == 0 {
		pp.report(diag.Error, diag.CodeStrayDirective, "#else without a matching #if; remove it or add the #if", hash.Span)
		return
	}
	c := &f.conds[len(f.conds)-1]
	if c.seenElse {
		pp.report(diag.Error, diag.CodeElseAfterElse, "a second #else for the same #if; remove one of them", hash.Span)
		c.active = false
		return
	}
	c.seenElse = true
	c.active = c.parentLive && !c.taken
	c.taken = true
	if len(extra) > 0 {
		pp.report(diag.Warning, diag.CodeExtraTokens, "text after #else is ignored; put it in a comment", extra[0].Span)
	}
}

func (pp *pre) doEndif(f *fileCtx, hash syntax.Token, extra []syntax.Token) {
	if len(f.conds) == 0 {
		pp.report(diag.Error, diag.CodeStrayDirective, "#endif without a matching #if; remove it or add the #if", hash.Span)
		return
	}
	f.conds = f.conds[:len(f.conds)-1]
	if len(extra) > 0 {
		pp.report(diag.Warning, diag.CodeExtraTokens, "text after #endif is ignored; put it in a comment", extra[0].Span)
	}
}

func (pp *pre) doLine(f *fileCtx, hash syntax.Token, toks []syntax.Token) {
	toks = pp.expandSlice(toks, 0, nil)
	if len(toks) == 0 || toks[0].Kind != syntax.IntLiteral {
		pp.report(diag.Error, diag.CodeBadLine, "#line needs a line number, as in #line 100 or #line 100 \"file.hlsl\"", hash.Span)
		return
	}
	n, err := strconv.ParseInt(strings.TrimRight(toks[0].Text, "uUlL"), 10, 32)
	if err != nil || n < 0 {
		pp.report(diag.Error, diag.CodeBadLine, "the line number in #line is not a valid number", hash.Span)
		return
	}
	// The directive's own line is hash.Span.Line; the next line gets number n.
	f.lineDelta = int(n) - (hash.Span.Line + 1)
	if len(toks) > 1 {
		if toks[1].Kind != syntax.StringLiteral {
			pp.report(diag.Error, diag.CodeBadLine, "the second operand of #line must be a quoted file name", hash.Span)
			return
		}
		s := toks[1].Text
		f.fileName = strings.NewReplacer(`\\`, `\`, `\"`, `"`).Replace(s[1 : len(s)-1])
	}
}

func (pp *pre) doInclude(f *fileCtx, hash syntax.Token, toks []syntax.Token) {
	var name string
	var angled bool
	switch {
	case len(toks) > 0 && toks[0].Kind == syntax.HeaderName:
		name, angled = toks[0].Text[1:len(toks[0].Text)-1], true
	case len(toks) > 0 && toks[0].Kind == syntax.StringLiteral:
		name = toks[0].Text[1 : len(toks[0].Text)-1]
	default:
		ex := pp.expandSlice(toks, 0, nil)
		switch {
		case len(ex) > 0 && ex[0].Kind == syntax.StringLiteral:
			name = ex[0].Text[1 : len(ex[0].Text)-1]
		case len(ex) > 1 && ex[0].Kind == syntax.Less:
			var b strings.Builder
			closed := false
			for _, t := range ex[1:] {
				if t.Kind == syntax.Greater {
					closed = true
					break
				}
				b.WriteString(t.Text)
			}
			if !closed {
				pp.report(diag.Error, diag.CodeBadInclude, "#include <...> is missing its closing '>'", hash.Span)
				return
			}
			name, angled = b.String(), true
		default:
			pp.report(diag.Error, diag.CodeBadInclude,
				"#include needs a file name in quotes or angle brackets, as in #include \"file.hlsli\"", hash.Span)
			return
		}
	}
	if f.depth+1 > pp.lim.MaxIncludeDepth {
		pp.report(diag.Error, diag.CodeIncludeDepth, "#include nests more than "+strconv.Itoa(pp.lim.MaxIncludeDepth)+
			" files deep; look for an include cycle or raise Limits.MaxIncludeDepth", hash.Span)
		return
	}
	if pp.opened >= pp.lim.MaxIncludeCount {
		pp.stop(diag.CodePreprocessorLimit, "more than "+strconv.Itoa(pp.lim.MaxIncludeCount)+
			" files were included; raise Limits.MaxIncludeCount or reduce the includes", hash.Span)
		return
	}
	if pp.opts.Resolver == nil {
		pp.report(diag.Error, diag.CodeIncludeNotFound, "cannot find include file \""+name+
			"\"; no include directories or resolver were given", hash.Span)
		return
	}
	file, err := pp.opts.Resolver.Resolve(IncludeRequest{Name: name, Angled: angled, From: f.path})
	if err != nil {
		if isNotFound(err) {
			msg := "cannot find include file \"" + name + "\""
			if nf, ok := err.(*NotFoundError); ok && len(nf.Searched) > 0 {
				msg += " (searched: " + strings.Join(nf.Searched, ", ") + ")"
			}
			msg += "; check the spelling or add its folder to the include directories"
			pp.report(diag.Error, diag.CodeIncludeNotFound, msg, hash.Span)
		} else {
			pp.report(diag.Error, diag.CodeFileNotReadable, "cannot read include file \""+name+"\": "+err.Error(), hash.Span)
		}
		return
	}
	if file.Path == "" && file.Data == nil {
		// A resolver that returns nothing and no error has not found the file.
		pp.report(diag.Error, diag.CodeIncludeNotFound, "cannot find include file \""+name+
			"\"; the include resolver returned no file and no error", hash.Span)
		return
	}
	pp.opened++
	if !pp.seen[file.Path] {
		pp.seen[file.Path] = true
		pp.order = append(pp.order, file.Path)
		pp.sources[file.Path] = file.Data
	}
	if pp.onceSet[file.Path] {
		return
	}
	pp.files = append(pp.files, &fileCtx{path: file.Path, lex: syntax.NewLexer(file.Path, file.Data, pp.bag),
		fileName: file.Path, depth: f.depth + 1})
}

func isNotFound(err error) bool { return errors.Is(err, ErrNotFound) || errors.Is(err, fs.ErrNotExist) }
