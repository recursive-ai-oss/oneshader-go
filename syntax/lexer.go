package syntax

import (
	"unicode"
	"unicode/utf8"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/internal/core"
)

// Lexer splits HLSL source into tokens. It never fails: bytes it cannot place become Unknown tokens, and
// malformed literals and comments become tokens of their own kind plus a diagnostic. Comments are dropped
// and a backslash before a line break joins the lines, also inside a token.
//
// Positions count UTF-16 code units of the original text, so a character outside the basic plane takes
// two columns, and a line break is "\n", "\r\n" or a lone "\r".
type Lexer struct {
	file string
	src  []byte
	text string // the source as one string; token spellings are slices of it
	bag  *diag.Bag

	pos  int // byte index
	line int
	col  int
	off  int // UTF-16 offset

	atLineStart bool
	sawSpace    bool
	joined      bool // a continuation was skipped inside the token being scanned
	quiet       bool // suppress diagnostics (skipped conditional groups)

	// header-name state: the previous two tokens were '#' at a line start and "include".
	prevHash    bool
	prevInclude bool

	// unterminatedComment holds the start of a comment that ran to the end of the input; the next token
	// returned is its UnterminatedComment token.
	unterminatedComment *diag.Span
}

// NewLexer returns a lexer over src. file names the file in positions; bag receives diagnostics and may
// be nil. The lexer keeps src; the caller must not change it while lexing.
func NewLexer(file string, src []byte, bag *diag.Bag) *Lexer {
	l := &Lexer{file: file, src: src, text: string(src), bag: bag, line: 1, col: 1, atLineStart: true}
	if len(src) >= 3 && src[0] == 0xEF && src[1] == 0xBB && src[2] == 0xBF {
		l.pos = 3
	}
	return l
}

// Lex returns every token of src including the final EndOfFile token.
func Lex(file string, src []byte, bag *diag.Bag) []Token {
	l := NewLexer(file, src, bag)
	toks := make([]Token, 0, len(src)/4+1)
	for {
		t := l.Next()
		if len(toks) == cap(toks) {
			// A token takes at least one byte, so len(src)+1 can never be outgrown. Growing straight to
			// it, rather than by repeated doubling, keeps a flood of one-byte tokens from leaving a
			// heap of discarded copies.
			grown := make([]Token, len(toks), len(src)+2)
			copy(grown, toks)
			toks = grown
		}
		toks = append(toks, t)
		if t.Kind == EndOfFile {
			return toks
		}
	}
}

func (l *Lexer) report(sev diag.Severity, code diag.Code, msg string, sp diag.Span) {
	if l.bag != nil && !l.quiet {
		l.bag.Add(diag.Diagnostic{Severity: sev, Code: code, Message: msg, Span: sp})
	}
}

// contLen returns the length of a line continuation (backslash and line break) at i, or 0.
func contLen(src []byte, i int) int {
	if i >= len(src) || src[i] != '\\' || i+1 >= len(src) {
		return 0
	}
	switch src[i+1] {
	case '\n':
		return 2
	case '\r':
		if i+2 < len(src) && src[i+2] == '\n' {
			return 3
		}
		return 2
	}
	return 0
}

// newline advances over a line break (or continuation) of n bytes.
func (l *Lexer) newline(n int) {
	l.pos += n
	l.off += n
	l.line++
	l.col = 1
}

// cur returns the next byte after skipping continuations, or 0 at the end of the input (check
// l.pos < len(l.src) to tell the end from a NUL byte).
func (l *Lexer) cur() byte {
	for l.pos < len(l.src) {
		c := l.src[l.pos]
		if c != '\\' {
			return c
		}
		n := contLen(l.src, l.pos)
		if n == 0 {
			return c
		}
		l.newline(n)
		l.joined = true
	}
	return 0
}

func (l *Lexer) eof() bool { return l.pos >= len(l.src) }

// adv1 advances over one ASCII byte that is not a line break.
func (l *Lexer) adv1() {
	l.pos++
	l.col++
	l.off++
}

// advRune advances over one character (any byte value) that is not a line break.
func (l *Lexer) advRune() {
	c := l.src[l.pos]
	if c < utf8.RuneSelf {
		l.adv1()
		return
	}
	r, n := utf8.DecodeRune(l.src[l.pos:])
	w := 1
	if r >= 0x10000 && n == 4 {
		w = 2
	}
	l.pos += n
	l.col += w
	l.off += w
}

// advLineBreak advances over "\n", "\r\n" or "\r" at the current byte.
func (l *Lexer) advLineBreak() {
	if l.src[l.pos] == '\r' && l.pos+1 < len(l.src) && l.src[l.pos+1] == '\n' {
		l.newline(2)
		return
	}
	l.newline(1)
}

func isIdentStart(c byte) bool {
	return c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z'
}

func isDigit(c byte) bool { return c >= '0' && c <= '9' }

func isIdentByte(c byte) bool { return isIdentStart(c) || isDigit(c) }

func isHex(c byte) bool {
	return isDigit(c) || c >= 'a' && c <= 'f' || c >= 'A' && c <= 'F'
}

// skipSpace skips whitespace and comments. When stopAtNewline is set it leaves the line break
// unconsumed and returns true when it stopped at one.
func (l *Lexer) skipSpace(stopAtNewline bool) (atNewline bool) {
	for {
		c := l.cur()
		if l.eof() {
			return false
		}
		switch c {
		case ' ', '\t', '\f', '\v':
			l.adv1()
			l.sawSpace = true
		case '\n', '\r':
			if stopAtNewline {
				return true
			}
			l.advLineBreak()
			l.atLineStart = true
			l.sawSpace = true
		case '/':
			n := l.peekRaw(1)
			if n == '/' {
				l.skipLineComment()
				l.sawSpace = true
			} else if n == '*' {
				start := l.span()
				if !l.skipBlockComment() {
					// Unterminated: the rest of the file is the comment. The caller sees the end of input.
					l.report(diag.Error, diag.CodeUnterminatedComment,
						"this comment is never closed; add */ where it should end", start)
					l.unterminatedComment = &start
					return false
				}
				l.sawSpace = true
			} else {
				return false
			}
		default:
			return false
		}
	}
}

func (l *Lexer) peekRaw(n int) byte {
	if l.pos+n < len(l.src) {
		return l.src[l.pos+n]
	}
	return 0
}

func (l *Lexer) span() diag.Span {
	return diag.Span{File: l.file, Line: l.line, Column: l.col, Offset: l.off}
}

func (l *Lexer) skipLineComment() {
	for {
		c := l.cur()
		if l.eof() || c == '\n' || c == '\r' {
			return
		}
		l.advRune()
	}
}

// skipBlockComment skips "/*...*/". It returns false when the comment is not closed.
func (l *Lexer) skipBlockComment() bool {
	l.adv1() // '/'
	l.adv1() // '*'
	for {
		c := l.cur()
		if l.eof() {
			return false
		}
		switch {
		case c == '*' && l.peekRaw(1) == '/':
			l.adv1()
			l.adv1()
			return true
		case c == '\n' || c == '\r':
			l.advLineBreak()
			l.atLineStart = true
		default:
			l.advRune()
		}
	}
}

// Next returns the next token; at the end of the input it returns EndOfFile forever.
func (l *Lexer) Next() Token { return l.next(false) }

// NextInLine is like Next but does not cross a line break: at the end of the current line it returns a
// token of kind EndOfLine and leaves the break unconsumed, so a directive can read exactly its own line.
// A block comment that spans lines still counts as whitespace.
func (l *Lexer) NextInLine() Token { return l.next(true) }

// NextInLineQuiet is NextInLine without diagnostics for the token it returns; the preprocessor uses it
// for the name after #define, which it reports on its own terms.
func (l *Lexer) NextInLineQuiet() Token {
	q := l.quiet
	l.quiet = true
	t := l.next(true)
	l.quiet = q
	return t
}

// SkipLine discards the rest of the current line, including its line break.
func (l *Lexer) SkipLine() {
	quiet := l.quiet
	l.quiet = true
	for {
		c := l.cur()
		if l.eof() {
			break
		}
		if c == '\n' || c == '\r' {
			l.advLineBreak()
			l.atLineStart = true
			l.sawSpace = true
			break
		}
		if c == '/' && l.peekRaw(1) == '*' {
			l.skipBlockComment()
			continue
		}
		if c == '/' && l.peekRaw(1) == '/' {
			l.skipLineComment()
			continue
		}
		l.advRune()
	}
	l.quiet = quiet
}

// SkipToDirective is used inside a skipped conditional group: it discards whole lines until one begins
// with '#' and returns that '#' token (flagged AtLineStart), or the EndOfFile token. Nothing it skips is
// lexed, so text such as an apostrophe in prose raises no diagnostic.
func (l *Lexer) SkipToDirective() Token {
	for {
		quiet := l.quiet
		l.quiet = true
		l.skipSpace(false)
		l.quiet = quiet
		l.unterminatedComment = nil
		if l.eof() {
			return l.next(false)
		}
		if l.cur() == '#' {
			return l.next(false)
		}
		l.SkipLine()
	}
}

func (l *Lexer) mk(kind Kind, start diag.Span, startPos int, flags Flags) Token {
	t := Token{Kind: kind, Flags: flags, Span: start}
	t.Span.Length = l.off - start.Offset
	if l.joined {
		t.Text = stripContinuations(l.src[startPos:l.pos])
	} else {
		t.Text = l.text[startPos:l.pos]
	}
	return t
}

func stripContinuations(b []byte) string {
	out := make([]byte, 0, len(b))
	for i := 0; i < len(b); {
		if n := contLen(b, i); n > 0 {
			i += n
			continue
		}
		out = append(out, b[i])
		i++
	}
	return string(out)
}

func (l *Lexer) next(inLine bool) Token {
	l.joined = false
	if l.skipSpace(inLine) {
		return Token{Kind: EndOfLine, Span: l.span()}
	}
	if l.unterminatedComment != nil {
		sp := *l.unterminatedComment
		l.unterminatedComment = nil
		return Token{Kind: UnterminatedComment, Span: sp}
	}
	var flags Flags
	if l.sawSpace {
		flags |= LeadingSpace
	}
	if l.atLineStart {
		flags |= AtLineStart
	}
	l.sawSpace = false
	l.atLineStart = false
	l.joined = false
	start := l.span()
	if l.eof() {
		return Token{Kind: EndOfFile, Flags: flags, Span: start}
	}
	c := l.cur()
	if l.eof() { // the rest was continuations
		return Token{Kind: EndOfFile, Flags: flags, Span: start}
	}
	// Continuations may have moved the cursor past the recorded start; re-read it.
	start = l.span()
	startPos := l.pos
	l.joined = false
	var kind Kind
	switch {
	case isIdentStart(c):
		l.scanIdent()
		kind = Identifier
	case isDigit(c) || c == '.' && isDigit(l.peekRaw(1)):
		kind = l.scanNumber(start)
	case c == '"':
		kind = l.scanQuoted('"', UnterminatedString, StringLiteral, diag.CodeUnterminatedString,
			"this string is not closed on its line; add the closing quote", start)
	case c == '\'':
		kind = l.scanQuoted('\'', UnterminatedChar, CharLiteral, diag.CodeUnterminatedChar,
			"this character literal is not closed on its line; add the closing quote", start)
		if kind == CharLiteral && l.pos == startPos+2 {
			l.report(diag.Error, diag.CodeEmptyChar, "this character literal has no character; put one between the quotes", start)
		}
	case c == '<' && l.prevInclude:
		if l.scanHeader() {
			kind = HeaderName
		} else {
			kind = l.scanPunct(c)
		}
	case c >= utf8.RuneSelf:
		r, _ := utf8.DecodeRune(l.src[l.pos:])
		if unicode.IsLetter(r) {
			l.scanIdent()
			kind = Identifier
		} else {
			l.advRune()
			kind = Unknown
		}
	default:
		kind = l.scanPunct(c)
	}
	tok := l.mk(kind, start, startPos, flags)
	l.prevInclude = l.prevHash && kind == Identifier && tok.Text == "include"
	l.prevHash = kind == Hash && flags&AtLineStart != 0
	return tok
}

func (l *Lexer) scanIdent() {
	for {
		c := l.cur()
		if l.eof() {
			return
		}
		if isIdentByte(c) {
			l.adv1()
			continue
		}
		if c >= utf8.RuneSelf {
			r, _ := utf8.DecodeRune(l.src[l.pos:])
			if unicode.IsLetter(r) || unicode.IsDigit(r) || unicode.IsMark(r) {
				l.advRune()
				continue
			}
		}
		return
	}
}

// scanQuoted scans a string or character literal whose opening quote is current.
func (l *Lexer) scanQuoted(q byte, bad, good Kind, code diag.Code, msg string, start diag.Span) Kind {
	l.adv1()
	for {
		c := l.cur()
		if l.eof() || c == '\n' || c == '\r' {
			l.report(diag.Error, code, msg, start)
			return bad
		}
		switch c {
		case q:
			l.adv1()
			return good
		case '\\':
			l.adv1()
			c2 := l.cur()
			if l.eof() || c2 == '\n' || c2 == '\r' {
				continue
			}
			l.advRune()
		default:
			l.advRune()
		}
	}
}

// scanHeader scans "<name>" after #include. It reports false and leaves the cursor in place when the
// line has no closing '>'.
func (l *Lexer) scanHeader() bool {
	savePos, saveLine, saveCol, saveOff := l.pos, l.line, l.col, l.off
	l.adv1()
	for {
		c := l.cur()
		if l.eof() || c == '\n' || c == '\r' {
			l.pos, l.line, l.col, l.off = savePos, saveLine, saveCol, saveOff
			return false
		}
		l.advRune()
		if c == '>' {
			return true
		}
	}
}

// scanNumber scans a run of characters that can make up a number and classifies it. A run that is not a
// valid literal is an InvalidNumber with a diagnostic.
func (l *Lexer) scanNumber(start diag.Span) Kind {
	begin := l.pos
	hex := false
	if l.src[l.pos] == '0' {
		if n := l.peekRaw(1); n == 'x' || n == 'X' {
			hex = true
		}
	}
	seenDot, seenExp := false, false
	for {
		c := l.cur()
		if l.eof() {
			break
		}
		if isIdentByte(c) {
			l.adv1()
			if !hex && (c == 'e' || c == 'E') {
				seenExp = true
				if n := l.cur(); n == '+' || n == '-' {
					l.adv1()
				}
			}
			continue
		}
		if c == '.' {
			if !hex && !seenDot && !seenExp {
				seenDot = true
				l.adv1()
				continue
			}
			if isDigit(l.peekRaw(1)) {
				l.adv1()
				seenDot = true
				continue
			}
		}
		break
	}
	text := l.src[begin:l.pos]
	if l.joined {
		text = []byte(stripContinuations(text))
	}
	kind, ok := classifyNumber(text)
	if !ok {
		l.report(diag.Error, diag.CodeBadNumber,
			"'"+string(text)+"' is not a valid number; check the digits and the suffix (u, l, ul, ll, ull for integers; f, h, l for floats)", start)
		return InvalidNumber
	}
	return kind
}

// classifyNumber decides whether t is a well-formed integer or floating-point literal.
func classifyNumber(t []byte) (Kind, bool) {
	i := 0
	if len(t) >= 2 && t[0] == '0' && (t[1] == 'x' || t[1] == 'X') {
		i = 2
		d := 0
		for i < len(t) && isHex(t[i]) {
			i++
			d++
		}
		return IntLiteral, d > 0 && validIntSuffix(t[i:])
	}
	digits := 0
	for i < len(t) && isDigit(t[i]) {
		i++
		digits++
	}
	isFloat := false
	if i < len(t) && t[i] == '.' {
		isFloat = true
		i++
		for i < len(t) && isDigit(t[i]) {
			i++
			digits++
		}
	}
	if digits == 0 {
		return InvalidNumber, false
	}
	if i < len(t) && (t[i] == 'e' || t[i] == 'E') {
		isFloat = true
		i++
		if i < len(t) && (t[i] == '+' || t[i] == '-') {
			i++
		}
		e := 0
		for i < len(t) && isDigit(t[i]) {
			i++
			e++
		}
		if e == 0 {
			return InvalidNumber, false
		}
	}
	suf := t[i:]
	if len(suf) == 0 {
		if isFloat {
			return FloatLiteral, true
		}
		return IntLiteral, true
	}
	if len(suf) == 1 {
		switch suf[0] {
		case 'f', 'F', 'h', 'H':
			return FloatLiteral, true
		case 'l', 'L':
			if isFloat {
				return FloatLiteral, true
			}
		}
	}
	if !isFloat && validIntSuffix(suf) {
		return IntLiteral, true
	}
	return InvalidNumber, false
}

func validIntSuffix(s []byte) bool {
	lower := func(c byte) byte { return c | 0x20 }
	switch len(s) {
	case 0:
		return true
	case 1:
		c := lower(s[0])
		return c == 'u' || c == 'l'
	case 2:
		a, b := lower(s[0]), lower(s[1])
		return a == 'u' && b == 'l' || a == 'l' && b == 'u' || a == 'l' && b == 'l'
	case 3:
		a, b, c := lower(s[0]), lower(s[1]), lower(s[2])
		return a == 'u' && b == 'l' && c == 'l' || a == 'l' && b == 'l' && c == 'u'
	}
	return false
}

// scanPunct scans a punctuator by maximal munch; a byte that starts none is an Unknown token.
func (l *Lexer) scanPunct(c byte) Kind {
	n1, n2 := l.lookahead()
	take := func(k int, kind Kind) Kind {
		for i := 0; i < k; i++ {
			l.cur()
			l.adv1()
		}
		return kind
	}
	switch c {
	case '{':
		return take(1, LBrace)
	case '}':
		return take(1, RBrace)
	case '(':
		return take(1, LParen)
	case ')':
		return take(1, RParen)
	case '[':
		return take(1, LBracket)
	case ']':
		return take(1, RBracket)
	case ';':
		return take(1, Semicolon)
	case ',':
		return take(1, Comma)
	case '?':
		return take(1, Question)
	case '~':
		return take(1, Tilde)
	case '.':
		if n1 == '.' && n2 == '.' {
			return take(3, Ellipsis)
		}
		return take(1, Dot)
	case ':':
		if n1 == ':' {
			return take(2, ColonColon)
		}
		return take(1, Colon)
	case '+':
		switch n1 {
		case '+':
			return take(2, PlusPlus)
		case '=':
			return take(2, PlusEqual)
		}
		return take(1, Plus)
	case '-':
		switch n1 {
		case '-':
			return take(2, MinusMinus)
		case '=':
			return take(2, MinusEqual)
		}
		return take(1, Minus)
	case '*':
		if n1 == '=' {
			return take(2, StarEqual)
		}
		return take(1, Star)
	case '/':
		if n1 == '=' {
			return take(2, SlashEqual)
		}
		return take(1, Slash)
	case '%':
		if n1 == '=' {
			return take(2, PercentEqual)
		}
		return take(1, Percent)
	case '&':
		switch n1 {
		case '&':
			return take(2, AmpAmp)
		case '=':
			return take(2, AmpEqual)
		}
		return take(1, Amp)
	case '|':
		switch n1 {
		case '|':
			return take(2, PipePipe)
		case '=':
			return take(2, PipeEqual)
		}
		return take(1, Pipe)
	case '^':
		if n1 == '=' {
			return take(2, CaretEqual)
		}
		return take(1, Caret)
	case '!':
		if n1 == '=' {
			return take(2, BangEqual)
		}
		return take(1, Bang)
	case '=':
		if n1 == '=' {
			return take(2, EqualEqual)
		}
		return take(1, Equal)
	case '<':
		if n1 == '<' {
			if n2 == '=' {
				return take(3, LessLessEqual)
			}
			return take(2, LessLess)
		}
		if n1 == '=' {
			return take(2, LessEqual)
		}
		return take(1, Less)
	case '>':
		if n1 == '>' {
			if n2 == '=' {
				return take(3, GreaterGreaterEqual)
			}
			return take(2, GreaterGreater)
		}
		if n1 == '=' {
			return take(2, GreaterEqual)
		}
		return take(1, Greater)
	case '#':
		if n1 == '#' {
			return take(2, HashHash)
		}
		return take(1, Hash)
	}
	l.advRune()
	return Unknown
}

// lookahead returns the next two bytes after the current one, looking through line continuations.
func (l *Lexer) lookahead() (b1, b2 byte) {
	i := l.pos + 1
	get := func() byte {
		for i < len(l.src) {
			if n := contLen(l.src, i); n > 0 {
				i += n
				continue
			}
			c := l.src[i]
			i++
			return c
		}
		return 0
	}
	b1 = get()
	b2 = get()
	return
}

// LineColumn converts a UTF-16 offset into src to a 1-based line and column, with the line breaks and
// column units the lexer uses. Offsets past the end clamp to the end.
func LineColumn(src []byte, offset int) (line, column int) { return core.LineColumn(src, offset) }
