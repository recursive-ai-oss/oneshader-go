package preprocess

import (
	"strings"

	"recursiveai.org/go/oneshader/syntax"
)

// ToText renders tokens as source text: one output line per source line (a macro expansion stays on the
// line of its use), tokens separated by a space where the source had one or where writing them next to
// each other would make them lex differently. The text preprocesses to the same tokens.
func ToText(tokens []syntax.Token) string {
	var b strings.Builder
	var prev *syntax.Token
	for i := range tokens {
		t := &tokens[i]
		if t.Kind == syntax.EndOfFile {
			break
		}
		if prev != nil {
			if prev.Span.File != t.Span.File || prev.Span.Line != t.Span.Line {
				b.WriteByte('\n')
			} else if t.Flags&syntax.LeadingSpace != 0 || fuses(prev, t) {
				b.WriteByte(' ')
			}
		}
		b.WriteString(t.Text)
		prev = t
	}
	if prev != nil {
		b.WriteByte('\n')
	}
	return b.String()
}

// fuses reports whether the spellings of a and b written together would lex as something else.
func fuses(a, b *syntax.Token) bool {
	lx := syntax.NewLexer("<text>", []byte(a.Text+b.Text), nil)
	x := lx.Next()
	y := lx.Next()
	return x.Text != a.Text || y.Text != b.Text || y.Kind == syntax.EndOfFile && b.Text != ""
}
