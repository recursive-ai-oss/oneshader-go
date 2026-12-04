// Package core holds the types shared by the root package and the low-level packages: positions,
// diagnostics, limits and the published diagnostic codes. The root package re-exports them as aliases,
// so there is one type for each name.
package core

import (
	"strconv"
	"strings"
	"unicode/utf8"
)

// Span locates text in a source file. Line and Column are 1-based; Column and Offset count UTF-16 code
// units of the original file (a character outside the basic plane counts two), so a position agrees with
// what editors that speak the language server protocol report. Offset is 0-based. Length is the extent in
// the same units. The zero Span means "no location".
type Span struct {
	File   string
	Line   int
	Column int
	Offset int
	Length int
}

// IsKnown reports whether the span names a place: it has a file and a line.
func (s Span) IsKnown() bool { return s.File != "" && s.Line > 0 }

// LineColumn converts a UTF-16 offset into src to a 1-based line and column. A line ends at "\n", "\r\n"
// or a lone "\r". Offsets past the end clamp to the end. A tab is one column.
func LineColumn(src []byte, offset int) (line, column int) {
	line, column = 1, 1
	pos := 0
	for i := 0; i < len(src) && pos < offset; {
		c := src[i]
		switch {
		case c == '\n':
			line++
			column = 1
			i++
			pos++
		case c == '\r':
			if i+1 < len(src) && src[i+1] == '\n' {
				// The pair is one line break; the offset of the '\n' is the column after the '\r'.
				if pos+1 == offset {
					column++
					return line, column
				}
				i += 2
				pos += 2
			} else {
				i++
				pos++
			}
			line++
			column = 1
		case c < utf8.RuneSelf:
			column++
			i++
			pos++
		default:
			r, n := utf8.DecodeRune(src[i:])
			w := 1
			if r >= 0x10000 && n == 4 {
				w = 2
			}
			i += n
			pos += w
			column += w
		}
	}
	return line, column
}

// Severity is how serious a diagnostic is. The numeric values are part of the published API.
type Severity int

// Severities.
const (
	Info Severity = iota
	Warning
	Error
)

// String returns "info", "warning" or "error".
func (s Severity) String() string {
	switch s {
	case Info:
		return "info"
	case Warning:
		return "warning"
	case Error:
		return "error"
	}
	return "severity(" + strconv.Itoa(int(s)) + ")"
}

// Diagnostic is one message from the compiler: a stable code, a severity, a location and a message that
// says what to do about it.
type Diagnostic struct {
	Severity Severity
	Code     string
	Message  string
	Span     Span
}

// String formats the diagnostic as "file(line,col): severity OSHnnnn: message", the form editors and
// build tools parse. Line breaks in the message become spaces so the text stays on one line. A diagnostic
// without a location prints as "OneShader: severity OSHnnnn: message".
func (d Diagnostic) String() string {
	var b strings.Builder
	if d.Span.IsKnown() {
		b.WriteString(d.Span.File)
		b.WriteByte('(')
		b.WriteString(strconv.Itoa(d.Span.Line))
		b.WriteByte(',')
		b.WriteString(strconv.Itoa(d.Span.Column))
		b.WriteByte(')')
	} else {
		b.WriteString("OneShader")
	}
	b.WriteString(": ")
	b.WriteString(d.Severity.String())
	b.WriteByte(' ')
	b.WriteString(d.Code)
	b.WriteString(": ")
	for i := 0; i < len(d.Message); i++ {
		c := d.Message[i]
		switch c {
		case '\r':
			if i+1 < len(d.Message) && d.Message[i+1] == '\n' {
				i++
			}
			b.WriteByte(' ')
		case '\n':
			b.WriteByte(' ')
		default:
			b.WriteByte(c)
		}
	}
	return b.String()
}

// Bag collects diagnostics up to a cap on errors, so hostile input cannot grow the list without bound.
// An error identical to the diagnostic before it is dropped. After MaxErrors errors (0 means
// DefaultMaxErrors) it records one OSH0004 error and drops everything
// else. The zero Bag is ready to use.
type Bag struct {
	Items     []Diagnostic
	MaxErrors int
	// Stop, when set, is polled by the compiler's long loops; once it returns true the phase in progress
	// ends early and the answer stays true. A nil Stop never stops.
	Stop    func() bool
	errors  int
	full    bool
	stopped bool
}

// NewBag returns a bag that keeps at most maxErrors errors (0 means DefaultMaxErrors).
func NewBag(maxErrors int) *Bag {
	if maxErrors <= 0 {
		maxErrors = DefaultMaxErrors
	}
	return &Bag{MaxErrors: maxErrors}
}

// Add records d unless the bag is full. Warnings and infos are capped too, at four times the error cap.
func (b *Bag) Add(d Diagnostic) {
	if b.full {
		return
	}
	max := b.MaxErrors
	if max <= 0 {
		max = DefaultMaxErrors
	}
	if d.Severity == Error {
		// An error identical to the diagnostic just before it adds nothing; a loop that reports the same
		// problem again and again must not use up the cap.
		if n := len(b.Items); n > 0 && b.Items[n-1] == d {
			return
		}
		if b.errors >= max {
			b.full = true
			b.Items = append(b.Items, Diagnostic{Severity: Error, Code: TooManyErrors,
				Message: "too many errors; fix the first ones and compile again", Span: d.Span})
			return
		}
		b.errors++
	} else if len(b.Items) >= 4*max+b.errors {
		return
	}
	b.Items = append(b.Items, d)
}

// Stopped reports whether Stop has asked the compile to end. It is cheap enough to call every few hundred
// steps of a loop.
func (b *Bag) Stopped() bool {
	if b.stopped {
		return true
	}
	if b.Stop != nil && b.Stop() {
		b.stopped = true
	}
	return b.stopped
}

// Errors returns the number of errors recorded.
func (b *Bag) Errors() int { return b.errors }

// HasErrors reports whether any error was recorded.
func (b *Bag) HasErrors() bool { return b.errors > 0 || b.full }

// Full reports whether the error cap was reached and later diagnostics were dropped.
func (b *Bag) Full() bool { return b.full }
