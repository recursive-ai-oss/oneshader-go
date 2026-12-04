// Package diag defines the diagnostics every compiler stage reports: positions, severities, stable codes and
// the Bag that collects them with a cap, so hostile input cannot grow the list without bound.
package diag

import (
	"context"
	"strconv"
	"strings"
)

// Span locates text in a source file. Line and Column are 1-based; Column and Offset count UTF-16 code
// units of the original file (a character outside the basic plane counts two), so a position agrees with
// what editors that speak the language server protocol report. Offset is 0-based. Length is the extent in
// the same units. The zero Span means "no location".
type Span struct {
	// File is the source file name as the compile was given it.
	File string
	// Line is the 1-based line.
	Line int
	// Column is the 1-based column, in UTF-16 code units.
	Column int
	// Offset is the 0-based offset into the file, in UTF-16 code units.
	Offset int
	// Length is the extent in UTF-16 code units; 0 when the position is a point.
	Length int
}

// IsKnown reports whether the span names a place: it has a file and a line.
func (s Span) IsKnown() bool { return s.File != "" && s.Line > 0 }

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
	// Severity is how serious the diagnostic is.
	Severity Severity
	// Code is the stable OSHnnnn code.
	Code Code
	// Message is what is wrong and what to do about it.
	Message string
	// Span is where it happened.
	Span Span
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
	b.WriteString(string(d.Code))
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
// An error identical to the diagnostic before it is dropped. After MaxErrors errors (0 means 100) it records one OSH0004 error and drops everything
// else. The zero Bag is ready to use.
type Bag struct {
	// Items is the diagnostics in the order they were reported.
	Items []Diagnostic
	// MaxErrors is the error count after which further errors are dropped; 0 means 100.
	MaxErrors int
	// Context, when set, is polled by the compiler's long loops; once it is done the phase in progress
	// ends early and Stopped stays true. A nil Context never stops.
	Context context.Context
	errors  int
	full    bool
	stopped bool
}

// NewBag returns a bag that keeps at most maxErrors errors (0 means defaultMaxErrors).
func NewBag(maxErrors int) *Bag {
	if maxErrors <= 0 {
		maxErrors = defaultMaxErrors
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
		max = defaultMaxErrors
	}
	if d.Severity == Error {
		// An error identical to the diagnostic just before it adds nothing; a loop that reports the same
		// problem again and again must not use up the cap.
		if n := len(b.Items); n > 0 && b.Items[n-1] == d {
			return
		}
		if b.errors >= max {
			b.full = true
			b.Items = append(b.Items, Diagnostic{Severity: Error, Code: CodeTooManyErrors,
				Message: "too many errors; fix the first ones and compile again", Span: d.Span})
			return
		}
		b.errors++
	} else if len(b.Items) >= 4*max+b.errors {
		return
	}
	b.Items = append(b.Items, d)
}

// Stopped reports whether the Context is done. It is cheap enough to call every few hundred
// steps of a loop.
func (b *Bag) Stopped() bool {
	if b.stopped {
		return true
	}
	if b.Context != nil {
		select {
		case <-b.Context.Done():
			b.stopped = true
		default:
		}
	}
	return b.stopped
}

// Errors returns the number of errors recorded.
func (b *Bag) Errors() int { return b.errors }

// HasErrors reports whether any error was recorded.
func (b *Bag) HasErrors() bool { return b.errors > 0 || b.full }

// Full reports whether the error cap was reached and later diagnostics were dropped.
func (b *Bag) Full() bool { return b.full }

// defaultMaxErrors is the error cap of a zero Bag.
const defaultMaxErrors = 100

// Code is a stable diagnostic code, "OSH" and four digits. A code is never reused for another problem, so
// tools may match on it.
type Code string

// String returns the code as text, for example "OSH0200".
func (c Code) String() string { return string(c) }
