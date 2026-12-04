package oneshader

import (
	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/internal/core"
)

// Span locates text in a source file; see [diag.Span].
type Span = diag.Span

// Severity is how serious a diagnostic is; see [diag.Severity].
type Severity = diag.Severity

// Severities. The values are stable.
const (
	SeverityInfo    = diag.Info
	SeverityWarning = diag.Warning
	SeverityError   = diag.Error
)

// Diagnostic is one message from the compiler; see [diag.Diagnostic]. Its Code is a stable "OSHnnnn" value
// (the diag.Code constants).
type Diagnostic = diag.Diagnostic

// Code is a stable diagnostic code; see [diag.Code]. The published codes are the diag.Code constants.
type Code = diag.Code

// Bag collects diagnostics up to a cap on errors; see [diag.Bag].
type Bag = diag.Bag

// NewBag returns a Bag that keeps at most maxErrors errors; 0 means 100.
func NewBag(maxErrors int) *Bag { return diag.NewBag(maxErrors) }

// Limits bounds what untrusted HLSL can make the compiler do. A zero field means its default, and limits
// cannot be switched off. A negative field also means the default, except MaxIncludeCount and
// MaxIncludeDepth where a negative value means no include is allowed.
type Limits struct {
	// MaxIncludeDepth is the deepest chain of nested #include directives (default 64). The main file is
	// depth 0; an include that would make the chain longer than the limit is OSH0122. A negative value allows
	// no include at all (the first one is OSH0122).
	MaxIncludeDepth int
	// MaxIncludeCount is the most files one compile may open through #include, counting repeats
	// (default 4096; a negative value allows none). Exceeding it is OSH0128.
	MaxIncludeCount int
	// MaxExpansionSteps bounds the tokens the macro expander handles in one compile (default 5,000,000).
	// Exceeding it is OSH0128.
	MaxExpansionSteps int
	// MaxOutputTokens bounds the tokens the preprocessor returns (default 2,000,000). Exceeding it is
	// OSH0128.
	MaxOutputTokens int
	// MaxMacroNesting bounds how deeply macro expansions nest, through replacement lists and
	// arguments (default 128). Exceeding it is OSH0127.
	MaxMacroNesting int
	// MaxNesting bounds the nesting of blocks, parentheses, brackets, namespaces and template argument
	// lists in the parser (default 256). Exceeding it is OSH0203.
	MaxNesting int
	// MaxErrors is the number of errors kept before the compiler adds OSH0004 and drops the rest
	// (default 100).
	MaxErrors int
	// MaxIRInstructions bounds the instructions of the lowered program, all functions together (default
	// 500,000). Exceeding it is OSH0353.
	MaxIRInstructions int
	// MaxTemplateInstantiations bounds the distinct template instantiations of one compile (default
	// 100,000). Exceeding it is OSH0353.
	MaxTemplateInstantiations int
	// MaxArrayBytes bounds the size in bytes of one array, all dimensions together, and of one struct
	// (default 1 GiB). Exceeding it is OSH0353.
	MaxArrayBytes int64
}

// WithDefaults returns l with every unset field replaced by its default. In the result MaxIncludeCount
// and MaxIncludeDepth are never negative (0 then means no includes).
func (l Limits) WithDefaults() Limits {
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
	def(&l.MaxNesting, core.DefaultMaxNesting)
	def(&l.MaxErrors, core.DefaultMaxErrors)
	def(&l.MaxIRInstructions, core.DefaultMaxIRInstructions)
	def(&l.MaxTemplateInstantiations, core.DefaultMaxTemplateInstantiations)
	if l.MaxArrayBytes <= 0 {
		l.MaxArrayBytes = core.DefaultMaxArrayBytes
	}
	return l
}
