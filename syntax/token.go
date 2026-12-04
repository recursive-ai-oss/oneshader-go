// Package syntax holds the HLSL lexer, the syntax tree and the parser.
//
// The lexer turns source bytes into tokens without allocating per token; the parser takes the tokens the
// preprocessor (package preprocess) produces and builds a tree of the declarations, statements and
// expressions of modern HLSL, leaving Bad nodes where it recovered from an error.
//
// The syntax tree is public so that tools can read HLSL, but it follows the language: a release may add node
// types, fields and token kinds, so a type switch over Node, Decl, Stmt or Expr needs a default case, and
// composite literals of tree nodes should use field names. Existing fields keep their meaning within a major
// version.
package syntax

import "recursiveai.org/go/oneshader/diag"

// Kind is the lexical class of a token.
type Kind uint8

// Token kinds. Keywords are Identifier tokens; the parser decides what a word means.
const (
	EndOfFile Kind = iota
	Identifier
	IntLiteral
	FloatLiteral
	StringLiteral
	CharLiteral
	HeaderName
	InvalidNumber
	UnterminatedString
	UnterminatedChar
	UnterminatedComment
	Unknown
	Pragma
	LBrace
	RBrace
	LParen
	RParen
	LBracket
	RBracket
	Semicolon
	Comma
	Dot
	Colon
	ColonColon
	Question
	Plus
	Minus
	Star
	Slash
	Percent
	Amp
	Pipe
	Caret
	Tilde
	Bang
	Less
	Greater
	Equal
	PlusPlus
	MinusMinus
	LessLess
	GreaterGreater
	LessEqual
	GreaterEqual
	EqualEqual
	BangEqual
	AmpAmp
	PipePipe
	PlusEqual
	MinusEqual
	StarEqual
	SlashEqual
	PercentEqual
	AmpEqual
	PipeEqual
	CaretEqual
	LessLessEqual
	GreaterGreaterEqual
	Hash
	HashHash
	Ellipsis
	// EndOfLine is returned only by Lexer.NextInLine at a line break; it is never part of a token list.
	EndOfLine
	numKinds
)

var kindNames = [numKinds]string{
	"EndOfFile", "Identifier", "IntLiteral", "FloatLiteral", "StringLiteral", "CharLiteral", "HeaderName",
	"InvalidNumber", "UnterminatedString", "UnterminatedChar", "UnterminatedComment", "Unknown", "Pragma",
	"LBrace", "RBrace", "LParen", "RParen", "LBracket", "RBracket", "Semicolon", "Comma", "Dot", "Colon",
	"ColonColon", "Question", "Plus", "Minus", "Star", "Slash", "Percent", "Amp", "Pipe", "Caret", "Tilde",
	"Bang", "Less", "Greater", "Equal", "PlusPlus", "MinusMinus", "LessLess", "GreaterGreater", "LessEqual",
	"GreaterEqual", "EqualEqual", "BangEqual", "AmpAmp", "PipePipe", "PlusEqual", "MinusEqual", "StarEqual",
	"SlashEqual", "PercentEqual", "AmpEqual", "PipeEqual", "CaretEqual", "LessLessEqual",
	"GreaterGreaterEqual", "Hash", "HashHash", "Ellipsis", "EndOfLine",
}

// String returns the kind's name, for example "LBrace".
func (k Kind) String() string {
	if int(k) < len(kindNames) {
		return kindNames[k]
	}
	return "Kind(?)"
}

// Flags describe how a token sat in the source.
type Flags uint8

// Token flags.
const (
	// LeadingSpace: whitespace or a comment came between the previous token and this one.
	LeadingSpace Flags = 1 << iota
	// AtLineStart: the token is the first on its line (comments and whitespace aside).
	AtLineStart
	// FromMacro: the token was produced by a macro expansion; its Span is the macro use.
	FromMacro
)

// Names returns the set flags by name in ascending flag order: "LeadingSpace", "AtLineStart", "FromMacro".
func (f Flags) Names() []string {
	var out []string
	if f&LeadingSpace != 0 {
		out = append(out, "LeadingSpace")
	}
	if f&AtLineStart != 0 {
		out = append(out, "AtLineStart")
	}
	if f&FromMacro != 0 {
		out = append(out, "FromMacro")
	}
	return out
}

// Token is one lexical token. Text is the spelling, with line continuations removed; for a Pragma token
// it is the directive's text after "#pragma". Span is the token's place in its file, in UTF-16 units; the
// span of a macro expansion's tokens is the use of the macro.
type Token struct {
	Kind  Kind
	Flags Flags
	Text  string
	Span  diag.Span
}

// HasSpace reports whether the token had leading whitespace.
func (t Token) HasSpace() bool { return t.Flags&LeadingSpace != 0 }

// Span is a place in a source file; see the root package's Span for the units.
type Span = diag.Span
