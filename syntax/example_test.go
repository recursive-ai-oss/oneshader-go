package syntax_test

import (
	"fmt"

	"recursiveai.org/go/oneshader/syntax"
)

func ExampleLexer_Tokens() {
	for _, t := range syntax.NewLexer("a.hlsl", []byte("x += 1.5f;"), nil).Tokens() {
		fmt.Println(t.Kind, t.Text, t.Span.Line, t.Span.Column)
	}
	// Output:
	// Identifier x 1 1
	// PlusEqual += 1 3
	// FloatLiteral 1.5f 1 6
	// Semicolon ; 1 10
	// EndOfFile  1 11
}

func ExampleParse() {
	toks := syntax.NewLexer("a.hlsl", []byte("struct S { float a; };\nvoid f() {}\n"), nil).Tokens()
	u := syntax.Parse(toks, nil)
	for _, d := range u.Decls {
		switch d := d.(type) {
		case *syntax.StructDecl:
			fmt.Println("struct", d.Name.Text, len(d.Members))
		case *syntax.FuncDecl:
			fmt.Println("func", d.Name)
		}
	}
	// Output:
	// struct S 1
	// func f
}
