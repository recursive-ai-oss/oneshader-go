package syntax

import (
	"os"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/diag"
)

func synParse(src string, maxNest int) (*Unit, []diag.Diagnostic) {
	bag := diag.NewBag(0)
	toks := synLex("t.hlsl", []byte(src), bag)
	u := Parse(toks, &ParseOptions{Bag: bag, MaxNesting: maxNest})
	return u, bag.Items
}

func synCodes(ds []diag.Diagnostic) diag.Code {
	var c []string
	for _, d := range ds {
		c = append(c, string(d.Code))
	}
	return diag.Code(strings.Join(c, ","))
}

func TestLexKindsAndSpans(t *testing.T) {
	toks := synLex("t.hlsl", []byte("a += 0x1Fu;\n  1.5e-3f >>= 'c' \"s\" // x\n/* y */ ::"), nil)
	type kt struct {
		k    Kind
		text string
		l, c int
	}
	want := []kt{
		{Identifier, "a", 1, 1}, {PlusEqual, "+=", 1, 3}, {IntLiteral, "0x1Fu", 1, 6}, {Semicolon, ";", 1, 11},
		{FloatLiteral, "1.5e-3f", 2, 3}, {GreaterGreaterEqual, ">>=", 2, 11}, {CharLiteral, "'c'", 2, 15},
		{StringLiteral, `"s"`, 2, 19}, {ColonColon, "::", 3, 9}, {EndOfFile, "", 3, 11},
	}
	if len(toks) != len(want) {
		t.Fatalf("got %d tokens: %+v", len(toks), toks)
	}
	for i, w := range want {
		g := toks[i]
		if g.Kind != w.k || g.Text != w.text || g.Span.Line != w.l || g.Span.Column != w.c {
			t.Errorf("token %d: got %v %q %d:%d, want %v %q %d:%d", i, g.Kind, g.Text, g.Span.Line, g.Span.Column, w.k, w.text, w.l, w.c)
		}
	}
}

func TestLexUTF16Columns(t *testing.T) {
	// U+1F600 takes two UTF-16 units; the identifier after it starts at column 6.
	toks := synLex("t.hlsl", []byte("\"\U0001F600\" x"), nil)
	if toks[1].Text != "x" || toks[1].Span.Column != 6 || toks[1].Span.Offset != 5 {
		t.Fatalf("got %+v", toks[1])
	}
}

func TestLexLineBreaks(t *testing.T) {
	toks := synLex("t.hlsl", []byte("a\r\nb\rc\nd"), nil)
	var lines []int
	for _, tk := range toks[:4] {
		lines = append(lines, tk.Span.Line)
	}
	if lines[0] != 1 || lines[1] != 2 || lines[2] != 3 || lines[3] != 4 {
		t.Fatalf("lines %v", lines)
	}
}

func TestLexDiagnostics(t *testing.T) {
	cases := []struct {
		src  string
		code diag.Code
	}{
		{`"open`, diag.CodeUnterminatedString},
		{`'x`, diag.CodeUnterminatedChar},
		{`''`, diag.CodeEmptyChar},
		{`/* open`, diag.CodeUnterminatedComment},
		{`0x`, diag.CodeBadNumber},
	}
	for _, c := range cases {
		bag := diag.NewBag(0)
		synLex("t.hlsl", []byte(c.src), bag)
		if !strings.Contains(string(synCodes(bag.Items)), string(c.code)) {
			t.Errorf("%q: got %q, want %s", c.src, synCodes(bag.Items), c.code)
		}
	}
}

func TestParseDeclarations(t *testing.T) {
	src := `
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
cbuffer Frame : register(b1) { float4x4 vp; float time; };
Texture2D<float4> tex : register(t0);
enum class Mode : uint { A, B = 2 };
namespace N { float sq(float x) { return x * x; } }
template<typename T> T twice(T v) { return v + v; }
[numthreads(8, 8, 1)]
void cs(uint3 id : SV_DispatchThreadID) {
    for (int i = 0; i < 4; ++i) { if (i == 2) continue; else break; }
    switch (id.x) { case 1: break; default: break; }
}
`
	u, ds := synParse(src, 0)
	if len(ds) != 0 {
		t.Fatalf("diagnostics: %v", ds)
	}
	var kinds []string
	for _, d := range u.Decls {
		switch d.(type) {
		case *StructDecl:
			kinds = append(kinds, "struct")
		case *CBufferDecl:
			kinds = append(kinds, "cbuffer")
		case *VarDecl:
			kinds = append(kinds, "var")
		case *EnumDecl:
			kinds = append(kinds, "enum")
		case *NamespaceDecl:
			kinds = append(kinds, "ns")
		case *FuncDecl:
			kinds = append(kinds, "func")
		default:
			kinds = append(kinds, "other")
		}
	}
	if got := strings.Join(kinds, " "); got != "struct cbuffer var enum ns func func" {
		t.Fatalf("got %s", got)
	}
	fn := u.Decls[6].(*FuncDecl)
	if fn.Name.String() != "cs" || len(fn.Params) != 1 || len(fn.Attrs) != 1 || len(fn.Body.Stmts) != 2 {
		t.Fatalf("function: %+v", fn)
	}
}

func TestParseRecovery(t *testing.T) {
	// The first function has a syntax error; the second must still parse.
	u, ds := synParse("void a() { int x = ; }\nvoid b() { return; }\n", 0)
	if len(ds) == 0 {
		t.Fatal("want an error")
	}
	var names []string
	for _, d := range u.Decls {
		if f, ok := d.(*FuncDecl); ok {
			names = append(names, f.Name.String())
		}
	}
	if strings.Join(names, ",") != "a,b" {
		t.Fatalf("functions %v, diagnostics %v", names, ds)
	}
	if ds[0].Span.Line != 1 {
		t.Fatalf("error at line %d", ds[0].Span.Line)
	}
}

func TestParseNoDuplicateErrorsPerToken(t *testing.T) {
	_, ds := synParse("void f() { int x = 1 }\n", 0)
	if len(ds) != 1 {
		t.Fatalf("got %d diagnostics: %v", len(ds), ds)
	}
}

// Crafted inputs for the nesting limit: each recurses once per level without the bound.
func TestLimitNesting(t *testing.T) {
	deep := 100000
	cases := map[string]string{
		"parens":   "int x = " + strings.Repeat("(", deep) + "1" + strings.Repeat(")", deep) + ";",
		"blocks":   "void f() " + strings.Repeat("{", deep) + strings.Repeat("}", deep),
		"brackets": "int x = a" + strings.Repeat("[", deep) + strings.Repeat("]", deep) + ";",
		"postfix":  "void f() { a" + strings.Repeat(".b", deep) + "; }",
		"calls":    "void f() { a" + strings.Repeat("()", deep) + "; }",
		"unary":    "int x = " + strings.Repeat("-", deep) + "1;",
		"ifs":      "void f() { " + strings.Repeat("if (1) ", deep) + ";}",
		"else-if":  "void f() { if (1) ; " + strings.Repeat("else if (1) ;", deep) + "}",
		"templ":    "template<typename T> struct W { T x; };\nW<" + strings.Repeat("W<", deep) + "int" + strings.Repeat(">", deep) + "> v;",
		"ns":       strings.Repeat("namespace N {", deep),
		"ternary":  "int x = " + strings.Repeat("1 ? 2 : ", deep) + "3;",
		"assign":   "void f() { " + strings.Repeat("a = ", deep) + "1; }",
	}
	for name, src := range cases {
		t.Run(name, func(t *testing.T) {
			_, ds := synParse(src, 64)
			found := false
			for _, d := range ds {
				if d.Code == diag.CodeSyntaxTooDeep {
					found = true
				}
			}
			if !found {
				t.Fatalf("no %s; got %.200s", diag.CodeSyntaxTooDeep, synCodes(ds))
			}
		})
	}
}

func BenchmarkLex(b *testing.B) {
	src, err := os.ReadFile("../testdata/corpus/loop_exits.hlsl")
	if err != nil {
		b.Fatal(err)
	}
	b.SetBytes(int64(len(src)))
	b.ReportAllocs()
	for b.Loop() {
		synLex("loop_exits.hlsl", src, nil)
	}
}

func BenchmarkParse(b *testing.B) {
	src, err := os.ReadFile("../testdata/corpus/loop_exits.hlsl")
	if err != nil {
		b.Fatal(err)
	}
	toks := synLex("loop_exits.hlsl", src, nil)
	b.SetBytes(int64(len(src)))
	b.ReportAllocs()
	for b.Loop() {
		bag := diag.NewBag(0)
		if u := Parse(toks, &ParseOptions{Bag: bag, MaxNesting: 0}); len(u.Decls) == 0 || len(bag.Items) != 0 {
			b.Fatal("parse failed")
		}
	}
}

func TestParseNestedTemplateArgs(t *testing.T) {
	// ">>" closes two argument lists; before it was split correctly only inside expressions.
	for _, s := range []string{"W<W<int>> v;", "W<W<W<int>>> v;", "W<W<W<int> > > v;",
		"void f() { W<W<int>> w = (W<W<int>>)1; int a = b >> c; bool q = x < y >> z; }"} {
		if _, ds := synParse("template<typename T> struct W { T x; };\n"+s, 0); len(ds) != 0 {
			t.Errorf("%q: %v", s, ds[0])
		}
	}
}

// Found by fuzzing: a template header with nothing after it ran the parser's position past the end of
// the tokens.
func TestParseTruncatedInput(t *testing.T) {
	for _, s := range []string{"template", "template<", "template<typename T>", "[numthreads(1", "struct", "cbuffer C", "namespace", "enum class", "typedef", "static"} {
		if _, ds := synParse(s, 0); len(ds) == 0 {
			t.Errorf("%q: want a diagnostic", s)
		}
	}
}

// synLex returns every token of src; bag may be nil.
func synLex(file string, src []byte, bag *diag.Bag) []Token { return NewLexer(file, src, bag).Tokens() }
