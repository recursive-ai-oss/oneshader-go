package preprocess

import (
	"errors"
	"fmt"
	"runtime"
	"strings"
	"testing"
	"testing/fstest"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/syntax"
)

func ppRun(t *testing.T, src string, opts *Options) (string, []diag.Diagnostic) {
	t.Helper()
	bag := diag.NewBag(0)
	r := Preprocess("t.hlsl", []byte(src), ppBag(opts, bag))
	return strings.TrimSpace(syntax.ToText(r.Tokens)), bag.Items
}

func ppCodes(ds []diag.Diagnostic) diag.Code {
	var c []string
	for _, d := range ds {
		c = append(c, string(d.Code))
	}
	return diag.Code(strings.Join(c, ","))
}

func TestPreprocessMacros(t *testing.T) {
	cases := []struct{ name, src, want string }{
		{"object", "#define N 4\nint a[N];", "int a[4];"},
		{"function", "#define ADD(a,b) ((a)+(b))\nADD(1,2*3)", "((1)+(2*3))"},
		{"stringify", "#define S(x) #x\nS(hello world)", `"hello world"`},
		{"paste", "#define P(a,b) a##b\nP(foo,12)", "foo12"},
		{"variadic", "#define V(...) f(__VA_ARGS__)\nV(1,2,3)", "f(1,2,3)"},
		{"undef", "#define A 1\n#undef A\nA", "A"},
		{"nested", "#define A B\n#define B 7\nA", "7"},
		{"self reference stops", "#define R R+1\nR", "R+1"},
		{"line", "\n\n__LINE__", "3"},
		{"continuation", "#define L 1 + \\\n 2\nL", "1 + 2"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, ds := ppRun(t, c.src, nil)
			if got != c.want || len(ds) != 0 {
				t.Fatalf("got %q (%v), want %q", got, ds, c.want)
			}
		})
	}
}

func TestPreprocessConditionals(t *testing.T) {
	cases := []struct{ name, src, want string }{
		{"if true", "#if 1+1 == 2\nyes\n#else\nno\n#endif", "yes"},
		{"elif", "#if 0\na\n#elif 1\nb\n#else\nc\n#endif", "b"},
		{"defined", "#define X\n#if defined(X) && !defined Y\nok\n#endif", "ok"},
		{"ifdef/ifndef", "#ifdef Q\nq\n#endif\n#ifndef Q\nnq\n#endif", "nq"},
		{"ternary and shifts", "#if (1 << 4) > 15 ? 1 : 0\nbig\n#endif", "big"},
		{"skipped group is not lexed", "#if 0\n\"unterminated\n#endif\nafter", "after"},
		{"nested skipped", "#if 0\n#if 1\nx\n#else\ny\n#endif\n#endif\nz", "z"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, ds := ppRun(t, c.src, nil)
			if got != c.want || len(ds) != 0 {
				t.Fatalf("got %q (%v), want %q", got, ds, c.want)
			}
		})
	}
}

func TestPreprocessDiagnostics(t *testing.T) {
	cases := []struct {
		name, src string
		code      diag.Code
	}{
		{"error directive", "#error stop here", diag.CodeErrorDirective},
		{"unterminated if", "#if 1\nx", diag.CodeUnterminatedConditional},
		{"stray endif", "#endif", diag.CodeStrayDirective},
		{"else after else", "#if 1\n#else\n#else\n#endif", diag.CodeElseAfterElse},
		{"unknown directive", "#frobnicate", diag.CodeUnknownDirective},
		{"division by zero", "#if 1/0\n#endif", diag.CodeDivisionByZero},
		{"missing include", "#include \"nope.h\"", diag.CodeIncludeNotFound},
		{"argument count", "#define F(a,b) a\nF(1)", diag.CodeMacroArgumentCount},
		{"unterminated call", "#define F(a) a\nF(1", diag.CodeUnterminatedMacroCall},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, ds := ppRun(t, c.src, nil)
			if !strings.Contains(string(ppCodes(ds)), string(c.code)) {
				t.Fatalf("diagnostics %q, want %s", ppCodes(ds), c.code)
			}
		})
	}
}

func TestPreprocessPositions(t *testing.T) {
	bag := diag.NewBag(0)
	r := Preprocess("p.hlsl", []byte("#define M a b\n  x M\n"), &Options{Bag: bag})
	// x at 2:3; both tokens of M's expansion carry the position of the use, 2:5.
	var got []string
	for _, tk := range r.Tokens {
		got = append(got, fmt.Sprintf("%s@%d:%d", tk.Text, tk.Span.Line, tk.Span.Column))
	}
	want := "x@2:3 a@2:5 b@2:5 @3:1"
	if s := strings.Join(got, " "); s != want {
		t.Fatalf("got %q want %q", s, want)
	}
}

func TestPreprocessPredefinedAndDefines(t *testing.T) {
	got, _ := ppRun(t, "__HLSL_VERSION __SHADER_TARGET_STAGE __SHADER_TARGET_MAJOR __SHADER_TARGET_MINOR __spirv__ __SPIRV_MINOR_VERSION__ D E(2)",
		&Options{TargetProfile: "cs_6_6", SPIRVMinor: 3, HLSLVersion: 2018,
			Defines: []Define{{Name: "D"}, {Name: "E(x)", Value: "x*x", HasValue: true}}})
	if !strings.HasPrefix(got, "2018 ") || !strings.HasSuffix(got, "3 1 2*2") {
		t.Fatalf("got %q", got)
	}
	if !strings.Contains(got, " 6 6 ") {
		t.Fatalf("profile macros missing in %q", got)
	}
}

func TestPreprocessIncludes(t *testing.T) {
	fsys := fstest.MapFS{
		"lib/a.h":   {Data: []byte("#pragma once\n#define A 5\nint a;\n")},
		"lib/b.h":   {Data: []byte("#include \"a.h\"\nint b = A;\n")},
		"main.hlsl": {Data: []byte("")},
	}
	opts := &Options{Resolver: FSResolver(fsys, "lib")}
	bag := diag.NewBag(0)
	r := Preprocess("main.hlsl", []byte("#include \"b.h\"\n#include <a.h>\nA\n"), ppBag(opts, bag))
	if len(bag.Items) != 0 {
		t.Fatalf("diagnostics: %v", bag.Items)
	}
	if got, want := strings.TrimSpace(syntax.ToText(r.Tokens)), "int a;\nint b = 5;\n5"; got != want {
		t.Fatalf("got %q want %q", got, want)
	}
	if strings.Join(r.Files, ",") != "main.hlsl,lib/b.h,lib/a.h" {
		t.Fatalf("files %v", r.Files)
	}
	_, err := FSResolver(fsys).Resolve(IncludeRequest{Name: "zzz.h", From: "main.hlsl"})
	var nf *NotFoundError
	if !errors.Is(err, ErrNotFound) || !errors.As(err, &nf) || len(nf.Searched) == 0 {
		t.Fatalf("want a NotFoundError listing places, got %v", err)
	}
}

func TestPreprocessPragmaReachesParser(t *testing.T) {
	bag := diag.NewBag(0)
	r := Preprocess("t.hlsl", []byte("#pragma pack_matrix(row_major)\nint x;\n"), &Options{Bag: bag})
	if len(r.Tokens) == 0 || r.Tokens[0].Kind.String() != "Pragma" && !strings.Contains(r.Tokens[0].Text, "pack_matrix") {
		t.Fatalf("pragma not passed through: %+v", r.Tokens[0])
	}
}

// Crafted inputs, one per limit. Each would run for a very long time or allocate without bound if the
// limit were missing.

func TestLimitIncludeDepth(t *testing.T) {
	self := ResolverFunc(func(req IncludeRequest) (IncludeFile, error) {
		return IncludeFile{Path: "self.h", Data: []byte("#include \"self.h\"\n")}, nil
	})
	_, ds := ppRun(t, "#include \"self.h\"", &Options{Resolver: self, Limits: Limits{MaxIncludeDepth: 5}})
	if !strings.Contains(string(ppCodes(ds)), string(diag.CodeIncludeDepth)) {
		t.Fatalf("got %q", ppCodes(ds))
	}
}

func TestLimitIncludeCount(t *testing.T) {
	r := ResolverFunc(func(req IncludeRequest) (IncludeFile, error) {
		return IncludeFile{Path: "x.h", Data: []byte("int x;\n")}, nil
	})
	src := strings.Repeat("#include \"x.h\"\n", 50)
	_, ds := ppRun(t, src, &Options{Resolver: r, Limits: Limits{MaxIncludeCount: 10}})
	if !strings.Contains(string(ppCodes(ds)), string(diag.CodePreprocessorLimit)) {
		t.Fatalf("got %q", ppCodes(ds))
	}
	// A negative count allows none.
	_, ds = ppRun(t, "#include \"x.h\"", &Options{Resolver: r, Limits: Limits{MaxIncludeCount: -1}})
	if len(ds) == 0 {
		t.Fatal("negative MaxIncludeCount should refuse includes")
	}
}

func TestLimitExpansionBomb(t *testing.T) {
	// Each level doubles: 2^40 tokens without a bound.
	var b strings.Builder
	b.WriteString("#define L0 x\n")
	for i := 1; i <= 40; i++ {
		fmt.Fprintf(&b, "#define L%d L%d L%d\n", i, i-1, i-1)
	}
	b.WriteString("L40\n")
	bag := diag.NewBag(0)
	r := Preprocess("bomb.hlsl", []byte(b.String()), &Options{Limits: Limits{MaxExpansionSteps: 10000, MaxOutputTokens: 10000}, Bag: bag})
	if !r.Stopped || !strings.Contains(string(ppCodes(bag.Items)), string(diag.CodePreprocessorLimit)) {
		t.Fatalf("stopped=%v codes=%q", r.Stopped, ppCodes(bag.Items))
	}
	if len(r.Tokens) > 10001 {
		t.Fatalf("%d tokens", len(r.Tokens))
	}
}

func TestLimitMacroNesting(t *testing.T) {
	// F(F(F(...))) nested arguments deeper than the limit.
	n := 200
	src := "#define F(x) x\n" + strings.Repeat("F(", n) + "1" + strings.Repeat(")", n)
	_, ds := ppRun(t, src, &Options{Limits: Limits{MaxMacroNesting: 16}})
	if !strings.Contains(string(ppCodes(ds)), string(diag.CodeMacroNesting)) {
		t.Fatalf("got %q", ppCodes(ds))
	}
}

func TestLimitErrorCap(t *testing.T) {
	src := strings.Repeat("#bogus\n", 500)
	bag := diag.NewBag(5)
	Preprocess("t.hlsl", []byte(src), &Options{Bag: bag})
	ds := bag.Items
	if len(ds) > 7 || !strings.Contains(string(ppCodes(ds)), string(diag.CodeTooManyErrors)) {
		t.Fatalf("%d diagnostics, %q", len(ds), ppCodes(ds))
	}
}

func TestDeterministic(t *testing.T) {
	src := "#define A(x) x##1\n#define B A(2) A(3)\nB B\n"
	a, _ := ppRun(t, src, nil)
	for i := 0; i < 5; i++ {
		if b, _ := ppRun(t, src, nil); a != b {
			t.Fatal("output differs between runs")
		}
	}
}

func BenchmarkPreprocess(b *testing.B) {
	src := ppBenchSource(b)
	b.SetBytes(int64(len(src)))
	b.ReportAllocs()
	for b.Loop() {
		r := Preprocess("loop_exits.hlsl", src, nil)
		if len(r.Tokens) < 100 {
			b.Fatal("too few tokens")
		}
	}
}

func TestLimitIncludeDepthNegativeAllowsNone(t *testing.T) {
	any := ResolverFunc(func(req IncludeRequest) (IncludeFile, error) {
		return IncludeFile{Path: req.Name, Data: []byte("int x;\n")}, nil
	})
	_, ds := ppRun(t, "#include \"a.h\"\n", &Options{Resolver: any, Limits: Limits{MaxIncludeDepth: -1}})
	if ppCodes(ds) != diag.CodeIncludeDepth {
		t.Fatalf("negative depth: got %q", ppCodes(ds))
	}
	_, ds = ppRun(t, "#include \"a.h\"\n", &Options{Resolver: any})
	if len(ds) != 0 {
		t.Fatalf("default depth: got %q", ppCodes(ds))
	}
}

func TestResolverReturningNothingIsNotFound(t *testing.T) {
	none := ResolverFunc(func(req IncludeRequest) (IncludeFile, error) { return IncludeFile{}, nil })
	_, ds := ppRun(t, "#include \"x.h\"\nint a;\n", &Options{Resolver: none})
	if ppCodes(ds) != diag.CodeIncludeNotFound {
		t.Fatalf("got %q", ppCodes(ds))
	}
}

// A chain of object-like macros that each end in the next is iterative, so it may run deeper than the
// argument nesting limit; only the sixteen-fold frame bound applies.
func TestLimitRescanChainDeeperThanNesting(t *testing.T) {
	var b strings.Builder
	b.WriteString("#define A0 1,\n")
	for i := 1; i <= 1000; i++ {
		fmt.Fprintf(&b, "#define A%d A%d A%d\n", i, i-1, i-1)
	}
	b.WriteString("A1000\n")
	bag := diag.NewBag(0)
	r := Preprocess("t.hlsl", []byte(b.String()), &Options{Bag: bag})
	if !r.Stopped || ppCodes(bag.Items) != diag.CodePreprocessorLimit {
		t.Fatalf("stopped=%v codes=%q", r.Stopped, ppCodes(bag.Items))
	}
}

// Calls nested 100000 deep reach the nesting limit after reading a bounded number of tokens, with the
// arguments shared between levels rather than copied at each.
func TestLimitNestedCallsHundredThousandDeep(t *testing.T) {
	n := 100000
	src := "#define F(x) x\nint a = " + strings.Repeat("F(", n) + "1" + strings.Repeat(")", n) + ";\n"
	bag := diag.NewBag(0)
	r := Preprocess("t.hlsl", []byte(src), &Options{Bag: bag})
	if !r.Stopped || ppCodes(bag.Items) != diag.CodeMacroNesting {
		t.Fatalf("stopped=%v codes=%q", r.Stopped, ppCodes(bag.Items))
	}
}

// A macro that repeats its argument four times must stop before the held replacement lists use the
// memory the output limit alone would allow.
func TestLimitQuadrupleStopsEarly(t *testing.T) {
	src := "#define F(x) x x x x\nint a[] = { " + strings.Repeat("F(", 20) + "1" + strings.Repeat(")", 20) + " };\n"
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)
	bag := diag.NewBag(0)
	r := Preprocess("t.hlsl", []byte(src), &Options{Bag: bag})
	runtime.ReadMemStats(&m1)
	if !r.Stopped || ppCodes(bag.Items) != diag.CodePreprocessorLimit {
		t.Fatalf("stopped=%v codes=%q", r.Stopped, ppCodes(bag.Items))
	}
	if got := (m1.TotalAlloc - m0.TotalAlloc) >> 20; got > 700 {
		t.Fatalf("allocated %d MiB", got)
	}
}

// ppBag returns opts (which may be nil) with its diagnostics collected in bag.
func ppBag(opts *Options, bag *diag.Bag) *Options {
	var o Options
	if opts != nil {
		o = *opts
	}
	o.Bag = bag
	return &o
}
