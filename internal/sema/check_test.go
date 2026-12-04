package sema_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/preprocess"
	"recursiveai.org/go/oneshader/syntax"
)

// check runs the front end on src and returns what Check learned and every error code it reported.
func check(src string, opts sema.Options) (*sema.Info, []string) {
	bag := diag.NewBag(0)
	pre := preprocess.Preprocess("t.hlsl", []byte(src), &preprocess.Options{Bag: bag})
	unit := syntax.Parse(pre.Tokens, &syntax.ParseOptions{Bag: bag})
	var info *sema.Info
	if !bag.HasErrors() {
		info = sema.Check(unit, bag, opts)
	}
	var codes []string
	for _, d := range bag.Items {
		if d.Severity == diag.Error {
			codes = append(codes, string(d.Code))
		}
	}
	return info, codes
}

const cs = "[shader(\"compute\")] [numthreads(1,1,1)] void CSMain(uint3 id : SV_DispatchThreadID) {}\n"

func TestDiagnostics(t *testing.T) {
	tests := []struct {
		name, src string
		want      diag.Code // want is the one expected error code, or "" for a clean check
		opts      sema.Options
	}{
		{"clean compute", cs, "", sema.Options{}},
		{"undeclared name", "void f() { x = 1; }\n", diag.CodeUndeclared, sema.Options{}},
		{"redefinition", "void f() {}\nvoid f() {}\n", diag.CodeRedefinition, sema.Options{}},
		{"type mismatch", "struct S { float a; };\nvoid f() { S s = 1.0; }\n", diag.CodeTypeMismatch, sema.Options{}},
		{"too many arguments", "float g(float a) { return a; }\nvoid f() { g(1.0, 2.0); }\n", diag.CodeArgumentCount, sema.Options{}},
		{"no overload", "struct S { float a; };\nfloat g(float a) { return a; }\nvoid f() { S s; g(s); }\n", diag.CodeNoOverload, sema.Options{}},
		{"missing return", "float g(float a) { if (a > 0) return a; }\n", diag.CodeMissingReturn, sema.Options{}},
		{"recursion", "void f() { f(); }\n", diag.CodeBadFunction, sema.Options{}},
		{"member of a struct only declared so far", "struct A;\nstruct B { A a; };\nstruct A { B b; };\n", diag.CodeBadType, sema.Options{}},
		{"member of a struct defined later", "struct A;\nstruct B { A a[2]; };\nstruct A { int b; };\n", diag.CodeBadType, sema.Options{}},
		{"struct defined after its forward declaration", "struct A;\nstruct A { int b; };\nstruct B { A a; };\n", "", sema.Options{}},
		{"array dimensions that multiply past the element limit", "groupshared float a[65536][65536][65536];\n", diag.CodeLimit, sema.Options{}},
		{"16-bit type off", "uint16_t x;\n", diag.CodeSixteenBitTypesOff, sema.Options{}},
		{"16-bit type on", "uint16_t x;\n", "", sema.Options{Enable16BitTypes: true}},

		// Binding collisions key on the Vulkan set and binding: a register number is shared by every class unless [[vk::binding]] separates them.
		{"same class collides", "Texture2D a : register(t0);\nTexture2D b : register(t0);\n", diag.CodeBindingCollision, sema.Options{}},
		{"classes collide", "Texture2D a : register(t0);\nSamplerState b : register(s0);\n", diag.CodeBindingCollision, sema.Options{}},
		{"arrays take one binding", "Texture2D a[4] : register(t0);\nStructuredBuffer<float> b : register(t2);\n", "", sema.Options{}},
		{"vk binding collides", "[[vk::binding(1, 0)]] Texture2D a;\n[[vk::binding(1, 0)]] Texture2D b;\n", diag.CodeBindingCollision, sema.Options{}},

		// Valid forms the checker must accept.
		{"template array deduction", "template<typename T, int N> T Sum(T a[N]) { T s = (T)0; for (int i = 0; i < N; i++) s += a[i]; return s; }\nvoid f() { int v[4] = {1,2,3,4}; int s = Sum(v); }\n", "", sema.Options{}},
		{"template struct deduction", "template<typename T> struct Box { T value; };\ntemplate<typename T> T Unbox(Box<T> b) { return b.value; }\nvoid f() { Box<float> b; b.value = 1; float x = Unbox(b); }\n", "", sema.Options{}},
		{"failed deduction is no overload", "template<typename T> struct Box { T value; };\ntemplate<typename T> T Unbox(Box<T> b) { return b.value; }\nvoid f() { Unbox(1.0); }\n", diag.CodeNoOverload, sema.Options{}},
		{"operator index and call", "struct V { float a; float b; float operator[](int i) { return i == 0 ? a : b; } float operator()(float x) { return x * a; } };\nvoid f() { V v; float x = v[1] + v(2.0); }\n", "", sema.Options{}},
		{"constant buffer reads as its struct", "struct F { float4 t; };\nConstantBuffer<F> cb : register(b0);\nvoid f() { F copy = cb; }\n", "", sema.Options{}},
		{"GetDimensions with a mip level", "Texture2D<float4> T;\nvoid f() { uint w, h, l; T.GetDimensions(1, w, h, l); }\n", "", sema.Options{}},
		{"GetDimensions needs variables", "Texture2D<float4> T;\nvoid f() { uint w; T.GetDimensions(w, 1); }\n", diag.CodeNotAssignable, sema.Options{}},
		{"sampler state block", "SamplerState S : register(s0) { Filter = MIN_MAG_MIP_LINEAR; AddressU = Wrap; };\n", "", sema.Options{}},
		{"sizeof array type", "static const uint n = sizeof(float[5]);\n", "", sema.Options{}},
		{"and or select", "void f() { bool3 p = bool3(true, false, true); bool3 q = and(p, p); bool3 r = or(p, q); float3 s = select(p, float3(1,2,3), float3(4,5,6)); }\n", "", sema.Options{}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, codes := check(tc.src, tc.opts)
			switch {
			case tc.want == "" && len(codes) != 0:
				t.Errorf("unexpected errors %v", codes)
			case tc.want != "" && (len(codes) != 1 || diag.Code(codes[0]) != tc.want):
				t.Errorf("errors %v, want [%s]", codes, tc.want)
			}
		})
	}
}

// A struct that contains itself, directly or through a template that keeps instantiating itself, is refused
// in bounded time (the nested template used to instantiate itself exponentially).
func TestSelfContainingStruct(t *testing.T) {
	for _, src := range []string{
		"struct S { S s; };\n",
		"struct S { S s[2]; };\n",
		"template<typename T> struct B { T v; B<B<T> > n; };\nB<int> x;\n",
	} {
		if _, codes := check(src, sema.Options{}); len(codes) == 0 {
			t.Errorf("%q: no error", src)
		}
	}
}

func TestInfoEntries(t *testing.T) {
	info, codes := check(cs+"[shader(\"vertex\")] float4 VSMain(float4 p : POSITION) : SV_Position { return p; }\n", sema.Options{})
	if len(codes) != 0 || info == nil {
		t.Fatalf("errors %v", codes)
	}
	if len(info.Entries) != 2 || info.Entry("CSMain") == nil || info.Entry("VSMain") == nil || info.Entry("nope") != nil {
		t.Errorf("entries: %d", len(info.Entries))
	}
	if e := info.Entry("CSMain"); e.NumThreads != [3]int{1, 1, 1} {
		t.Errorf("numthreads %v", e.NumThreads)
	}
}

// corpus returns the checked-in corpus shaders.
func corpus(tb testing.TB) map[string][]byte {
	tb.Helper()
	m, _ := filepath.Glob("../../testdata/corpus/*.hlsl")
	out := map[string][]byte{}
	for _, p := range m {
		b, err := os.ReadFile(p)
		if err != nil {
			tb.Fatal(err)
		}
		out[p] = b
	}
	if len(out) == 0 {
		tb.Fatal("no corpus shaders found")
	}
	return out
}

func TestCorpusChecksClean(t *testing.T) {
	for p, src := range corpus(t) {
		if _, codes := check(string(src), sema.Options{}); len(codes) != 0 {
			t.Errorf("%s: errors %v", filepath.Base(p), codes)
		}
	}
}

func FuzzCheck(f *testing.F) {
	for _, s := range []string{
		cs,
		"template<typename T, int N> T Sum(T a[N]) { T s = (T)0; return s; }\nvoid f() { int v[4]; Sum(v); }\n",
		"struct S { float4 a; float operator[](int i) { return a[i]; } };\nStructuredBuffer<S> B : register(t0);\n",
		"Texture2D T; SamplerState S; float4 f(float2 uv) { return T.Sample(S, uv); }\n",
		"template<typename T> struct B { T v; B<B<T> > n; };\nB<int> x;\n",
		"void f() { f(); }\nint g(int x) { return g(x); }\n",
		"static const int a[3] = {1,2,3}; cbuffer C { float4x4 m : packoffset(c0); row_major float2x3 r; };\n",
	} {
		f.Add([]byte(s))
	}
	for _, src := range corpus(f) {
		f.Add(src)
	}
	f.Fuzz(func(t *testing.T, src []byte) {
		bag := diag.NewBag(50)
		pre := preprocess.Preprocess("fuzz.hlsl", src, &preprocess.Options{Bag: bag})
		unit := syntax.Parse(pre.Tokens, &syntax.ParseOptions{Bag: bag})
		if bag.HasErrors() {
			return
		}
		info := sema.Check(unit, bag, sema.Options{Enable16BitTypes: len(src)%2 == 0})
		if info == nil {
			t.Fatal("Check returned nil")
		}
		for _, d := range bag.Items {
			if d.Severity == diag.Error && strings.TrimSpace(d.Message) == "" {
				t.Fatalf("error %s has no message", d.Code)
			}
		}
	})
}

// BenchmarkCheck times semantic analysis of the largest corpus shader; parsing is outside the timer.
func BenchmarkCheck(b *testing.B) {
	var src []byte
	for _, s := range corpus(b) {
		if len(s) > len(src) {
			src = s
		}
	}
	bag := diag.NewBag(0)
	pre := preprocess.Preprocess("b.hlsl", src, &preprocess.Options{Bag: bag})
	unit := syntax.Parse(pre.Tokens, &syntax.ParseOptions{Bag: bag})
	if bag.HasErrors() || sema.Check(unit, diag.NewBag(0), sema.Options{}) == nil {
		b.Fatalf("corpus shader does not check clean: %v", bag.Items)
	}
	b.SetBytes(int64(len(src)))
	b.ReportAllocs()
	for b.Loop() {
		sema.Check(unit, diag.NewBag(0), sema.Options{})
	}
}

// BenchmarkParseAndCheck times the whole front end on the same shader.
func BenchmarkParseAndCheck(b *testing.B) {
	var src []byte
	for _, s := range corpus(b) {
		if len(s) > len(src) {
			src = s
		}
	}
	b.SetBytes(int64(len(src)))
	b.ReportAllocs()
	for b.Loop() {
		bag := diag.NewBag(0)
		pre := preprocess.Preprocess("b.hlsl", src, &preprocess.Options{Bag: bag})
		sema.Check(syntax.Parse(pre.Tokens, &syntax.ParseOptions{Bag: bag}), bag, sema.Options{})
	}
}

// Push constants, resources and groupshared or static variables never join the implicit Globals buffer.
func TestImplicitGlobalsLeavesOutSpecialStorage(t *testing.T) {
	src := "[[vk::push_constant]] struct { uint x; } P;\n" +
		"[[vk::push_constant]] struct PC { uint y; };\n" +
		"uint plain;\nstatic uint s = 1;\ngroupshared uint g[4];\nTexture2D tex : register(t0);\n" +
		"[shader(\"compute\")] [numthreads(1,1,1)] void CSMain() { g[0] = P.x + plain + s; }\n"
	info, codes := check(src, sema.Options{})
	if len(codes) != 0 {
		t.Fatalf("errors %v", codes)
	}
	for _, cb := range info.CBuffers {
		for _, m := range cb.Members {
			if m.Name != "plain" {
				t.Errorf("%s joined the implicit constant buffer", m.Name)
			}
		}
	}
}
