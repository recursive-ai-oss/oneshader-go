package syntax

import (
	"os"
	"path/filepath"
	"testing"

	"recursiveai.org/go/oneshader/diag"
)

func synFuzzSeeds(f *testing.F) {
	seeds := []string{
		"struct S { float4 a : POSITION; int b; }; cbuffer C : register(b0) { float4x4 m; }\n",
		"[numthreads(8,8,1)] void main(uint3 id : SV_DispatchThreadID) { for (int i = 0; i < 4; ++i) { if (i) continue; else break; } }\n",
		"template<typename T> T f(T x) { return (T)x * 2; }\nStructuredBuffer<float> b; Texture2D<float4> t;\n",
		"float4 x = a ? b : c; int y[3] = {1,2,3}; switch (x) { case 1: break; default: ; }\n",
		"0x1fUL 1.5e+3f 'a' \"str\\\"\" /* open",
		"namespace N { enum class E : uint { A, B = 2 }; } typedef float4 V; interface I { void f(); };\n",
		"((((((((((((((((((((((((((((((((((((((((((((((((((((",
		"{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{",
	}
	for _, s := range seeds {
		f.Add([]byte(s))
	}
	if m, _ := filepath.Glob("../testdata/corpus/*.hlsl"); m != nil {
		for _, p := range m {
			if b, err := os.ReadFile(p); err == nil {
				f.Add(b)
			}
		}
	}
}

func FuzzLex(f *testing.F) {
	synFuzzSeeds(f)
	f.Fuzz(func(t *testing.T, src []byte) {
		toks := synLex("fuzz.hlsl", src, diag.NewBag(20))
		if len(toks) == 0 || toks[len(toks)-1].Kind != EndOfFile {
			t.Fatal("token list does not end with EndOfFile")
		}
		prev := -1
		for _, tk := range toks {
			if tk.Span.Offset < prev {
				t.Fatalf("offsets go backwards at %q", tk.Text)
			}
			prev = tk.Span.Offset
		}
	})
}

func FuzzParse(f *testing.F) {
	synFuzzSeeds(f)
	f.Fuzz(func(t *testing.T, src []byte) {
		bag := diag.NewBag(20)
		toks := synLex("fuzz.hlsl", src, bag)
		u := Parse(toks, &ParseOptions{Bag: bag, MaxNesting: 32})
		if u == nil {
			t.Fatal("nil unit")
		}
	})
}
