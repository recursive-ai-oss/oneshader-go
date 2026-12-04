package preprocess

import (
	"os"
	"path/filepath"
	"testing"

	"recursiveai.org/go/oneshader/syntax"
)

// ppFuzzResolver serves two small files whose includes point back at each other, so the fuzzer can reach
// the include paths without a file system.
func ppFuzzResolver() IncludeResolver {
	files := map[string]string{
		"a.h": "#pragma once\n#define A 1\n#include \"b.h\"\n",
		"b.h": "#define B(x) x##x\n#include \"a.h\"\n",
		"c.h": "#include \"c.h\"\nint c;\n",
	}
	return ResolverFunc(func(req IncludeRequest) (IncludeFile, error) {
		if s, ok := files[req.Name]; ok {
			return IncludeFile{Path: req.Name, Data: []byte(s)}, nil
		}
		return IncludeFile{}, &NotFoundError{Name: req.Name}
	})
}

func FuzzPreprocess(f *testing.F) {
	seeds := []string{
		"#define F(a,b) a##b + #a\nint x = F(1,2);\n",
		"#if defined(X) && (1 << 3) > 4\nint a;\n#elif 0\n#else\nint b;\n#endif\n",
		"#include \"a.h\"\n#include <c.h>\nB(3)\n",
		"#define R R R\nR\n#line 40 \"z.hlsl\"\n__LINE__ __FILE__\n#pragma pack_matrix(row_major)\n",
		"#define A(x) B(x)\n#define B(x) A(x)\nA(1)\n#error stop\n#undef A\n",
		"#if 1 ? 2 : (3\n",
		"#define V(...) __VA_ARGS__\nV(1,2,3) \\\n  next\n",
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
	lim := Limits{MaxIncludeDepth: 8, MaxIncludeCount: 32, MaxExpansionSteps: 20000, MaxOutputTokens: 20000, MaxMacroNesting: 16, MaxErrors: 20}
	f.Fuzz(func(t *testing.T, src []byte) {
		opts := Options{Resolver: ppFuzzResolver(), Limits: lim, Defines: []Define{{Name: "X"}, {Name: "G(a)", Value: "a+a", HasValue: true}}}
		r := Preprocess("fuzz.hlsl", src, &opts)
		if len(r.Tokens) == 0 || len(r.Files) == 0 {
			t.Fatal("no tokens or files")
		}
		if len(r.Tokens) > lim.MaxOutputTokens+1 {
			t.Fatalf("%d tokens exceed the output limit", len(r.Tokens))
		}
		// Same input, same output.
		r2 := Preprocess("fuzz.hlsl", src, &opts)
		if syntax.ToText(r.Tokens) != syntax.ToText(r2.Tokens) {
			t.Fatal("not deterministic")
		}
	})
}
