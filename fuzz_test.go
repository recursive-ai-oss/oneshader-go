package oneshader

import (
	"errors"
	"testing"
	"testing/fstest"
)

func FuzzCompile(f *testing.F) {
	for _, s := range []string{
		"#include \"h.h\"\nfloat4 main(float4 p : POSITION) : SV_Position { return p * K; }\n",
		"#define M(x) x x\nM(M(M(M(1))))\n",
		"struct S { float a; ",
	} {
		f.Add([]byte(s))
	}
	fsys := fstest.MapFS{"h.h": {Data: []byte("#define K 2\n#include \"h.h\"\n")}}
	lim := Limits{MaxIncludeDepth: 4, MaxExpansionSteps: 20000, MaxOutputTokens: 20000, MaxMacroNesting: 8, MaxNesting: 16, MaxErrors: 10}
	f.Fuzz(func(t *testing.T, src []byte) {
		res, err := Compile(src, WithIncludeFS(fsys), WithLimits(lim))
		if res == nil {
			t.Fatal("nil result")
		}
		var de *DiagnosticsError
		if err != nil && !errors.As(err, &de) {
			t.Fatalf("unexpected error type %T", err)
		}
		if (err == nil) != res.Success() {
			t.Fatal("error and Success disagree")
		}
	})
}
