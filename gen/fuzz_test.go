package gen_test

import (
	"go/parser"
	"go/token"
	"testing"

	"recursiveai.org/go/oneshader"
	"recursiveai.org/go/oneshader/gen"
)

// FuzzFiles feeds the generator arbitrary shader source and arbitrary names. Whatever it accepts must be
// Go source that parses; whatever it refuses must be refused with an error, never a panic.
func FuzzFiles(f *testing.F) {
	f.Add([]byte(testShader), "p", "", "", "test.hlsl", uint8(0), false)
	f.Add([]byte(testShader), "p", "ui-rect", "my stem", "dir/ui-rect.hlsl", uint8(1), true)
	f.Add([]byte("cbuffer C { float4 a; }; [shader(\"compute\")][numthreads(1,1,1)] void CS(){}"), "q", "_9x", "é", "", uint8(2), false)
	f.Fuzz(func(t *testing.T, src []byte, pkg, class, stem, name string, checks uint8, unexp bool) {
		if len(src) > 1<<14 {
			return
		}
		res, err := oneshader.Compile(src, oneshader.WithName(name), oneshader.WithTargets(oneshader.TargetSPIRV, oneshader.TargetWGSL))
		if err != nil || res == nil {
			return
		}
		files, err := gen.Files(res, gen.Options{Package: pkg, Class: class, Stem: stem, Unexported: unexp, LayoutChecks: gen.LayoutChecks(checks % 3)})
		if err != nil {
			return
		}
		fset := token.NewFileSet()
		for _, fl := range files {
			if len(fl.Name) > 3 && fl.Name[len(fl.Name)-3:] == ".go" {
				if _, err := parser.ParseFile(fset, fl.Name, fl.Data, 0); err != nil {
					t.Fatalf("%s does not parse: %v", fl.Name, err)
				}
			}
		}
	})
}
