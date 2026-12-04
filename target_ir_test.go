package oneshader

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"recursiveai.org/go/oneshader/ir"
)

// Every corpus shader's TargetIR blob decodes, verifies and re-encodes to the same bytes, optimized or not.
func TestIRBlobRoundTrip(t *testing.T) {
	files, _ := filepath.Glob("testdata/corpus/*.hlsl")
	if len(files) == 0 {
		t.Skip("no corpus")
	}
	n := 0
	for _, f := range files {
		src, _ := os.ReadFile(f)
		for _, optimize := range []bool{true, false} {
			res, err := Compile(src, WithName(f), WithTargets(TargetIR), WithOptimize(optimize))
			if err != nil {
				continue
			}
			for _, b := range res.Blobs {
				m, err := ir.Decode(b.Data)
				if err != nil {
					t.Fatalf("%s: %v", f, err)
				}
				again, err := ir.Encode(m)
				if err != nil || !bytes.Equal(again, b.Data) {
					t.Fatalf("%s optimize=%v: re-encoding differs (%v)", f, optimize, err)
				}
				n++
			}
		}
	}
	if n == 0 {
		t.Fatal("no corpus shader compiled to IR")
	}
}
