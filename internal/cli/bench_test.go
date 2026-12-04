package cli

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

// BenchmarkGenerate64Variants is a whole "oneshader gen" of one shader with six flag axes: 64 compiles of two entry
// points, the Go source, the layout test, the reflection documents and 128 blobs, written to a directory.
func BenchmarkGenerate64Variants(b *testing.B) {
	wd, _ := os.Getwd()
	if err := os.Chdir(filepath.Join("..", "..", "testdata", "variants")); err != nil {
		b.Fatal(err)
	}
	defer os.Chdir(wd)
	args := []string{"gen", "-pkg", "material", "-targets", "spirv,wgsl", "-axes", "NORMAL_MAP;WAVE;TINT;LIT;FOG;ALPHA_TEST", "-o", "", "material.hlsl"}
	b.ReportAllocs()
	for b.Loop() {
		out := b.TempDir()
		args[8] = out
		var stderr bytes.Buffer
		if code := Run(args, Env{Stderr: &stderr}); code != 0 {
			b.Fatalf("exit %d: %s", code, stderr.String())
		}
		if files, _ := os.ReadDir(out); len(files) < 64*2*2 {
			b.Fatalf("%d files written", len(files))
		}
	}
}
