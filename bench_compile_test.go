package oneshader

import "testing"

// BenchmarkCompileSeeds compiles the representative shaders for every target: the end-to-end cost a
// build step pays per shader.
func BenchmarkCompileSeeds(b *testing.B) {
	srcs := make([][]byte, 0, len(fuzzCompileSeeds))
	for _, s := range fuzzCompileSeeds[3:] {
		srcs = append(srcs, []byte(s))
	}
	opts := []Option{WithTargets(TargetSPIRV, TargetMSL, TargetWGSL, TargetDXIL)}
	for _, s := range srcs {
		if res, _ := Compile(s, opts...); res == nil || !res.Success() {
			b.Fatal("seed shader does not compile")
		}
	}
	b.ReportAllocs()
	for b.Loop() {
		for _, s := range srcs {
			Compile(s, opts...)
		}
	}
}
