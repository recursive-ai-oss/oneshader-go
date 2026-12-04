package preprocess

import (
	"os"
	"testing"
)

func ppBenchSource(tb testing.TB) []byte {
	tb.Helper()
	src, err := os.ReadFile("../testdata/corpus/loop_exits.hlsl")
	if err != nil {
		tb.Fatal(err)
	}
	return src
}
