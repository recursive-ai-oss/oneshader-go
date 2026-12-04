package ir_test

import (
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/spirv"
)

func TestFuzzBaseIsValid(t *testing.T) {
	m := fuzzBase(t)
	if err := ir.Verify(m); err != nil {
		t.Fatalf("%v\n%s", err, ir.Print(m))
	}
	if _, err := spirv.Emit(m, spirv.Options{}); err != nil {
		t.Fatal(err)
	}
}
