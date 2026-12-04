package wgsl_test

import (
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/wgsl"
)

// WGSL rejects a continue that bypasses a declaration the continuing block uses, so a value defined after a
// continue statement and read by the continuing block is kept in a variable declared before the loop.
func TestContinueDoesNotSkipDeclarations(t *testing.T) {
	for _, c := range modCases {
		if c.name != "loop_break_in_switch" {
			continue
		}
		res, err := wgsl.Emit(c.build(newTB(t)), wgsl.Options{})
		if err != nil {
			t.Fatal(err)
		}
		text := string(res.Text)
		body, tail, _ := strings.Cut(text, "continuing {")
		tail, _, _ = strings.Cut(tail, "\n  }\n")
		if !strings.Contains(body, "continue;") || strings.Contains(tail, "let ") {
			t.Fatalf("the continuing block reads a let declared in the body:\n%s", text)
		}
		if !strings.Contains(text, "var v9: i32;") {
			t.Fatalf("the value read by the continuing block is not hoisted:\n%s", text)
		}
		return
	}
	t.Fatal("module loop_break_in_switch not found")
}
