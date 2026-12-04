package core

import "testing"

func TestBagDropsIdenticalRepeatedError(t *testing.T) {
	b := NewBag(0)
	d := Diagnostic{Severity: Error, Code: "OSH0200", Message: "expected ';'", Span: Span{File: "a.hlsl", Line: 3, Column: 4}}
	for i := 0; i < 50; i++ {
		b.Add(d)
	}
	if len(b.Items) != 1 || b.Full() || b.Errors() != 1 {
		t.Fatalf("items=%d full=%v errors=%d", len(b.Items), b.Full(), b.Errors())
	}
	d.Span.Line = 4
	b.Add(d)
	if len(b.Items) != 2 {
		t.Fatalf("a different place must be kept: %d items", len(b.Items))
	}
}

func TestLimitsNegativeIncludeDepth(t *testing.T) {
	if got := (Limits{MaxIncludeDepth: -1}).WithDefaults().MaxIncludeDepth; got != 0 {
		t.Fatalf("negative depth gives %d, want 0 (no includes)", got)
	}
	if got := (Limits{}).WithDefaults().MaxIncludeDepth; got != DefaultMaxIncludeDepth {
		t.Fatalf("zero depth gives %d", got)
	}
}
