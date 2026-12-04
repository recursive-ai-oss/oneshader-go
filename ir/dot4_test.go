package ir_test

import (
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/ir"
)

func TestDot4AddPacked(t *testing.T) {
	m := ir.NewModule()
	ts := m.Types
	f := m.AddFunc("f", ts.I32, &ir.Param{Name: "a", Ty: ts.U32}, &ir.Param{Name: "b", Ty: ts.U32})
	b := ir.NewBuilder(m)
	b.SetFunc(f)
	b.SetBlock(f.NewBlock("entry"))
	s := b.Intrinsic(ir.IntrDot4AddI8Packed, f.Params[0], f.Params[1], m.Int(5))
	u := b.Intrinsic(ir.IntrDot4AddU8Packed, f.Params[0], f.Params[1], m.Uint(5))
	if s.Type() != ts.I32 || u.Type() != ts.U32 {
		t.Fatalf("result types %s, %s", s.Type(), u.Type())
	}
	b.Ret(b.Bin(ir.OpAdd, s, b.Bitcast(ts.I32, u)))
	if err := ir.Verify(m); err != nil {
		t.Fatal(err)
	}
	text := ir.Print(m)
	if !strings.Contains(text, "dot4add_i8packed") || !strings.Contains(text, "dot4add_u8packed") {
		t.Fatalf("names missing from dump:\n%s", text)
	}
	m2, err := ir.Parse([]byte(text))
	if err != nil {
		t.Fatal(err)
	}
	if ir.Print(m2) != text {
		t.Fatal("round trip differs")
	}
	// wrong accumulator type is refused
	g := m.AddFunc("g", ts.Void, &ir.Param{Name: "a", Ty: ts.U32})
	b.SetFunc(g)
	b.SetBlock(g.NewBlock("entry"))
	b.Intrinsic(ir.IntrDot4AddI8Packed, g.Params[0], g.Params[0], m.Uint(1))
	b.Ret(nil)
	if err := ir.Verify(m); err == nil {
		t.Fatal("u32 accumulator accepted for the signed form")
	}
}
