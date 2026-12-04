package ir_test

import (
	"fmt"

	"recursiveai.org/go/oneshader/ir"
)

// Build a small function with the Builder, verify it and print it. The text form is what tests compare.
func Example() {
	m := ir.NewModule()
	ts := m.Types
	f := m.AddFunc("madd", ts.F32, &ir.Param{Name: "a", Ty: ts.F32}, &ir.Param{Name: "b", Ty: ts.F32})
	b := ir.NewBuilder(m)
	b.SetFunc(f)
	b.SetBlock(f.NewBlock("entry"))
	p := b.Bin(ir.OpMul, f.Params[0], f.Params[1])
	b.Ret(b.Bin(ir.OpAdd, p, m.Float(1)))
	if err := b.Err(); err != nil {
		panic(err)
	}
	if err := ir.Verify(m); err != nil {
		panic(err)
	}
	fmt.Print(ir.Print(m))
	// Output:
	// ; oneshader ir 1
	// func @madd(%a0: f32, %a1: f32) -> f32 {
	// bb0: ; entry
	//   %0 = mul %a0, %a1 : f32
	//   %1 = add %0, 0x3f800000:f32 : f32
	//   ret %1
	// }
}

// Verify reports every problem with its function, block and instruction.
func ExampleVerify() {
	m := ir.NewModule()
	f := m.AddFunc("f", m.Types.Void)
	b := ir.NewBuilder(m)
	b.SetFunc(f)
	b.SetBlock(f.NewBlock("entry"))
	b.Bin(ir.OpAdd, m.Int(1), m.Int(2)) // no terminator
	fmt.Println(ir.Verify(m))
	// Output:
	// @f bb0 #0: block does not end in a terminator
}

// Parse reads the text form back.
func ExampleParse() {
	m, err := ir.Parse([]byte("func @f() -> void {\nbb0:\n  ret\n}\n"))
	if err != nil {
		panic(err)
	}
	fmt.Println(len(m.Funcs), ir.Verify(m))
	// Output:
	// 1 <nil>
}

// A module survives the binary form unchanged.
func ExampleEncode() {
	m := ir.NewModule()
	f := m.AddFunc("main", m.Types.Void)
	b := ir.NewBuilder(m)
	b.SetFunc(f)
	b.SetBlock(f.NewBlock("entry"))
	b.Ret(nil)
	m.AddEntry("main", ir.StageCompute, f)

	data, err := ir.Encode(m)
	if err != nil {
		panic(err)
	}
	back, err := ir.Decode(data)
	if err != nil {
		panic(err)
	}
	fmt.Println(ir.Print(back) == ir.Print(m))
	// Output: true
}
