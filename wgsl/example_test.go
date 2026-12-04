package wgsl_test

import (
	"fmt"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/wgsl"
)

// Emit a compute shader that writes 1.0 to the first element of a storage buffer.
func Example() {
	m := ir.NewModule()
	ts := m.Types
	buf := ts.Struct("Buf", []ir.Member{{Name: "data", Type: ts.Array(ts.F32, 0, 4), Offset: 0}}, true, 0)
	g := m.AddGlobal("out", ir.SpaceStorage, buf)
	g.Set, g.Binding = 0, 0
	f := m.AddFunc("main", ts.Void)
	b := ir.NewBuilder(m)
	b.SetFunc(f)
	b.SetBlock(f.NewBlock("entry"))
	b.Store(b.Chain(g, m.Int(0), m.Int(0)), m.Float(1))
	b.Ret(nil)
	m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
	res, err := wgsl.Emit(m, wgsl.Options{})
	if err != nil {
		panic(err)
	}
	fmt.Printf("%s", res.Text)
	// Output:
	// @group(0) @binding(0) var<storage, read_write> out: array<u32>;
	//
	// @compute @workgroup_size(1, 1, 1)
	// fn main() {
	//   out[0] = bitcast<u32>(1.0f);
	//   return;
	// }
}
