package dxil_test

import (
	"fmt"

	"recursiveai.org/go/oneshader/dxil"
	"recursiveai.org/go/oneshader/ir"
)

// Emit a compute shader as a DXIL container and read back the register the storage buffer got.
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
	res, err := dxil.Emit(m, dxil.Options{})
	if err != nil {
		fmt.Println(err)
		return
	}
	e := res.Entries[0]
	fmt.Println(e.Name, e.Stage, string(e.Data[:4]))
	fmt.Println(e.Bindings[0].Name, e.Bindings[0].Space, e.Bindings[0].Register)
	// Output:
	// main compute DXBC
	// out 0 0
}
