package msl_test

import (
	"fmt"
	"strings"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/msl"
)

// Emit a compute shader that writes 1.0 to the first element of a storage buffer, and read back the Metal
// function name and the buffer index the host binds.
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
	res, err := msl.Emit(m, msl.Options{})
	if err != nil {
		fmt.Println(err)
		return
	}
	e := res.Entries[0]
	fmt.Println(e.Name, "->", e.Function, e.Stage)
	fmt.Println(strings.Contains(string(e.Source), "kernel void main0("))
	fmt.Println(res.Slots[0].Global.Name, res.Slots[0].Kind, res.Slots[0].Index)
	// Output:
	// main -> main0 compute
	// true
	// out buffer 0
}
