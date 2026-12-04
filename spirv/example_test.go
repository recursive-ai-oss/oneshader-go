package spirv_test

import (
	"encoding/binary"
	"fmt"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/spirv"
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
	bin, err := spirv.Emit(m, spirv.Options{})
	if err != nil {
		panic(err)
	}
	fmt.Printf("magic %#x version %#x\n", binary.LittleEndian.Uint32(bin), binary.LittleEndian.Uint32(bin[4:]))
	// Output:
	// magic 0x7230203 version 0x10500
}

func ExampleFindImageFormat() {
	f, _ := spirv.FindImageFormat("rgba8")
	fmt.Println(f.Value, string(f.Class), f.Core)
	f, _ = spirv.FindImageFormat("rg16ui")
	fmt.Println(f.Value, string(f.Class), f.Core)
	_, ok := spirv.FindImageFormat("bogus")
	fmt.Println(ok)
	// Output:
	// 4 f true
	// 36 u false
	// false
}
