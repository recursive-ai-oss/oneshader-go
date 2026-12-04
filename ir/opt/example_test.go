package opt_test

import (
	"fmt"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/ir/opt"
)

// Optimize works on a copy; the original module stays as it was. Here a helper is inlined into the entry
// point and its constant arithmetic is folded away.
func ExampleOptimize() {
	m := ir.NewModule()
	ts := m.Types
	twice := m.AddFunc("twice", ts.I32, &ir.Param{Name: "x", Ty: ts.I32})
	b := ir.NewBuilder(m)
	b.SetFunc(twice)
	b.SetBlock(twice.NewBlock("entry"))
	b.Ret(b.Bin(ir.OpAdd, twice.Params[0], twice.Params[0]))

	main := m.AddFunc("main", ts.Void)
	b.SetFunc(main)
	b.SetBlock(main.NewBlock("entry"))
	b.Call(twice, m.Int(21))
	b.Ret(nil)
	m.AddEntry("main", ir.StageCompute, main)
	if err := b.Err(); err != nil {
		fmt.Println(err)
		return
	}
	out, st, err := opt.Optimize(m, opt.Options{})
	fmt.Println(err, st.Inlined, len(out.Funcs), len(m.Funcs))
	// Output: <nil> 1 1 2
}
