package opt_test

import (
	"fmt"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/ir/opt"
)

// Run optimizes in place and reports what it did. Here 2+3 folds to a constant and the dead add disappears.
func ExampleRun() {
	m := ir.NewModule()
	ts := m.Types
	f := m.AddFunc("main", ts.Void)
	b := ir.NewBuilder(m)
	b.SetFunc(f)
	b.SetBlock(f.NewBlock("entry"))
	sum := b.Bin(ir.OpAdd, m.Int(2), m.Int(3))
	b.Bin(ir.OpMul, sum, m.Int(7)) // unused
	b.Ret(nil)
	m.AddEntry("main", ir.StageCompute, f)
	if err := b.Err(); err != nil {
		fmt.Println(err)
		return
	}
	st, err := opt.Run(m, opt.Options{})
	fmt.Println(err, st.InstsBefore, st.InstsAfter)
	// Output: <nil> 3 1
}
