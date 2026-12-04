package opt_test

import (
	"errors"
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/ir/opt"
)

// A module the optimizer cannot take gives no module back, only the error; the caller keeps its own.
func TestOptimizeReturnsNilOnError(t *testing.T) {
	m := ir.NewModule()
	f := m.AddFunc("f", m.Types.Void)
	b := ir.NewBuilder(m)
	b.SetFunc(f)
	b.SetBlock(f.NewBlock("entry"))
	b.Bin(ir.OpAdd, m.Int(1), m.Int(2)) // no terminator: not a valid module
	out, _, err := opt.Optimize(m, opt.Options{})
	if err == nil || !errors.Is(err, opt.ErrInvalidInput) {
		t.Fatalf("err = %v, want ErrInvalidInput", err)
	}
	if out != nil {
		t.Fatal("Optimize returned a module together with an error")
	}
}
