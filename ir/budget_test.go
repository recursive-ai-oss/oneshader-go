package ir_test

import (
	"errors"
	"testing"

	"recursiveai.org/go/oneshader/ir"
)

// irBudgetFunc returns a builder positioned in a fresh function of m.
func irBudgetFunc(m *ir.Module, name string) *ir.Builder {
	f := m.AddFunc(name, m.Types.Void)
	b := ir.NewBuilder(m)
	b.SetFunc(f)
	b.SetBlock(f.NewBlock("entry"))
	return b
}

func TestBuilderBudgetIsPerBuilderUnlessShared(t *testing.T) {
	m := ir.NewModule()
	a, b := irBudgetFunc(m, "a"), irBudgetFunc(m, "b")
	if _, limited := a.Budget(); limited {
		t.Fatal("a new builder has a limit")
	}
	a.SetBudget(2)
	for i := 0; i < 3; i++ {
		b.Bin(ir.OpAdd, m.Int(1), m.Int(2)) // b is unlimited
	}
	if b.Err() != nil {
		t.Fatalf("an unlimited builder failed: %v", b.Err())
	}
	a.Bin(ir.OpAdd, m.Int(1), m.Int(2))
	a.Bin(ir.OpAdd, m.Int(1), m.Int(2))
	if a.Err() != nil {
		t.Fatalf("two instructions within a budget of two failed: %v", a.Err())
	}
	if left, _ := a.Budget(); left != 0 {
		t.Errorf("%d left, want 0", left)
	}
	a.Bin(ir.OpAdd, m.Int(1), m.Int(2))
	if !errors.Is(a.Err(), ir.ErrBudget) {
		t.Fatalf("the third instruction gave %v, want ErrBudget", a.Err())
	}

	// Builders that share a budget spend it together.
	c, d := irBudgetFunc(m, "c"), irBudgetFunc(m, "d")
	c.SetBudget(3)
	d.ShareBudget(c)
	c.Bin(ir.OpAdd, m.Int(1), m.Int(2))
	d.Bin(ir.OpAdd, m.Int(1), m.Int(2))
	if left, limited := c.Budget(); !limited || left != 1 {
		t.Errorf("shared budget has %d left (limited %v), want 1", left, limited)
	}
	d.Bin(ir.OpAdd, m.Int(1), m.Int(2))
	c.Bin(ir.OpAdd, m.Int(1), m.Int(2))
	if !errors.Is(c.Err(), ir.ErrBudget) || d.Err() != nil {
		t.Errorf("c: %v, d: %v; only the builder that went past the budget should fail", c.Err(), d.Err())
	}
}

func TestTypedErrorsMatchTheirSentinels(t *testing.T) {
	if _, err := ir.Decode([]byte("not a module")); !errors.Is(err, ir.ErrFormat) {
		t.Errorf("Decode of garbage: %v is not ErrFormat", err)
	}
	var de *ir.DecodeError
	if _, err := ir.Decode([]byte("OSIR")); !errors.As(err, &de) {
		t.Errorf("Decode of a short header: %v is not a *DecodeError", err)
	}
	var pe *ir.ParseError
	if _, err := ir.Parse([]byte("func @f(")); !errors.As(err, &pe) || pe.Line < 1 {
		t.Errorf("Parse of broken text: %v is not a positioned *ParseError", err)
	}
	m := ir.NewModule()
	b := irBudgetFunc(m, "f")
	b.Bin(ir.OpAdd, m.Int(1), m.Int(2)) // no terminator
	var ve *ir.VerifyError
	if err := ir.Verify(m); !errors.As(err, &ve) || len(ve.Errors) == 0 {
		t.Errorf("Verify of an unterminated block: %v is not a *VerifyError with problems", err)
	}
}
