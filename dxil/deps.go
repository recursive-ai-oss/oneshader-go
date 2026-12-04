package dxil

import "recursiveai.org/go/oneshader/ir"

// depAnalysis finds which input scalars each output scalar depends on. Values flow through
// instructions, phis and memory (a load depends on every store to the same object); a branch condition
// reaches everything stored after it in the blocks it controls.
func (x *fx) depAnalysis() {
	// phase one: not yet needed; the table stays empty (no dependencies recorded).
}

var _ = ir.OpAdd
