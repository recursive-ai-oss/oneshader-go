package oneshader

import (
	"recursiveai.org/go/oneshader/internal/core"
	"recursiveai.org/go/oneshader/internal/lower"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/spirv"
)

// Blob is the compiled code of one entry point for one target.
type Blob struct {
	Entry  string
	Stage  Stage
	Target Target
	Data   []byte
}

func wantsTarget(c *config, t Target) bool {
	for _, x := range c.targets {
		if x == t {
			return true
		}
	}
	return false
}

// generate lowers the checked source to IR and emits the selected targets.
func generate(res *Result, c *config, bag *core.Bag) {
	if !wantsTarget(c, TargetSPIRV) && !wantsTarget(c, TargetWGSL) {
		return
	}
	lr, err := lower.Lower(res.info, lower.Options{Enable16BitTypes: c.enable16, MatrixPacking: c.packing}, bag)
	if err != nil {
		return
	}
	if err := ir.Verify(lr.Module); err != nil {
		bag.Add(Diagnostic{Severity: SeverityError, Code: core.SemInternal, Message: "internal error: the IR did not verify: " + err.Error(),
			Span: Span{File: c.name, Line: 1, Column: 1}})
		return
	}
	res.Reflection = deriveReflection(c.name, c, lr)
	ver := spirv.V15
	for _, e := range lr.Module.Entries {
		st := StageCompute
		switch e.Stage {
		case ir.StageVertex:
			st = StageVertex
		case ir.StageFragment:
			st = StagePixel
		}
		if wantsTarget(c, TargetSPIRV) {
			data, err := spirv.Emit(lr.Module, spirv.Options{Version: ver, EntryPoint: e.Name})
			if err != nil {
				bag.Add(Diagnostic{Severity: SeverityError, Code: core.SemInternal, Message: "internal error: " + err.Error(),
					Span: Span{File: c.name, Line: 1, Column: 1}})
				return
			}
			res.Blobs = append(res.Blobs, Blob{Entry: e.Name, Stage: st, Target: TargetSPIRV, Data: data})
		}
		if wantsTarget(c, TargetWGSL) {
			emitWGSL(res, c, bag, lr.Module, e.Name, st)
		}
	}
}
