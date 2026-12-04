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
	wantSPIRV, wantWGSL, wantIR := wantsTarget(c, TargetSPIRV), wantsTarget(c, TargetWGSL), wantsTarget(c, TargetIR)
	if !wantSPIRV && !wantWGSL && !wantIR {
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
	mod := optimizeModule(lr.Module, c, bag)
	var irBlob []byte
	if wantIR {
		var err error
		if irBlob, err = ir.Encode(mod); err != nil {
			bag.Add(Diagnostic{Severity: SeverityError, Code: core.SemInternal, Message: "internal error: " + err.Error(),
				Span: Span{File: c.name, Line: 1, Column: 1}})
			return
		}
	}
	ver := spirv.V15
	for _, e := range mod.Entries {
		st := StageCompute
		switch e.Stage {
		case ir.StageVertex:
			st = StageVertex
		case ir.StageFragment:
			st = StagePixel
		}
		if wantIR {
			// The IR blob holds the whole module; Entry names the entry point to run.
			res.Blobs = append(res.Blobs, Blob{Entry: e.Name, Stage: st, Target: TargetIR, Data: irBlob})
		}
		if wantSPIRV {
			data, err := spirv.Emit(mod, spirv.Options{Version: ver, EntryPoint: e.Name})
			if err != nil {
				bag.Add(Diagnostic{Severity: SeverityError, Code: core.SemInternal, Message: "internal error: " + err.Error(),
					Span: Span{File: c.name, Line: 1, Column: 1}})
				return
			}
			res.Blobs = append(res.Blobs, Blob{Entry: e.Name, Stage: st, Target: TargetSPIRV, Data: data})
		}
		if wantWGSL {
			emitWGSL(res, c, bag, mod, e.Name, st)
		}
	}
}
