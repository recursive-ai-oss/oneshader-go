package oneshader

import (
	"errors"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/wgsl"
)

// emitWGSL adds the WGSL modules of the entry points to res. A construct WebGPU cannot express is reported
// as OSH5202 errors (one per construct, at its source line) and no entry point gets a blob; the other
// targets are unaffected.
func emitWGSL(res *Result, c *config, bag *diag.Bag, m *ir.Module) {
	out, err := wgsl.Emit(m, wgsl.Options{DropNames: c.dropNames})
	if err != nil {
		var we *wgsl.Error
		if errors.As(err, &we) && we.Code == wgsl.CodeUnsupported {
			for _, x := range we.Refusals() {
				d := Diagnostic{Severity: SeverityError, Code: x.Code, Message: x.Msg, Span: Span{File: x.Pos.File, Line: x.Pos.Line, Column: x.Pos.Col}}
				if d.Span.File == "" {
					d.Span.File = c.name
				}
				bag.Add(d)
			}
			return
		}
		bag.Add(Diagnostic{Severity: SeverityError, Code: diag.CodeInternal, Message: "internal error: " + err.Error(),
			Span: Span{File: c.name, Line: 1, Column: 1}})
		return
	}
	for _, d := range out.Warnings {
		if d.Span.File == "" {
			d.Span.File = c.name
		}
		bag.Add(d)
	}
	for _, e := range out.Entries {
		res.Blobs = append(res.Blobs, Blob{Entry: e.Name, Stage: stageOf(e.Stage), Target: TargetWGSL, Data: e.Text})
	}
}
