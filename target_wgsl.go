package oneshader

import (
	"errors"

	"recursiveai.org/go/oneshader/internal/core"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/wgsl"
)

// emitWGSL adds the WGSL module of one entry point to res. A construct WebGPU cannot express is reported
// as OSH5202 errors (one per construct, at its source line) and the entry point gets no blob; the other
// targets are unaffected. It reports whether a module was produced.
func emitWGSL(res *Result, c *config, bag *core.Bag, m *ir.Module, entry string, st Stage) bool {
	out, err := wgsl.Emit(m, wgsl.Options{EntryPoint: entry, DropNames: !c.keepNames()})
	if err != nil {
		var we *wgsl.Error
		if errors.As(err, &we) && len(we.Diagnostics) > 0 {
			for _, d := range we.Diagnostics {
				if d.Span.File == "" {
					d.Span.File = c.name
				}
				bag.Add(d)
			}
			return false
		}
		bag.Add(Diagnostic{Severity: SeverityError, Code: core.SemInternal, Message: "internal error: " + err.Error(),
			Span: Span{File: c.name, Line: 1, Column: 1}})
		return false
	}
	for _, d := range out.Warnings {
		if d.Span.File == "" {
			d.Span.File = c.name
		}
		bag.Add(d)
	}
	res.Blobs = append(res.Blobs, Blob{Entry: entry, Stage: st, Target: TargetWGSL, Data: out.Text})
	return true
}
