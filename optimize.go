package oneshader

import (
	"recursiveai.org/go/oneshader/internal/core"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/ir/opt"
)

// optimizeModule runs the optimizer on a copy of m. A failing pass is not fatal: the unoptimized module
// is used and the warning OSH6001 says so.
func optimizeModule(m *ir.Module, c *config, bag *core.Bag) *ir.Module {
	var lv opt.Level
	switch c.optLevel {
	case OptOff:
		return m
	case OptBasic:
		lv = opt.Basic
	}
	out, _, err := opt.Optimize(m, opt.Options{Level: lv})
	if err != nil {
		bag.Add(Diagnostic{Severity: SeverityWarning, Code: core.OptimizerFallback,
			Message: "the optimizer failed (" + err.Error() + "); the unoptimized shader was emitted",
			Span:    Span{File: c.name, Line: 1, Column: 1}})
		return m
	}
	return out
}
