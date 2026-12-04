package opt

import "recursiveai.org/go/oneshader/ir"

// PassNames lists the passes RunPass knows, for benchmarks.
var PassNames = []string{"inline", "simplifycfg", "sroa", "mem2reg", "combine", "cse", "dce"}

// RunPass runs one pass once over every function of m.
func RunPass(name string, m *ir.Module) {
	if name == "inline" {
		inlineModule(m, Options{}.withDefaults())
		return
	}
	for _, f := range m.Funcs {
		switch name {
		case "simplifycfg":
			simplifyCFG(m, f)
		case "sroa":
			sroa(m, f)
		case "mem2reg":
			mem2reg(m, f)
		case "combine":
			combine(m, f)
		case "cse":
			cse(m, f)
		case "dce":
			dce(f)
		}
	}
}
