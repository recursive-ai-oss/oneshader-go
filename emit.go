package oneshader

import (
	"math"
	"strconv"

	"recursiveai.org/go/oneshader/internal/core"
	"recursiveai.org/go/oneshader/internal/lower"
	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/ir/opt"
	"recursiveai.org/go/oneshader/layout"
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
	over, ok := specOverrides(res, c, bag)
	if !ok {
		return
	}
	lopts := lower.Options{Enable16BitTypes: c.enable16, MatrixPacking: c.packing, SpecOverrides: over,
		ResourceHeap: heapArg(c.resHeap), SamplerHeap: heapArg(c.sampHeap)}
	lr, err := lower.Lower(res.info, lopts, bag)
	if err != nil {
		return
	}
	if err := ir.Verify(lr.Module); err != nil {
		bag.Add(Diagnostic{Severity: SeverityError, Code: core.SemInternal, Message: "internal error: the IR did not verify: " + err.Error(),
			Span: Span{File: c.name, Line: 1, Column: 1}})
		return
	}
	// Reflection is read before the optimizer runs: a resource the optimizer removes is still part of the
	// shader's interface.
	res.Reflection = deriveReflection(c.name, c, lr)
	if !c.noOptimize {
		// The optimizer works in place so reflection keeps its references into the module. If it ever fails the
		// module is unusable, so lower again and go on without it.
		if _, err := opt.Run(lr.Module, opt.Options{}); err != nil {
			bag.Add(Diagnostic{Severity: SeverityWarning, Code: core.OptimizerFallback,
				Message: "the optimizer failed (" + err.Error() + "); the unoptimized shader was emitted",
				Span:    Span{File: c.name, Line: 1, Column: 1}})
			scratch := core.NewBag(0)
			lr, err = lower.Lower(res.info, lopts, scratch)
			if err != nil {
				return
			}
		}
	}
	mod := lr.Module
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
			data, err := spirv.Emit(mod, spirv.Options{Version: ver, EntryPoint: e.Name, DebugNames: c.keepNames()})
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

func heapArg(h *HeapBinding) *[2]int {
	if h == nil {
		return nil
	}
	return &[2]int{h.Binding, h.Set}
}

// specOverrides checks the requested specialization constant values against the types of the constants the
// file declares. Unknown names are a warning, bad values an error.
func specOverrides(res *Result, c *config, bag *core.Bag) (map[string]float64, bool) {
	if len(c.specs) == 0 {
		return nil, true
	}
	kinds := map[string]layout.ScalarKind{}
	for _, v := range res.info.Globals {
		if v.Kind != sema.VarSpecConst {
			continue
		}
		if st, ok := v.Type.(*layout.ScalarType); ok {
			kinds[v.Name] = st.ScalarKind()
		}
	}
	out := map[string]float64{}
	ok := true
	at := Span{File: c.name, Line: 1, Column: 1}
	for _, o := range c.specs {
		k, known := kinds[o.name]
		if !known {
			bag.Add(Diagnostic{Severity: SeverityWarning, Code: core.SemBadSpecConstant, Span: at,
				Message: "no specialization constant named '" + o.name + "'; names are case-sensitive, so the override is ignored"})
			continue
		}
		v := o.value
		whole := v == math.Trunc(v) && !math.IsInf(v, 0)
		var good bool
		switch k {
		case layout.Bool:
			good = v == 0 || v == 1
		case layout.Int:
			good = whole && v >= math.MinInt32 && v <= math.MaxInt32
		case layout.UInt:
			good = whole && v >= 0 && v <= math.MaxUint32
		default:
			good = !math.IsNaN(v) && math.Abs(v) <= math.MaxFloat32
		}
		if !good {
			bag.Add(Diagnostic{Severity: SeverityError, Code: core.SemBadSpecConstant, Span: at,
				Message: "the value " + strconv.FormatFloat(v, 'g', -1, 64) + " does not fit the specialization constant '" + o.name + "'; use a value of its type"})
			ok = false
			continue
		}
		out[o.name] = v
	}
	return out, ok
}

// Find returns the blob of the entry point with exactly this name for target. Names are case-sensitive.
func (r *Result) Find(entry string, target Target) (Blob, bool) {
	for _, b := range r.Blobs {
		if b.Entry == entry && b.Target == target {
			return b, true
		}
	}
	return Blob{}, false
}
