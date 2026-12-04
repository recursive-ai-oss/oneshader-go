package oneshader

import (
	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/dxil"
	"recursiveai.org/go/oneshader/internal/lower"
)

// dxilMinShaderModel is the lowest shader model 6 minor version to emit; tests raise it to run every shader
// through the shader model 6.6 handle path.
var dxilMinShaderModel int

// emitDXIL writes one DXIL container per entry point and records the register each resource got.
// Resources keep their Vulkan set and binding as the register space and register (DXC's -fvk-*-shift
// defaults reversed), the push-constant block is a constant buffer in register space 0xFFFFFFE0, and every
// storage buffer is a raw (byte-address) buffer, so the byte layout equals the SPIR-V one.
func emitDXIL(res *Result, c *config, bag *diag.Bag, lr *lower.Result) {
	if len(lr.Module.Entries) == 0 {
		return // a library of functions: nothing to emit, as for the other targets
	}
	entries, err := dxil.EmitAll(lr.Module, dxil.Options{Enable16: c.enable16, ShaderModel: dxilMinShaderModel})
	if err != nil {
		me, ok := err.(*dxil.Error)
		if !ok {
			bag.Add(Diagnostic{Severity: SeverityError, Code: diag.CodeInternal, Message: err.Error(), Span: Span{File: c.name, Line: 1, Column: 1}})
			return
		}
		list := me.All
		if len(list) == 0 {
			list = []*dxil.Error{me}
		}
		for _, x := range list {
			d := Diagnostic{Severity: SeverityError, Code: diag.Code(x.Code), Message: x.Msg, Span: Span{File: c.name, Line: 1, Column: 1}}
			if x.Func != "" {
				d.Message = "in " + x.Func + ": " + x.Msg
			}
			if x.Pos.Line != 0 {
				d.Span = Span{File: x.Pos.File, Line: x.Pos.Line, Column: x.Pos.Col}
			}
			bag.Add(d)
		}
		return
	}
	for _, e := range entries {
		res.Blobs = append(res.Blobs, Blob{Entry: e.Name, Stage: stageOf(e.Stage), Target: TargetDXIL, Data: e.Data})
	}
	if res.Reflection != nil {
		addDXILSlots(res.Reflection, lr, entries)
	}
}

// addDXILSlots records the register space and register of each resource and the push block. An entry point
// that does not use a resource leaves the slot at the register it would get, which the other entries share.
func addDXILSlots(r *Reflection, lr *lower.Result, entries []dxil.Entry) {
	at := map[string]dxil.Binding{}
	for _, e := range entries {
		for _, b := range e.Bindings {
			at[b.Name] = b
		}
	}
	for i := range r.Resources {
		for _, res := range lr.Resources {
			if res.Name != r.Resources[i].Name {
				continue
			}
			if b, ok := at[res.Global.Name]; ok {
				r.Resources[i].Slots = setSlot(r.Resources[i].Slots, r.Targets, Slot{Target: TargetDXIL, Set: b.Space, Binding: b.Register})
			}
			if res.Counter != nil {
				// The hidden counter of an append/consume buffer is a second raw buffer of its own.
				if b, ok := at[res.Counter.Name]; ok {
					r.Resources[i].CounterSlots = setSlot(r.Resources[i].CounterSlots, r.Targets, Slot{Target: TargetDXIL, Set: b.Space, Binding: b.Register})
				}
			}
			break
		}
	}
	// A descriptor heap is one unbounded range for each resource type read from it, each in a register space of its
	// own, aliasing the same descriptors; its slots list those ranges in the order the types were first used.
	for _, h := range lr.Heaps {
		for i := range r.Resources {
			if r.Resources[i].Name != h.Name {
				continue
			}
			for _, g := range h.Globals {
				if b, ok := at[g.Name]; ok {
					r.Resources[i].Slots = append(r.Resources[i].Slots, Slot{Target: TargetDXIL, Set: b.Space, Binding: b.Register})
				}
			}
			break
		}
	}
	if lr.Push != nil && len(r.PushConstants) > 0 {
		if b, ok := at[lr.Push.Global.Name]; ok {
			r.PushConstants[0].Slots = setSlot(r.PushConstants[0].Slots, r.Targets, Slot{Target: TargetDXIL, Set: b.Space, Binding: b.Register})
		}
	}
}
