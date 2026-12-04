package oneshader

import (
	"path"
	"sort"
	"strings"

	"recursiveai.org/go/oneshader/internal/core"
	"recursiveai.org/go/oneshader/internal/lower"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/msl"
)

// DebugInfo is how much source position information the generated code carries.
type DebugInfo uint8

// Debug information levels. The zero value is none, and then the output is byte for byte what it
// is without the option.
const (
	// DebugNone adds nothing.
	DebugNone DebugInfo = iota
	// DebugLines adds source positions: #line directives in MSL.
	DebugLines
	// DebugFull adds everything a target can carry; for MSL that is the same as DebugLines.
	DebugFull
)

// WithDebugInfo selects the source position information of generated code; see DebugInfo. The default is
// DebugNone.
func WithDebugInfo(level DebugInfo) Option { return func(c *config) { c.debug = level } }

// WithDebugSourceRoot sets the folder file names in debug information are made relative to, written with
// '/' separators. A path under no root becomes its file name; with no root a relative path keeps its
// spelling and an absolute path becomes its file name, so no machine path reaches generated code.
func WithDebugSourceRoot(dir string) Option { return func(c *config) { c.debugRoot = dir } }

// MSLFunctionName returns the MSL function the entry point with the HLSL name gets: the name itself, or
// with a "0" appended when it is an MSL or C++ reserved word (main becomes main0).
func MSLFunctionName(entry string) string { return msl.EntryFunctionName(entry) }

// debugFileName maps a source file name to the one debug information shows.
func (c *config) debugFileName(name string) string {
	name = strings.ReplaceAll(name, "\\", "/")
	if root := strings.TrimRight(strings.ReplaceAll(c.debugRoot, "\\", "/"), "/"); root != "" {
		if strings.HasPrefix(name, root+"/") {
			return name[len(root)+1:]
		}
		return path.Base(name)
	}
	if path.IsAbs(name) || (len(name) > 1 && name[1] == ':') {
		return path.Base(name)
	}
	return name
}

// emitMSL writes the MSL blobs and records the Metal slots in the reflection.
func emitMSL(res *Result, c *config, bag *core.Bag, lr *lower.Result) {
	opt := msl.Options{StripNames: c.dropNames, DebugLines: c.debug != DebugNone}
	if opt.DebugLines {
		opt.FileName = c.debugFileName
	}
	out, err := msl.Emit(lr.Module, opt)
	if err != nil {
		me, ok := err.(*msl.Error)
		if !ok {
			bag.Add(Diagnostic{Severity: SeverityError, Code: core.SemInternal, Message: err.Error(), Span: Span{File: c.name, Line: 1, Column: 1}})
			return
		}
		list := me.All
		if len(list) == 0 {
			list = []*msl.Error{me}
		}
		for _, x := range list {
			d := Diagnostic{Severity: SeverityError, Code: x.Code, Message: x.Msg, Span: Span{File: c.name, Line: 1, Column: 1}}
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
	for _, e := range out.Entries {
		res.Blobs = append(res.Blobs, Blob{Entry: e.Name, Stage: stageOf(entryStage(lr.Module, e.Name)), Target: TargetMSL, Data: e.Source})
	}
	if res.Reflection != nil {
		addMSLSlots(res.Reflection, lr, out)
	}
}

func entryStage(m *ir.Module, name string) ir.Stage {
	for _, e := range m.Entries {
		if e.Name == name {
			return e.Stage
		}
	}
	return ir.StageCompute
}

// setSlot puts s in the slot list at its target's place, keeping the order of the selected targets.
func setSlot(slots []Slot, order []Target, s Slot) []Slot {
	for i := range slots {
		if slots[i].Target == s.Target {
			slots[i] = s
			return slots
		}
	}
	slots = append(slots, s)
	sort.SliceStable(slots, func(a, b int) bool { return targetRank(order, slots[a].Target) < targetRank(order, slots[b].Target) })
	return slots
}

func targetRank(order []Target, t Target) int {
	for i, o := range order {
		if o == t {
			return i
		}
	}
	return len(order)
}

// addMSLSlots records where Metal binds each resource, push block and specialization constant.
func addMSLSlots(r *Reflection, lr *lower.Result, out *msl.Result) {
	for i := range r.Resources {
		res := lr.Resources[i]
		if s := out.SlotOf(res.Global); s != nil {
			r.Resources[i].Slots = setSlot(r.Resources[i].Slots, r.Targets, Slot{Target: TargetMSL, Binding: uint32(s.Index)})
		}
		if res.Counter != nil {
			if s := out.SlotOf(res.Counter); s != nil {
				r.Resources[i].CounterSlots = setSlot(r.Resources[i].CounterSlots, r.Targets, Slot{Target: TargetMSL, Binding: uint32(s.Index)})
			}
		}
	}
	if lr.Push != nil && len(r.PushConstants) > 0 {
		if s := out.SlotOf(lr.Push.Global); s != nil {
			r.PushConstants[0].Slots = setSlot(r.PushConstants[0].Slots, r.Targets, Slot{Target: TargetMSL, Binding: uint32(s.Index)})
		}
	}
	for i, k := range out.Constants {
		if i < len(r.SpecConstants) {
			for j := range r.SpecConstants[i].Slots {
				if r.SpecConstants[i].Slots[j].Target == TargetMSL {
					r.SpecConstants[i].Slots[j] = SpecSlot{Target: TargetMSL, Index: k.Index, Name: k.Name}
				}
			}
		}
	}
}
