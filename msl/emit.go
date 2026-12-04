package msl

import (
	"errors"
	"fmt"
	"strings"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/ir"
)

// Diagnostic codes of this back end.
const (
	// CodeInvalid is a module the verifier rejects or a limit of this back end (output size, nesting).
	CodeInvalid diag.Code = "OSH5101"
	// CodeUnsupported is a construct Metal cannot express.
	CodeUnsupported diag.Code = "OSH5102"
	// CodeResourceLimit is a function that needs more buffers, textures or samplers than Metal allows.
	CodeResourceLimit diag.Code = "OSH5105"
	// CodeInternal is a defect in this back end.
	CodeInternal = diag.CodeInternal
)

// Metal's per-function argument table limits.
const (
	// MaxBuffers is how many buffer arguments (constant, structured, byte-address, push constants and
	// argument buffers) one function may have: indices 0 to 30, leaving 30 for a vertex function's
	// attributes.
	MaxBuffers = 31
	// MaxTextures is how many texture arguments one function may have.
	MaxTextures = 128
	// MaxSamplers is how many sampler arguments one function may have.
	MaxSamplers = 16
	// VertexBufferIndex is the buffer a vertex function with attributes reads them from, as one
	// interleaved buffer described by the host's vertex descriptor.
	VertexBufferIndex = 30
)

// ErrUnsupported is matched (errors.Is) by errors for IR constructs Metal cannot express.
var ErrUnsupported = errors.New("msl: unsupported construct")

// Error is a failure to emit, in the one shape every back end uses. Func names the function being
// emitted, if any; Pos is the HLSL position of the construct when the IR carries one. An error with Code
// CodeUnsupported matches ErrUnsupported.
type Error struct {
	// Code is the stable OSHnnnn code.
	Code diag.Code
	// Func is the function being emitted, "" when the error is not in one.
	Func string
	// Pos is the source position of the instruction.
	Pos ir.Pos
	// Msg is what the emitter could not express.
	Msg string
	all []*Error
}

// Refusals returns every failure found, in order: the error itself when it is the only one.
func (e *Error) Refusals() []*Error {
	if len(e.all) > 0 {
		return e.all
	}
	return []*Error{e}
}

// Error implements error: "msl: file:line:col: OSHnnnn: @func: message", leaving out what is unknown.
func (e *Error) Error() string {
	var sb strings.Builder
	sb.WriteString("msl: ")
	if e.Pos.Line != 0 {
		sb.WriteString(e.Pos.String() + ": ")
	}
	sb.WriteString(string(e.Code) + ": ")
	if e.Func != "" {
		sb.WriteString("@" + e.Func + ": ")
	}
	sb.WriteString(e.Msg)
	return sb.String()
}

// Is reports ErrUnsupported for refusals.
func (e *Error) Is(t error) bool { return t == ErrUnsupported && e.Code == CodeUnsupported }

// Options control Emit. The zero value emits every entry point, with names kept and no line directives.
type Options struct {
	// EntryPoint names the only entry point to emit; "" emits all of them. An unknown name is an error.
	EntryPoint string
	// DropNames replaces the names of structs, members, variables and helper functions with generated
	// ones. Entry point names and resource names the host needs are unaffected.
	DropNames bool
	// FileName maps the file names of positions to the ones #line directives show; nil keeps them.
	FileName func(string) string
	// DebugLines adds #line directives (with the file name the IR carries) before the first statement of
	// each HLSL line, and before every function.
	DebugLines bool
	// MaxOutputBytes bounds one source file (default 64 MiB); exceeding it is CodeInvalid.
	MaxOutputBytes int
}

// SlotKind says which Metal argument table a Slot indexes.
type SlotKind uint8

// Slot kinds.
const (
	SlotBuffer SlotKind = iota
	SlotTexture
	SlotSampler
)

// String returns the name of the slotkind as the text form spells it.
func (k SlotKind) String() string {
	switch k {
	case SlotBuffer:
		return "buffer"
	case SlotTexture:
		return "texture"
	}
	return "sampler"
}

// Slot is the Metal argument index of one resource global. Indices count per kind in declaration order
// over the whole module, so every entry point of a module sees the same ones. An array of N resources
// takes N consecutive indices and Index is its first; an unbounded array (Count 0) is one argument
// buffer taking one buffer index. A push-constant block is a buffer slot with Push set.
type Slot struct {
	// Global is the name of the global the slot belongs to.
	Global *ir.Global
	// Kind is the kind of MSL argument: buffer, texture or sampler.
	Kind SlotKind
	// Index is the argument index of its kind.
	Index int
	// Count is the number of consecutive indices an array takes; 1 for a single resource.
	Count int
	// ArgumentBuffer reports whether the resource lives in an argument buffer.
	ArgumentBuffer bool
	// Push reports whether the slot is the push-constant block.
	Push bool
}

// FunctionConstant is a specialization constant: MSL function constant Index (the constant_id) declared
// as the variable Name.
type FunctionConstant struct {
	// Spec is the name of the specialization constant.
	Spec *ir.SpecConst
	// Index is the Metal function-constant index.
	Index uint32
	// Name is the constant's name in the MSL source.
	Name string
}

// Entry is one emitted entry point.
type Entry struct {
	// Name is the HLSL name, Function the MSL function (reserved words get a "0" suffix: main0).
	Name string
	// Function is the MSL function name.
	Function string
	// Stage is the entry point's pipeline stage.
	Stage ir.Stage
	// Source is the MSL text.
	Source []byte
	// Version is the MSL language version the source needs: "2.4", or "3.1" with bfloat.
	Version string
	// Constants lists the function constants the entry point reads.
	Constants []FunctionConstant
	// VertexAttributes reports that a vertex function reads its attributes from VertexBufferIndex.
	VertexAttributes bool
}

// Result is the output of Emit.
type Result struct {
	// Entries are in module order.
	Entries []Entry
	// Slots lists every buffer, texture and sampler global in declaration order.
	Slots []Slot
	// Constants lists every specialization constant of the module as an MSL function constant.
	Constants []FunctionConstant
}

// EntryFunctionName is the MSL function an entry point named name gets: the name, made a valid
// identifier, with "0" appended when it is reserved (main becomes main0, fragment becomes fragment0).
func EntryFunctionName(name string) string {
	return newNamer().fresh(name, "entry")
}

// SlotByName returns the slot of the global called name, or nil.
func (r *Result) SlotByName(name string) *Slot {
	for i := range r.Slots {
		if r.Slots[i].Global != nil && r.Slots[i].Global.Name == name {
			return &r.Slots[i]
		}
	}
	return nil
}

// SlotOf returns the slot of a global, or nil.
func (r *Result) SlotOf(g *ir.Global) *Slot {
	for i := range r.Slots {
		if r.Slots[i].Global == g {
			return &r.Slots[i]
		}
	}
	return nil
}

type emitter struct {
	m     *ir.Module
	opt   Options
	slots map[*ir.Global]*Slot
	list  []Slot
	specs map[*ir.SpecConst]string
	max   int
}

// Emit writes each entry point of m (or the one Options names) as MSL. m is verified first.
func Emit(m *ir.Module, opt Options) (res *Result, err error) {
	if m == nil {
		return nil, &Error{Code: CodeInvalid, Msg: "nil module"}
	}
	defer func() {
		if r := recover(); r != nil {
			res, err = nil, &Error{Code: CodeInternal, Msg: fmt.Sprintf("internal error: %v", r)}
		}
	}()
	if verr := ir.Verify(m); verr != nil {
		return nil, &Error{Code: CodeInvalid, Msg: "invalid module: " + verr.Error()}
	}
	e := &emitter{m: m, opt: opt, slots: map[*ir.Global]*Slot{}, specs: map[*ir.SpecConst]string{}, max: opt.MaxOutputBytes}
	if e.max <= 0 {
		e.max = 64 << 20
	}
	var entries []*ir.EntryPoint
	for _, en := range m.Entries {
		if opt.EntryPoint == "" || en.Name == opt.EntryPoint {
			entries = append(entries, en)
		}
	}
	if opt.EntryPoint != "" && len(entries) == 0 {
		return nil, &Error{Code: CodeInvalid, Msg: fmt.Sprintf("no entry point named %q", opt.EntryPoint)}
	}
	if serr := e.assignSlots(); serr != nil {
		return nil, serr
	}
	e.nameSpecs()
	res = &Result{Slots: e.list}
	for _, sc := range m.Specs {
		res.Constants = append(res.Constants, FunctionConstant{Spec: sc, Index: sc.ID, Name: e.specs[sc]})
	}
	var all []*Error
	for _, en := range entries {
		u := newUnit(e, en)
		ent, uerr := u.emit()
		if uerr != nil {
			all = appendNew(all, uerr)
			continue
		}
		res.Entries = append(res.Entries, *ent)
	}
	if len(all) > 0 {
		first := *all[0]
		first.all = all
		return nil, &first
	}
	return res, nil
}

// assignSlots numbers every resource global in declaration order.
func (e *emitter) assignSlots() *Error {
	var nb, nt, ns int
	// Descriptor heaps are one argument buffer per heap, however many element types the shader reads from it:
	// the variables of one (set, binding) share a buffer index.
	heaps := map[[2]int]int{}
	argIndex := func(g *ir.Global) int {
		k := [2]int{g.Set, g.Binding}
		if i, ok := heaps[k]; ok {
			return i
		}
		i := nb
		nb++
		heaps[k] = i
		return i
	}
	for _, g := range e.m.Globals {
		switch g.Space {
		case ir.SpaceUniform, ir.SpaceStorage, ir.SpacePushConstant:
			count, unbounded := 1, false
			if g.Pointee.Kind == ir.KArray {
				count, unbounded = g.Pointee.N, g.Pointee.N == 0
			}
			s := &Slot{Global: g, Kind: SlotBuffer, Index: nb, Count: count, ArgumentBuffer: unbounded, Push: g.Space == ir.SpacePushConstant}
			if unbounded {
				s.Index = argIndex(g)
			} else {
				nb += count
			}
			e.slots[g] = s
			e.list = append(e.list, *s)
		case ir.SpaceUniformConstant:
			t := g.Pointee
			count, unbounded := 1, false
			for t.Kind == ir.KArray {
				count, unbounded = t.N, t.N == 0
				t = t.Elem
			}
			switch t.Kind {
			case ir.KImage:
				s := &Slot{Global: g, Kind: SlotTexture, Index: nt, Count: count}
				if unbounded {
					s.Kind, s.Index, s.ArgumentBuffer = SlotBuffer, argIndex(g), true
				} else {
					nt += count
				}
				e.slots[g] = s
				e.list = append(e.list, *s)
			case ir.KSampler:
				s := &Slot{Global: g, Kind: SlotSampler, Index: ns, Count: count}
				if unbounded {
					s.Kind, s.Index, s.ArgumentBuffer = SlotBuffer, argIndex(g), true
				} else {
					ns += count
				}
				e.slots[g] = s
				e.list = append(e.list, *s)
			}
		}
	}
	return nil
}

func (e *emitter) nameSpecs() {
	used := map[string]bool{}
	for _, s := range e.m.Specs {
		base := identOf(s.Name, "Spec"+fmt.Sprint(s.ID))
		if e.opt.DropNames {
			base = fmt.Sprintf("Spec%d", s.ID)
		}
		if isReserved(base) {
			base += "0"
		}
		n := base
		for i := 1; used[n]; i++ {
			n = fmt.Sprintf("%s_%d", base, i)
		}
		used[n] = true
		e.specs[s] = n
	}
}

// appendNew adds the failures of err to all, leaving out ones already there (a helper function shared by
// several entry points is emitted once per entry point).
func appendNew(all []*Error, err *Error) []*Error {
	for _, e := range err.Refusals() {
		dup := false
		for _, o := range all {
			if o.Code == e.Code && o.Msg == e.Msg {
				dup = true
				break
			}
		}
		if !dup && len(all) < maxErrors {
			all = append(all, e)
		}
	}
	return all
}
