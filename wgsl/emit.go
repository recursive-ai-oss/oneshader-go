package wgsl

import (
	"errors"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/ir"
)

// Options control Emit. The zero value emits every entry point and keeps source names.
type Options struct {
	// EntryPoint names the only entry point to emit; "" emits all of them. An unknown name is an error.
	EntryPoint string
	// DropNames replaces source names of resources, structures, members and local variables by
	// generated ones. Entry function names are always kept. The zero value keeps names.
	DropNames bool
}

// Entry is one emitted entry point: a complete WGSL module that holds that entry point and the code it
// reaches.
type Entry struct {
	// Name is the HLSL name of the entry point.
	Name string
	// Function is the name of the WGSL function for it, see EntryFunctionName.
	Function string
	// Stage is its pipeline stage.
	Stage ir.Stage
	// Text is the WGSL source, UTF-8.
	Text []byte
	// UsesF16 reports that the module starts with "enable f16;" (the shader-f16 device feature).
	UsesF16 bool
	// UsesSubgroups reports that the module starts with "enable subgroups;" (the subgroups device feature).
	UsesSubgroups bool
}

// Result is the output of Emit.
type Result struct {
	// Entries are in module order.
	Entries []Entry
	// Warnings holds non-fatal diagnostics of all entries, in entry order (OSH5205 for precise arithmetic).
	Warnings []diag.Diagnostic
}

// ErrUnsupported is matched (errors.Is) by errors for IR constructs WGSL cannot express.
var ErrUnsupported = errors.New("wgsl: unsupported construct")

// Codes of the errors Emit returns.
const (
	// CodeInvalid is a module the verifier rejects, an unknown entry point or a limit of this back end.
	CodeInvalid diag.Code = "OSH5201"
	// CodeUnsupported is a construct WGSL cannot express.
	CodeUnsupported = diag.CodeWGSLUnsupported
	// CodeInternal is a defect in this back end.
	CodeInternal = diag.CodeInternal
)

// Error is a failure to emit, in the one shape every back end uses. Func names the function being
// emitted, if any; Pos is the HLSL position of the construct when the IR carries one. An error with Code
// CodeUnsupported matches ErrUnsupported; Refusals lists every construct refused.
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

// Error implements error: "wgsl: file:line:col: OSHnnnn: @func: message", leaving out what is unknown;
// with several refusals, one per line.
func (e *Error) Error() string {
	if len(e.all) > 1 {
		parts := make([]string, len(e.all))
		for i, x := range e.all {
			parts[i] = x.Error()
		}
		return strings.Join(parts, "\n")
	}
	var sb strings.Builder
	sb.WriteString("wgsl: ")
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

// Refusals returns every failure found, in order: the error itself when it is the only one.
func (e *Error) Refusals() []*Error {
	if len(e.all) > 0 {
		return e.all
	}
	return []*Error{e}
}

// maxOutput bounds the size of one module so that hostile input cannot make the emitter allocate without limit.
const maxOutput = 64 << 20

type emitter struct {
	m    *ir.Module
	ts   *ir.Types
	opt  Options
	only *ir.EntryPoint // the entry point this module holds
	en   *ir.EntryPoint

	err   error
	diags []diag.Diagnostic
	warns []diag.Diagnostic

	names *namer

	funcs    []*ir.Func // reachable, callees first, the entry function last
	used     map[*ir.Global]bool
	specs    []*ir.SpecConst
	usedSpec map[*ir.SpecConst]bool

	gname map[*ir.Global]string
	fname map[*ir.Func]string

	atomicG map[*ir.Global]bool // storage and workgroup globals reached by an atomic operation or a 16-bit store
	texUse  map[*ir.Global]texAccess
	depthG  map[*ir.Global]bool // textures used with a comparison sampler

	f16, subgroups, dot4, derivDiag bool

	pushSet, pushBinding int
	hasPush              bool

	tnames     map[*ir.Type]string
	structs    []string
	snames     map[*ir.Type]string
	members    map[*ir.Type][]string
	structSeq  int
	helpers    []string
	helperSeen map[string]string
	helperSeq  int
	constBits  map[uint32]string
	bitsOrder  []uint32
	inverses   map[int]bool
	specN      map[*ir.SpecConst]string
	stage      map[*ir.Global]*stageVar
	inputs     []*stageVar
	outputs    []*stageVar
	outside    map[*ir.Global]bool // used by a function other than the entry function

	nextV int
	fs    *fstate
}

func (e *emitter) fail(format string, a ...any) {
	if e.err == nil {
		e.err = &Error{Code: CodeInvalid, Msg: fmt.Sprintf(format, a...)}
	}
}

func spanOf(p ir.Pos) diag.Span { return diag.Span{File: p.File, Line: p.Line, Column: p.Col} }

func (e *emitter) refuse(p ir.Pos, format string, a ...any) {
	d := diag.Diagnostic{Severity: diag.Error, Code: diag.CodeWGSLUnsupported, Message: fmt.Sprintf(format, a...), Span: spanOf(p)}
	for _, x := range e.diags {
		if x == d {
			return
		}
	}
	e.diags = append(e.diags, d)
}

// Emit writes each entry point of m (or the one Options names) as a WGSL module, with everything it reaches.
// The module is verified first; a verification failure is returned as the *ir.VerifyError. Constructs WGSL
// cannot express are refused with an *Error that matches ErrUnsupported and lists every one of them, for
// all entry points; no entry point then gets a module. The same module and options always give the same
// bytes. Emit never panics: an internal fault comes back as an error that names it.
func Emit(m *ir.Module, opt Options) (res *Result, err error) {
	if m == nil {
		return nil, &Error{Code: CodeInvalid, Msg: "nil module"}
	}
	if err := ir.Verify(m); err != nil {
		return nil, err
	}
	defer func() {
		if r := recover(); r != nil {
			res, err = nil, &Error{Code: CodeInternal, Msg: fmt.Sprintf("internal error: %v", r)}
		}
	}()
	res = &Result{}
	var refused []*Error
	for _, en := range m.Entries {
		if opt.EntryPoint != "" && en.Name != opt.EntryPoint {
			continue
		}
		ent, warns, eerr := emitEntry(m, opt, en)
		if eerr != nil {
			var we *Error
			if errors.As(eerr, &we) && we.Code == CodeUnsupported {
				refused = append(refused, we.Refusals()...)
				continue
			}
			return nil, eerr
		}
		res.Entries = append(res.Entries, *ent)
		res.Warnings = append(res.Warnings, warns...)
	}
	if len(refused) > 0 {
		first := *refused[0]
		first.all = refused
		return nil, &first
	}
	if len(res.Entries) == 0 {
		if opt.EntryPoint != "" {
			return nil, &Error{Code: CodeInvalid, Msg: fmt.Sprintf("no entry point named %q", opt.EntryPoint)}
		}
		return nil, &Error{Code: CodeInvalid, Msg: "module has no entry points"}
	}
	return res, nil
}

// emitEntry writes the module of one entry point.
func emitEntry(m *ir.Module, opt Options, en *ir.EntryPoint) (*Entry, []diag.Diagnostic, error) {
	e := &emitter{m: m, ts: m.Types, opt: opt, names: newNamer(), only: en,
		used: map[*ir.Global]bool{}, usedSpec: map[*ir.SpecConst]bool{},
		gname: map[*ir.Global]string{}, fname: map[*ir.Func]string{},
		atomicG: map[*ir.Global]bool{}, texUse: map[*ir.Global]texAccess{}, depthG: map[*ir.Global]bool{},
		tnames: map[*ir.Type]string{}, snames: map[*ir.Type]string{}, members: map[*ir.Type][]string{},
		helperSeen: map[string]string{}, constBits: map[uint32]string{}, inverses: map[int]bool{}, specN: map[*ir.SpecConst]string{}, outside: map[*ir.Global]bool{}}
	return e.run()
}

// reach lists the functions the entry points call (callees first) and marks the globals and
// specialization constants they use.
func reach(m *ir.Module, entries []*ir.EntryPoint, used map[*ir.Global]bool, specs map[*ir.SpecConst]bool) []*ir.Func {
	var out []*ir.Func
	done := map[*ir.Func]bool{}
	callees := func(f *ir.Func) []*ir.Func {
		var cs []*ir.Func
		for _, b := range f.Blocks {
			for _, in := range b.Insts {
				if in.Op == ir.OpCall && in.Callee != nil {
					cs = append(cs, in.Callee)
				}
				for _, a := range in.Args {
					switch x := a.(type) {
					case *ir.Global:
						used[x] = true
					case *ir.SpecConst:
						if specs != nil {
							specs[x] = true
						}
					}
				}
			}
		}
		return cs
	}
	type fr struct {
		f    *ir.Func
		next int
		cal  []*ir.Func
	}
	for _, en := range entries {
		if done[en.Func] {
			continue
		}
		done[en.Func] = true
		st := []fr{{en.Func, 0, callees(en.Func)}}
		for len(st) > 0 {
			top := &st[len(st)-1]
			if top.next < len(top.cal) {
				c := top.cal[top.next]
				top.next++
				if !done[c] {
					done[c] = true
					st = append(st, fr{c, 0, callees(c)})
				}
				continue
			}
			out = append(out, top.f)
			st = st[:len(st)-1]
		}
	}
	return out
}

// PushSlot returns the bind group and binding the module's push-constant block gets in WGSL, which has no
// push constants: a uniform buffer in the highest bind group any entry point uses, one binding past that
// group's highest. ok is false when the module has no push-constant block. Entry points of one module
// share the slot, so reflection and every emitted entry point agree.
func PushSlot(m *ir.Module) (set, binding int, ok bool) {
	used := map[*ir.Global]bool{}
	reach(m, m.Entries, used, nil)
	hasPush := false
	hi, top := -1, -1
	for _, g := range m.Globals {
		if !used[g] {
			continue
		}
		if g.Space == ir.SpacePushConstant {
			hasPush = true
			continue
		}
		if (g.Space == ir.SpaceUniform || g.Space == ir.SpaceStorage || g.Space == ir.SpaceUniformConstant) && g.Set >= 0 {
			if g.Set > hi {
				hi, top = g.Set, -1
			}
			if g.Set == hi && g.Binding > top {
				top = g.Binding
			}
		}
	}
	if !hasPush {
		return 0, 0, false
	}
	if hi < 0 {
		return 0, 0, true
	}
	return hi, top + 1, true
}

func (e *emitter) run() (*Entry, []diag.Diagnostic, error) {
	en := e.only
	e.en = en
	e.funcs = reach(e.m, []*ir.EntryPoint{en}, e.used, e.usedSpecSet())
	for _, s := range e.m.Specs {
		if e.usedSpec[s] {
			e.specs = append(e.specs, s)
		}
	}
	e.hasPush = false
	for g := range e.used {
		if g.Space == ir.SpacePushConstant {
			e.hasPush = true
		}
	}
	if e.hasPush {
		e.pushSet, e.pushBinding, _ = PushSlot(e.m)
	}
	e.analyse()
	if len(e.diags) > 0 {
		return nil, nil, e.refusals()
	}
	if e.err != nil {
		return nil, nil, e.err
	}
	text := e.assemble()
	if e.err == nil && len(text) > maxOutput {
		e.fail("the output is larger than %d bytes", maxOutput)
	}
	if e.err != nil {
		return nil, nil, e.err
	}
	if len(e.diags) > 0 {
		return nil, nil, e.refusals()
	}
	return &Entry{Name: en.Name, Function: e.fname[en.Func], Stage: en.Stage, Text: []byte(text), UsesF16: e.f16, UsesSubgroups: e.subgroups}, e.warns, nil
}

func (e *emitter) usedSpecSet() map[*ir.SpecConst]bool { return e.usedSpec }

// refusals turns the collected refusals into one error, in source order.
func (e *emitter) refusals() *Error {
	d := e.diags
	sort.SliceStable(d, func(i, j int) bool {
		a, b := d[i].Span, d[j].Span
		if a.Line != b.Line {
			return a.Line < b.Line
		}
		return a.Column < b.Column
	})
	all := make([]*Error, len(d))
	for i, x := range d {
		all[i] = &Error{Code: CodeUnsupported, Pos: ir.Pos{File: x.Span.File, Line: x.Span.Line, Col: x.Span.Column}, Msg: x.Message}
	}
	first := *all[0]
	first.all = all
	return &first
}

// assemble writes the module: directives, structures, resources, overrides, helpers and functions.
func (e *emitter) assemble() string {
	// Names first: entry function, globals in module order, then the other functions.
	e.fname[e.en.Func] = e.names.fresh(EntryFunctionName(e.en.Name))
	for _, g := range e.m.Globals {
		if e.used[g] {
			e.gname[g] = e.globalName(g)
		}
	}
	for _, f := range e.funcs {
		if f == e.en.Func {
			continue
		}
		if e.opt.DropNames {
			e.fname[f] = e.names.fresh("f" + strconv.Itoa(len(e.fname)))
		} else {
			e.fname[f] = e.names.unique(f.Name)
		}
	}
	var decls, fns strings.Builder
	e.declareGlobals(&decls)
	e.declareSpecs(&decls)
	for _, f := range e.funcs {
		if f == e.en.Func {
			continue
		}
		fns.WriteString(e.function(f))
		fns.WriteString("\n")
	}
	fns.WriteString(e.entryFunction())
	var out strings.Builder
	if e.f16 {
		out.WriteString("enable f16;\n")
	}
	if e.subgroups {
		out.WriteString("enable subgroups;\n")
	}
	if e.dot4 {
		out.WriteString("requires packed_4x8_integer_dot_product;\n")
	}
	if e.derivDiag {
		out.WriteString("diagnostic(off, derivative_uniformity);\n")
	}
	if e.subgroups {
		out.WriteString("diagnostic(off, subgroup_uniformity);\n")
	}
	if out.Len() > 0 {
		out.WriteString("\n")
	}
	for _, s := range e.structs {
		out.WriteString(s)
		out.WriteString("\n")
	}
	if len(e.structs) > 0 {
		out.WriteString("\n")
	}
	for _, b := range e.bitsOrder {
		fmt.Fprintf(&out, "var<private> %s: u32 = 0x%08xu;\n", e.constBits[b], b)
	}
	out.WriteString(decls.String())
	out.WriteString("\n")
	for _, h := range e.helpers {
		out.WriteString(h)
		out.WriteString("\n")
	}
	out.WriteString(fns.String())
	return out.String()
}

func (e *emitter) globalName(g *ir.Global) string {
	prefix := ""
	switch g.Space {
	case ir.SpaceInput:
		prefix = "in_"
	case ir.SpaceOutput:
		prefix = "out_"
	}
	if e.opt.DropNames {
		return e.names.fresh(prefix + "g" + strconv.Itoa(len(e.gname)))
	}
	if g.Name == "" {
		return e.names.fresh(prefix + "g" + strconv.Itoa(len(e.gname)))
	}
	if prefix != "" {
		return e.names.fresh(prefix + sanitize(g.Name))
	}
	return e.names.unique(g.Name)
}

func (e *emitter) declareSpecs(w *strings.Builder) {
	for _, s := range e.specs {
		name := s.Name
		if name == "" || e.opt.DropNames {
			name = "spec" + strconv.Itoa(int(s.ID))
		}
		n := e.names.unique(name)
		e.specN[s] = n
		fmt.Fprintf(w, "@id(%d) override %s: %s = %s;\n", s.ID, n, e.tname(s.Ty), e.scalarLit(s.Ty, s.Default))
	}
}
