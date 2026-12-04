// Package lower turns the checked syntax tree of internal/sema into an ir.Module.
//
// Every local variable and parameter lives in an alloca (the optimizer promotes them); expressions
// are evaluated to SSA values or, for assignable places, to pointers. Entry points get a void wrapper
// that reads stage inputs, calls the HLSL function and writes stage outputs, so the IR entry points
// have no parameters, as ir requires.
package lower

import (
	"errors"
	"fmt"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/internal/core"
	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

// Options configure Lower.
type Options struct {
	Enable16BitTypes bool
	MatrixPacking    layout.MatrixPacking
	// RefuseBoolMatrix refuses bool matrices while lowering (the SPIR-V target has no form for them); without it
	// they are recorded as a module note and each emitter decides.
	RefuseBoolMatrix bool
	// EntryPoints, when not empty, restricts lowering to the named entry points.
	EntryPoints []string
	// SpecOverrides fixes specialization constants by name: they become plain constants.
	SpecOverrides map[string]float64
	// ResourceHeap and SamplerHeap place the descriptor heaps; nil takes the first free binding of set 0.
	ResourceHeap, SamplerHeap *[2]int
	// MaxInstructions bounds the instructions of the whole module (the documented default).
	MaxInstructions int
}

// Resource is a lowered global resource: the IR global and what reflection needs to know.
type Resource struct {
	Var     *sema.Var // nil for a constant buffer block
	CBuffer *sema.CBuffer
	Name    string
	Global  *ir.Global
	Counter *ir.Global // the hidden counter of an append/consume buffer
	Layout  layout.Type
	Rules   layout.Rules
}

// Result is a lowered module with the side tables reflection reads.
type Result struct {
	// Packing is the default matrix packing the layouts were computed with.
	Packing   layout.MatrixPacking
	Module    *ir.Module
	Resources []*Resource // in declaration order
	Push      *Resource
	// Entries pairs each IR entry point with its source entry point, in declaration order.
	Entries []EntryInfo
	// Heaps lists the descriptor heaps the shader reads: the resource heap, then the sampler heap.
	Heaps []*Heap
}

// EntryInfo ties an IR entry point to its HLSL entry.
type EntryInfo struct {
	IR              *ir.EntryPoint
	Source          *sema.Entry
	Inputs, Outputs []*ir.Global
	// InSems and OutSems describe the stage variables in the order of Inputs and Outputs.
	InSems, OutSems []SemInfo
}

// SemInfo is what reflection reports about one stage variable.
type SemInfo struct {
	Name     string
	Semantic string
	Index    int
	Type     layout.Type
	Format   string
	Offset   int
}

type lowerer struct {
	funcNames  map[string]bool    // names of the module's functions, so a new name is found without a scan
	suffix     map[string]int     // the last numeric suffix uniqueName gave each base name
	funcSeen   int                // how many of the module functions funcNames covers
	atomicImgs map[*sema.Var]bool // storage images that Interlocked calls target (see imageFormatOf)
	passed     map[string]bool    // block names of buffers passed to functions (see passedToFunction)
	info       *sema.Info
	opts       Options
	bag        *diag.Bag
	m          *ir.Module
	ts         *ir.Types
	res        *Result

	tcache   map[layout.Type]*ir.Type
	scache   map[*layout.Struct]*ir.Type
	globals  map[*sema.Var]*ir.Global
	cbGlobal map[*sema.Var]cbRef
	funcs    map[*sema.Func]*ir.Func
	pending  []*sema.Func
	specs    map[*sema.Var]*ir.SpecConst
	specVals map[*sema.Var]*ir.Const
	heaps    [2]*Heap
	err      error
	counter  *ir.Builder // holds the instruction budget every function builder shares
	maxInsts int
}

type cbRef struct {
	g   *ir.Global
	idx int
}

// Lower builds the IR for every entry point of the checked file. Errors are reported to bag.
func Lower(info *sema.Info, opts Options, bag *diag.Bag) (res *Result, err error) {
	defer func() {
		if r := recover(); r != nil {
			bag.Add(diag.Diagnostic{Severity: diag.Error, Code: diag.CodeInternal, Message: fmt.Sprintf("internal error while lowering: %v", r)})
			res, err = nil, fmt.Errorf("lower: internal error: %v", r)
		}
	}()
	l := &lowerer{info: info, opts: opts, bag: bag, m: ir.NewModule(), tcache: map[layout.Type]*ir.Type{}, scache: map[*layout.Struct]*ir.Type{},
		globals: map[*sema.Var]*ir.Global{}, cbGlobal: map[*sema.Var]cbRef{}, funcs: map[*sema.Func]*ir.Func{}, specs: map[*sema.Var]*ir.SpecConst{}, specVals: map[*sema.Var]*ir.Const{}}
	l.ts = l.m.Types
	l.maxInsts = opts.MaxInstructions
	if l.maxInsts <= 0 {
		l.maxInsts = core.DefaultMaxIRInstructions
	}
	l.counter = ir.NewBuilder(l.m)
	l.counter.SetBudget(l.maxInsts)
	l.res = &Result{Module: l.m, Packing: opts.MatrixPacking}
	l.declareGlobals()
	for _, e := range info.Entries {
		if len(opts.EntryPoints) > 0 && !contains(opts.EntryPoints, e.Name) {
			continue
		}
		l.lowerEntry(e)
		if l.err != nil || bag.Stopped() {
			break
		}
	}
	l.numberCounters()
	for len(l.pending) > 0 && l.err == nil && !bag.Stopped() {
		f := l.pending[0]
		l.pending = l.pending[1:]
		l.lowerFunc(f)
	}
	if l.err == nil {
		l.placeHeaps()
	}
	if l.err != nil {
		return nil, l.err
	}
	for _, h := range l.heaps {
		if h != nil {
			l.res.Heaps = append(l.res.Heaps, h)
		}
	}
	return l.res, nil
}

func contains(s []string, x string) bool {
	for _, v := range s {
		if v == x {
			return true
		}
	}
	return false
}

// fail records the first internal failure; lowering stops after it.
func (l *lowerer) newBuilder() *ir.Builder {
	b := ir.NewBuilder(l.m)
	b.ShareBudget(l.counter)
	return b
}

// builderErr turns the first error a function's builder recorded into a diagnostic.
func (l *lowerer) builderErr(b *ir.Builder) {
	err := b.Err()
	if err == nil || l.err != nil {
		return
	}
	sp := coreSpan{Line: b.ErrPos().Line, Column: b.ErrPos().Col}
	if errors.Is(err, ir.ErrBudget) {
		msg := fmt.Sprintf("the shader lowers to more than %d instructions (Limits.MaxIRInstructions); split it up or use fewer unrolled loops and inlined calls", l.maxInsts)
		l.bag.Add(diag.Diagnostic{Severity: diag.Error, Code: diag.CodeLimit, Message: msg, Span: sp})
		l.err = errors.New("lower: " + msg)
		return
	}
	l.fail(sp, "%v", err)
}

func (l *lowerer) fail(sp diag.Span, format string, a ...any) {
	if l.err != nil {
		return
	}
	msg := fmt.Sprintf(format, a...)
	l.bag.Add(diag.Diagnostic{Severity: diag.Error, Code: diag.CodeInternal, Message: msg, Span: sp})
	l.err = fmt.Errorf("lower: %s", msg)
}

func pos(sp diag.Span) ir.Pos { return ir.Pos{File: sp.File, Line: sp.Line, Col: sp.Column} }

var _ = syntax.ModStatic

// numberCounters gives each append/consume counter without an explicit binding the next free binding of set 0,
// after every binding the source uses.
func (l *lowerer) numberCounters() {
	next := 0
	for _, g := range l.m.Globals {
		if g.Set == 0 && g.Binding >= next {
			next = g.Binding + 1
		}
	}
	for _, r := range l.res.Resources {
		if r.Counter != nil && r.Counter.Binding < 0 {
			r.Counter.Set, r.Counter.Binding = 0, next
			next++
		}
	}
}

// refuse reports a construct the back ends cannot express, as OSH5002, and stops lowering.
func (l *lowerer) refuse(p ir.Pos, format string, a ...any) {
	if l.err != nil {
		return
	}
	msg := fmt.Sprintf(format, a...)
	l.bag.Add(diag.Diagnostic{Severity: diag.Error, Code: diag.CodeLowerUnsupported, Message: msg, Span: diag.Span{Line: p.Line, Column: p.Col}})
	l.err = fmt.Errorf("lower: %s", msg)
}
