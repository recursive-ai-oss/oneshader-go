package ir

import "fmt"

// Pos is a source position carried for diagnostics; the zero Pos means unknown.
type Pos struct {
	File      string
	Line, Col int
}

// String returns the name of the pos as the text form spells it.
func (p Pos) String() string {
	if p.Line == 0 {
		return ""
	}
	if p.File == "" {
		return fmt.Sprintf("%d:%d", p.Line, p.Col)
	}
	return fmt.Sprintf("%s:%d:%d", p.File, p.Line, p.Col)
}

// Value is an operand: a *Const, *SpecConst, *Param, *Global or *Inst.
type Value interface {
	// Type returns the value's type. A global's type is a pointer to its pointee.
	Type() *Type
	isValue()
}

// ConstKind says how a Const is represented.
type ConstKind uint8

// Constant kinds.
const (
	ConstScalar    ConstKind = iota // Bits
	ConstComposite                  // Elems (vector, matrix rows, array elements, struct fields)
	ConstNull                       // all zero of Ty
	ConstUndef                      // unspecified value of Ty
)

// Const is a constant. Scalars hold their exact bits (bool 0 or 1; integers zero-extended from their
// width; floats as IEEE bits of their width), so folding keeps results in the operand's own precision.
type Const struct {
	Ty    *Type
	Kind  ConstKind
	Bits  uint64
	Elems []*Const
}

// Type returns the constant's type.
func (c *Const) Type() *Type { return c.Ty }
func (*Const) isValue()      {}

// SpecConst is a scalar whose value the host may replace when it creates a pipeline. It is deliberately
// not a Const: no pass folds it, so code depending on it survives. Default is its value when the host
// sets nothing.
type SpecConst struct {
	ID      uint32
	Name    string
	Ty      *Type
	Default uint64 // bits as in Const
}

// Type returns the specialization constant's scalar type.
func (s *SpecConst) Type() *Type { return s.Ty }
func (*SpecConst) isValue()      {}

// Param is a function parameter.
type Param struct {
	Name  string
	Ty    *Type
	Index int
}

// Type returns the parameter's type. A parameter may be a pointer in the function address space.
func (p *Param) Type() *Type { return p.Ty }
func (*Param) isValue()      {}

// Global is a module-scope variable. Its value is a pointer into Space to a Pointee.
//
// Resources: UniformConstant holds images and samplers (or arrays of them); Uniform holds constant
// buffers and Storage holds structured and byte-address buffers, both as a struct (Verify requires a
// struct under any descriptor array), with Set and Binding. PushConstant holds one struct. Input and
// Output hold stage variables with a Location or a BuiltIn.
type Global struct {
	Name    string
	Space   Space
	Pointee *Type
	Ptr     *Type

	Set, Binding int // -1 when absent
	Location     int // -1 when absent
	Component    int
	BuiltIn      BuiltIn

	Flat, NoPerspective, Centroid, Sample, Invariant bool
	NonWritable, NonReadable                         bool
	// Counter marks the hidden counter buffer of an append or consume structured buffer; a target without
	// counters refuses it.
	Counter     bool
	Init        *Const // Private and Output only
	ImageFormat string // overrides the image type's format, "" = none
	// TexelComponents is the number of components (1 to 4) of the element a typed texture or buffer was
	// declared with, such as 2 for Texture2D<float2>; 0 = not recorded. Reads still yield four components;
	// the field only lets a target that must state the declared element (DXIL) do so.
	TexelComponents int
	// Semantic and SemanticIndex are the HLSL semantic of a user stage variable ("TEXCOORD", 3); a target with
	// named signatures (DXIL) uses them. Empty = none recorded.
	Semantic      string
	SemanticIndex int

	// Pos is where the variable is declared, for diagnostics that name a declaration; the zero Pos means unknown.
	Pos Pos
}

// Type returns the global's pointer type.
func (g *Global) Type() *Type { return g.Ptr }
func (*Global) isValue()      {}

// Inst is one instruction; a terminator is the last instruction of its block. The fields an opcode
// uses are listed with the opcode.
type Inst struct {
	// Inlined says which call sites this instruction was inlined through, innermost first; nil for code
	// written in the function that holds it. It is source information only and is not serialized.
	Inlined *InlineSite
	Op      Op
	Kind    uint8 // sub-opcode: Intrinsic, Deriv, AtomicKind or WaveKind
	Ty      *Type // result type, Void when the instruction defines no value
	Args    []Value
	Imm     []int64
	Targets []*Block
	Callee  *Func
	Name    string // a hint, printed in a comment
	Pos     Pos
	Precise bool // forbid reassociation, fusing and algebraic rewrites
	// NonUniform marks an index, handle or access chain as non-uniform across the subgroup.
	NonUniform bool
	// Relaxed marks a 32-bit result that HLSL declared with a minimum-precision type (min16float, min16int, min10float...)
	// and that the target may compute with less precision (SPIR-V RelaxedPrecision). It never changes the value the
	// interpreter computes.
	Relaxed bool
	Block   *Block
}

// WideAtomic reports whether an atomic instruction works on the 64-bit value held by two consecutive 32-bit
// words of a storage buffer, the form RWByteAddressBuffer.InterlockedAdd64 and its kin take: Imm[0] is 2, the
// pointer operand points at the first (low) word, which must be 8-byte aligned, and the value operands and
// the result are 64-bit integers.
func (in *Inst) WideAtomic() bool {
	return (in.Op == OpAtomic || in.Op == OpAtomicCompEx) && len(in.Imm) == 1 && in.Imm[0] == 2
}

// Type returns the result type (Void for none).
func (i *Inst) Type() *Type { return i.Ty }
func (*Inst) isValue()      {}

// HasValue reports whether the instruction defines a value.
func (i *Inst) HasValue() bool {
	if !i.Op.hasResult() {
		return false
	}
	return !(i.Op == OpCall && i.Ty != nil && i.Ty.Kind == KVoid)
}

// Structure is the construct a block heads.
type Structure uint8

// Block structures.
const (
	StructNone      Structure = iota
	StructSelection           // ends in CondBr or Switch; Merge is where the arms rejoin
	StructLoop                // ends in Br; Merge is the exit, Continue the block that branches back
)

// Hint is a loop or selection control hint.
type Hint uint8

// Control hints.
const (
	HintNone Hint = iota
	HintUnroll
	HintDontUnroll
	HintFlatten
	HintDontFlatten
	numHints
)

var hintNames = [...]string{"none", "unroll", "dontunroll", "flatten", "dontflatten"}

// String returns the name of the hint as the text form spells it.
func (h Hint) String() string {
	if int(h) < len(hintNames) {
		return hintNames[h]
	}
	return "hint?"
}

// Block is a basic block.
type Block struct {
	Name      string
	Insts     []*Inst
	Structure Structure
	Merge     *Block
	Continue  *Block
	Hint      Hint
	Func      *Func
}

// Terminator returns the last instruction when it is a terminator, else nil.
func (b *Block) Terminator() *Inst {
	if n := len(b.Insts); n > 0 && b.Insts[n-1].Op.IsTerminator() {
		return b.Insts[n-1]
	}
	return nil
}

// Successors returns the blocks the terminator branches to, in order.
func (b *Block) Successors() []*Block {
	if t := b.Terminator(); t != nil {
		return t.Targets
	}
	return nil
}

// Func is a function; Blocks[0] is the entry block.
type Func struct {
	Name   string
	Params []*Param
	Ret    *Type
	Blocks []*Block
	Pos    Pos
	Mod    *Module
}

// Stage is a pipeline stage.
type Stage uint8

// Stages.
const (
	StageVertex Stage = iota
	StageFragment
	StageCompute
	numStages
)

var stageNames = [...]string{"vertex", "fragment", "compute"}

// String returns the name of the stage as the text form spells it.
func (s Stage) String() string {
	if int(s) < len(stageNames) {
		return stageNames[s]
	}
	return "stage?"
}

// DepthMode is a fragment shader's promise about the depth it writes.
type DepthMode uint8

// Depth modes.
const (
	DepthAny DepthMode = iota
	DepthGreater
	DepthLess
	DepthUnchanged
	numDepthModes
)

var depthNames = [...]string{"any", "greater", "less", "unchanged"}

// String returns the name of the depthmode as the text form spells it.
func (d DepthMode) String() string {
	if int(d) < len(depthNames) {
		return depthNames[d]
	}
	return "depth?"
}

// EntryPoint names a parameterless void function as a pipeline entry. The variables it uses are
// found by scanning the function and what it calls.
type EntryPoint struct {
	Name               string
	Stage              Stage
	Func               *Func
	WorkgroupSize      [3]int // compute
	EarlyFragmentTests bool
	Depth              DepthMode
	FullSubgroups      bool
}

// Module is a compilation unit.
type Module struct {
	Types   *Types
	Globals []*Global
	Funcs   []*Func
	Entries []*EntryPoint
	Specs   []*SpecConst
	// Notes record source constructs that the IR expresses in a form some targets cannot use. They are not
	// part of the serialized form.
	Notes []Note
}

// NoteKind names a source construct recorded in Module.Notes.
type NoteKind uint8

const (
	// NoteIntMatrix: the source uses an integer matrix, which the IR holds as an array of row vectors; every
	// target emits it as an array of vectors.
	NoteIntMatrix NoteKind = iota + 1
	// NoteBoolMatrix: the source uses a bool matrix, held as an array of row vectors, as integer matrices are.
	NoteBoolMatrix
)

// Note is one recorded construct and where the source first uses it (the zero Pos when unknown).
type Note struct {
	Kind NoteKind
	Pos  Pos
}

// HasNote reports whether the module records a construct of kind k, and the first such note.
func (m *Module) HasNote(k NoteKind) (Note, bool) {
	for _, n := range m.Notes {
		if n.Kind == k {
			return n, true
		}
	}
	return Note{}, false
}

// NewModule returns an empty module with its own type table.
func NewModule() *Module { return &Module{Types: NewTypes()} }

// AddGlobal appends a global variable of the pointee type; the caller sets the decorations on the
// returned value. Set, Binding and Location start at -1.
func (m *Module) AddGlobal(name string, space Space, pointee *Type) *Global {
	g := &Global{Name: name, Space: space, Pointee: pointee, Ptr: m.Types.Pointer(space, pointee), Set: -1, Binding: -1, Location: -1}
	m.Globals = append(m.Globals, g)
	return g
}

// AddFunc appends a function.
func (m *Module) AddFunc(name string, ret *Type, params ...*Param) *Func {
	f := &Func{Name: name, Ret: ret, Params: params, Mod: m}
	for i, p := range params {
		p.Index = i
	}
	m.Funcs = append(m.Funcs, f)
	return f
}

// AddEntry registers an entry point.
func (m *Module) AddEntry(name string, stage Stage, f *Func) *EntryPoint {
	e := &EntryPoint{Name: name, Stage: stage, Func: f, WorkgroupSize: [3]int{1, 1, 1}}
	m.Entries = append(m.Entries, e)
	return e
}

// AddSpec appends a specialization constant of a bool, integer or float scalar type.
func (m *Module) AddSpec(id uint32, name string, t *Type, def uint64) *SpecConst {
	s := &SpecConst{ID: id, Name: name, Ty: t, Default: def}
	m.Specs = append(m.Specs, s)
	return s
}

// NewBlock appends an empty block to f.
func (f *Func) NewBlock(name string) *Block {
	b := &Block{Name: name, Func: f}
	f.Blocks = append(f.Blocks, b)
	return b
}

// Entry returns the entry block or nil.
func (f *Func) Entry() *Block {
	if len(f.Blocks) == 0 {
		return nil
	}
	return f.Blocks[0]
}

// ScalarConst returns a scalar constant with the given bits (masked to the type's width).
func (m *Module) ScalarConst(t *Type, bits uint64) *Const {
	return &Const{Ty: t, Kind: ConstScalar, Bits: maskBits(t, bits)}
}

func maskBits(t *Type, bits uint64) uint64 {
	switch t.Kind {
	case KBool:
		if bits != 0 {
			return 1
		}
		return 0
	case KInt, KFloat:
		if t.Width < 64 {
			return bits & (1<<uint(t.Width) - 1)
		}
	}
	return bits
}

// Int returns an i32 constant.
func (m *Module) Int(v int32) *Const { return m.ScalarConst(m.Types.I32, uint64(uint32(v))) }

// Uint returns a u32 constant.
func (m *Module) Uint(v uint32) *Const { return m.ScalarConst(m.Types.U32, uint64(v)) }

// Float returns an f32 constant.
func (m *Module) Float(v float32) *Const { return m.ScalarConst(m.Types.F32, uint64(f32bits(v))) }

// Bool returns a bool constant.
func (m *Module) Bool(v bool) *Const {
	if v {
		return m.ScalarConst(m.Types.Bool, 1)
	}
	return m.ScalarConst(m.Types.Bool, 0)
}

// Null returns the all-zero constant of t.
func (m *Module) Null(t *Type) *Const { return &Const{Ty: t, Kind: ConstNull} }

// Undef returns an unspecified constant of t.
func (m *Module) Undef(t *Type) *Const { return &Const{Ty: t, Kind: ConstUndef} }

// Composite returns a constant vector, matrix (rows), array or struct from its elements.
func (m *Module) Composite(t *Type, elems ...*Const) *Const {
	return &Const{Ty: t, Kind: ConstComposite, Elems: elems}
}

// InlineSite is one call that the optimizer replaced by the callee's body.
type InlineSite struct {
	// Func and FuncPos name the callee and say where it is declared.
	Func    string
	FuncPos Pos
	// CallPos is the position of the call in the caller.
	CallPos Pos
	// Outer is the call site that the caller was itself inlined through, nil when the caller is the
	// function that holds the instruction.
	Outer *InlineSite
}

// JoinInlineSite returns the chain inner extended outward by site: the instruction came from inner's
// innermost callee, and the code it sits in was inlined at site.
//
// A chain is at most MaxInlineChain sites long: a call chain thousands deep would otherwise copy a
// chain that long for every instruction it inlines. The outermost sites are the ones dropped.
func JoinInlineSite(inner, site *InlineSite) *InlineSite {
	if inner == nil {
		return site
	}
	n := inlineChainLen(inner)
	if n >= MaxInlineChain {
		return inner // already full: nothing more is kept, and the chain is shared rather than copied
	}
	var head, tail *InlineSite
	add := func(s *InlineSite) {
		c := *s
		c.Outer = nil
		if tail == nil {
			head = &c
		} else {
			tail.Outer = &c
		}
		tail = &c
	}
	for s := inner; s != nil; s = s.Outer {
		add(s)
	}
	k := 0
	for s := site; s != nil && n+k < MaxInlineChain; s = s.Outer {
		add(s)
		k++
	}
	return head
}

// MaxInlineChain is the most InlineSites one instruction's chain keeps.
const MaxInlineChain = 32

func inlineChainLen(s *InlineSite) int {
	n := 0
	for ; s != nil && n <= MaxInlineChain; s = s.Outer {
		n++
	}
	return n
}
