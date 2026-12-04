package spirv

import (
	"encoding/binary"
	"errors"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/ir"
)

// Version is a SPIR-V version word: major in bits 16..23, minor in bits 8..15.
type Version uint32

// Supported versions. Vulkan 1.1 accepts 1.3, Vulkan 1.2 accepts 1.5.
const (
	V13 Version = 0x00010300
	V14 Version = 0x00010400
	V15 Version = 0x00010500
	V16 Version = 0x00010600
)

// Options control Emit. The zero value emits every entry point as SPIR-V 1.5 with debug names and no source
// information.
type Options struct {
	// Version is the SPIR-V version (default V15). From 1.4 on, an entry point's interface lists every
	// global it uses, not just its inputs and outputs.
	Version Version
	// EntryPoint names the only entry point to emit; "" emits all of them. Unknown names are an error.
	EntryPoint string
	// DropNames leaves out OpName and OpMemberName for globals, functions, parameters and struct members.
	// The zero value keeps them.
	DropNames bool
	// Debug selects the source information: none, lines (OpString, OpSource, OpLine) or full (adds the
	// NonSemantic.Shader.DebugInfo.100 description of functions, parameters and locals).
	Debug DebugLevel
	// FileName maps a file name carried by IR positions to the name written to the module; nil keeps it.
	FileName func(string) string
	// Sources holds the text of the source files, the main file first. A file that is missing here is named
	// but its text is not included.
	Sources []Source
}

// Entry is one emitted entry point: a complete SPIR-V module that holds that entry point and the code it
// reaches.
type Entry struct {
	// Name is the HLSL name of the entry point.
	Name string
	// Stage is its pipeline stage.
	Stage ir.Stage
	// Code is the module in little-endian words.
	Code []byte
}

// Result is the output of Emit.
type Result struct {
	// Entries are in module order.
	Entries []Entry
}

// ErrUnsupported is matched (errors.Is) by errors for IR constructs this back end cannot express.
var ErrUnsupported = errors.New("spirv: unsupported construct")

// Codes of the errors Emit returns.
const (
	// CodeInvalid is a module the verifier rejects, an option out of range or a limit of this back end.
	CodeInvalid diag.Code = "OSH5001"
	// CodeUnsupported is a construct SPIR-V cannot express (or this back end does not yet).
	CodeUnsupported = diag.CodeLowerUnsupported
	// CodeInternal is a defect in this back end.
	CodeInternal = diag.CodeInternal
)

// Error is a failure to emit, in the one shape every back end uses. Func names the function being emitted,
// if any; Pos is the HLSL position of the construct when the IR carries one. An error with Code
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

// Error implements error: "spirv: file:line:col: OSHnnnn: @func: message", leaving out what is unknown.
func (e *Error) Error() string {
	var sb strings.Builder
	sb.WriteString("spirv: ")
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

// maxIDs is the Vulkan limit on SPIR-V result ids.
const maxIDs = 4194303

type ptrKey struct {
	t     *ir.Type
	block bool
}

type emitter struct {
	memberDec map[[2]uint32]bool // block member decorations already written (see blockMembers)
	m         *ir.Module
	ts        *ir.Types
	opt       Options
	only      *ir.EntryPoint // the entry point this module holds
	ver       uint32
	err       error

	next uint32
	caps map[uint32]bool
	exts map[string]bool

	entries, modes, debug, annot, types, funcs []uint32

	glsl     uint32
	tyID     map[*ir.Type]uint32
	blockTy  map[*ir.Type]uint32
	ptrTy    map[ptrKey]uint32
	simgTy   map[uint32]uint32
	fnTy     map[string]uint32
	constID  map[string]uint32
	globalID map[*ir.Global]uint32
	specID   map[*ir.SpecConst]uint32
	vmm      bool // Vulkan memory model
	// wide maps a storage buffer used by 64-bit word-pair atomics to its second variable: the same binding
	// seen as an array of 64-bit integers (SPIR-V cannot reinterpret a pointer), and wideOrder lists them in
	// module order.
	wide      map[*ir.Global]*ir.Global
	wideOrder []*ir.Global

	fs   *fstate
	fids map[*ir.Func]uint32
	ds   *debugState
}

func (e *emitter) fail(pos ir.Pos, format string, a ...any) {
	if e.err == nil {
		fn := ""
		if e.fs != nil {
			fn = e.fs.f.Name
		}
		e.err = &Error{Code: CodeInvalid, Func: fn, Pos: pos, Msg: fmt.Sprintf(format, a...)}
	}
}

func (e *emitter) unsupported(pos ir.Pos, format string, a ...any) {
	if e.err == nil {
		e.fail(pos, format, a...)
		e.err.(*Error).Code = CodeUnsupported
	}
}

func (e *emitter) newID() uint32 {
	e.next++
	if e.next > maxIDs {
		e.fail(ir.Pos{}, "module needs more than %d ids", maxIDs)
		e.next = 1
	}
	return e.next
}

func (e *emitter) cap(c ...uint32) {
	for _, x := range c {
		e.caps[x] = true
	}
}

func (e *emitter) ext(name string) { e.exts[name] = true }

func put(sec *[]uint32, o op, words ...uint32) {
	*sec = append(*sec, uint32(len(words)+1)<<16|uint32(o))
	*sec = append(*sec, words...)
}

func strWords(s string) []uint32 {
	b := append([]byte(s), 0)
	for len(b)%4 != 0 {
		b = append(b, 0)
	}
	w := make([]uint32, len(b)/4)
	for i := range w {
		w[i] = binary.LittleEndian.Uint32(b[4*i:])
	}
	return w
}

// Emit compiles the module's entry points to SPIR-V, one module per entry point. The module is verified first; a verification failure is returned as the *ir.VerifyError.
// A construct the back end cannot express fails with an *Error that matches ErrUnsupported.
func Emit(m *ir.Module, opt Options) (*Result, error) {
	if m == nil {
		return nil, &Error{Code: CodeInvalid, Msg: "nil module"}
	}
	if err := ir.Verify(m); err != nil {
		return nil, err
	}
	if opt.Version == 0 {
		opt.Version = V15
	}
	if opt.Version < V13 || opt.Version > V16 || opt.Version&0xff != 0 {
		return nil, &Error{Code: CodeInvalid, Msg: fmt.Sprintf("unsupported SPIR-V version %#x (1.3 to 1.6)", uint32(opt.Version))}
	}
	var res Result
	for _, en := range m.Entries {
		if opt.EntryPoint != "" && en.Name != opt.EntryPoint {
			continue
		}
		code, err := emitEntry(m, opt, en)
		if err != nil {
			return nil, err
		}
		res.Entries = append(res.Entries, Entry{Name: en.Name, Stage: en.Stage, Code: code})
	}
	if len(res.Entries) == 0 {
		if opt.EntryPoint != "" {
			return nil, &Error{Code: CodeInvalid, Msg: fmt.Sprintf("no entry point named %q", opt.EntryPoint)}
		}
		return nil, &Error{Code: CodeInvalid, Msg: "module has no entry points"}
	}
	return &res, nil
}

// emitEntry writes the module of one entry point.
func emitEntry(m *ir.Module, opt Options, en *ir.EntryPoint) ([]byte, error) {
	e := &emitter{m: m, ts: m.Types, opt: opt, ver: uint32(opt.Version), only: en,
		caps: map[uint32]bool{capShader: true}, exts: map[string]bool{},
		tyID: map[*ir.Type]uint32{}, blockTy: map[*ir.Type]uint32{}, ptrTy: map[ptrKey]uint32{}, simgTy: map[uint32]uint32{},
		fnTy: map[string]uint32{}, constID: map[string]uint32{}, globalID: map[*ir.Global]uint32{}, specID: map[*ir.SpecConst]uint32{}}
	out := e.run()
	if e.err != nil {
		return nil, e.err
	}
	return out, nil
}

// reach computes, for the chosen entry points, the functions they call (callees first) and the globals
// used, in module order.
func (e *emitter) reach(entries []*ir.EntryPoint) (funcs []*ir.Func, globals map[*ir.Global]bool) {
	globals = map[*ir.Global]bool{}
	done := map[*ir.Func]bool{}
	type fr struct {
		f    *ir.Func
		next int
		cal  []*ir.Func
	}
	callees := func(f *ir.Func) []*ir.Func {
		var out []*ir.Func
		for _, b := range f.Blocks {
			for _, in := range b.Insts {
				if in.Op == ir.OpCall {
					out = append(out, in.Callee)
				}
				for _, a := range in.Args {
					if g, ok := a.(*ir.Global); ok {
						globals[g] = true
					}
				}
			}
		}
		return out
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
			funcs = append(funcs, top.f)
			st = st[:len(st)-1]
		}
	}
	return funcs, globals
}

func (e *emitter) run() []byte {
	entries := []*ir.EntryPoint{e.only}
	funcs, used := e.reach(entries)
	for _, f := range funcs {
		for _, b := range f.Blocks {
			for _, in := range b.Insts {
				switch in.Op {
				case ir.OpCoopLoad, ir.OpCoopStore, ir.OpCoopMulAdd, ir.OpCoopLength:
					e.vmm = true
				}
				if in.Ty != nil && in.Ty.Kind == ir.KCoop {
					e.vmm = true
				}
			}
		}
	}
	// globals, in module order
	for _, g := range e.m.Globals {
		if used[g] {
			e.globalVar(g)
		}
	}
	e.wideViews(funcs)
	// functions are emitted callee first; a function's id exists before its body so calls can name it
	fids := map[*ir.Func]uint32{}
	e.fids = fids
	for _, f := range funcs {
		fids[f] = e.newID()
	}
	for _, f := range funcs {
		e.function(f, fids)
		if e.err != nil {
			return nil
		}
	}
	// entry points
	for _, en := range entries {
		e.entryPoint(en, fids[en.Func], used)
	}
	if e.err != nil {
		return nil
	}
	return e.assemble()
}

func (e *emitter) assemble() []byte {
	e.finishDebug()
	var w []uint32
	capList := make([]int, 0, len(e.caps))
	for c := range e.caps {
		capList = append(capList, int(c))
	}
	sort.Ints(capList)
	for _, c := range capList {
		put(&w, opCapability, uint32(c))
	}
	exts := make([]string, 0, len(e.exts))
	for x := range e.exts {
		exts = append(exts, x)
	}
	sort.Strings(exts)
	for _, x := range exts {
		put(&w, opExtension, strWords(x)...)
	}
	if e.glsl != 0 {
		put(&w, opExtInstImport, append([]uint32{e.glsl}, strWords("GLSL.std.450")...)...)
	}
	if e.ds != nil && e.ds.ext != 0 {
		put(&w, opExtInstImport, append([]uint32{e.ds.ext}, strWords("NonSemantic.Shader.DebugInfo.100")...)...)
	}
	mm := uint32(1) // GLSL450
	if e.vmm {
		mm = 3 // Vulkan
	}
	put(&w, opMemoryModel, 0, mm)
	w = append(w, e.entries...)
	w = append(w, e.modes...)
	if e.ds != nil {
		w = append(w, e.ds.str...)
	}
	w = append(w, e.debug...)
	w = append(w, e.annot...)
	w = append(w, e.types...)
	if e.ds != nil {
		w = append(w, e.ds.global...)
	}
	w = append(w, e.funcs...)
	hdr := []uint32{0x07230203, e.ver, 0, e.next + 1, 0}
	all := append(hdr, w...)
	out := make([]byte, 4*len(all))
	for i, x := range all {
		binary.LittleEndian.PutUint32(out[4*i:], x)
	}
	return out
}

func (e *emitter) name(id uint32, s string) {
	if !e.opt.DropNames && s != "" {
		put(&e.debug, opName, append([]uint32{id}, strWords(s)...)...)
	}
}

func (e *emitter) decorate(id uint32, dec uint32, args ...uint32) {
	put(&e.annot, opDecorate, append([]uint32{id, dec}, args...)...)
}

func (e *emitter) glslID() uint32 {
	if e.glsl == 0 {
		e.glsl = e.newID()
	}
	return e.glsl
}

// ---- constants ----

func (e *emitter) u32(v uint32) uint32 { return e.scalar(e.ts.U32, uint64(v)) }
func (e *emitter) i32(v int32) uint32  { return e.scalar(e.ts.I32, uint64(uint32(v))) }

func (e *emitter) scalar(t *ir.Type, bits uint64) uint32 {
	tid := e.typ(t)
	key := "s" + strconv.Itoa(int(tid)) + ":" + strconv.FormatUint(bits, 16)
	if id, ok := e.constID[key]; ok {
		return id
	}
	id := e.newID()
	switch t.Kind {
	case ir.KBool:
		if bits != 0 {
			put(&e.types, opConstantTrue, tid, id)
		} else {
			put(&e.types, opConstantFalse, tid, id)
		}
	default:
		var words []uint32
		if t.Width == 64 {
			words = []uint32{uint32(bits), uint32(bits >> 32)}
		} else {
			v := uint32(bits)
			if t.Kind == ir.KInt && t.Signed && t.Width < 32 {
				shift := uint(32 - t.Width)
				v = uint32(int32(v<<shift) >> shift) // sign-extend small signed literals (SPIR-V 2.2.1)
			}
			words = []uint32{v}
		}
		put(&e.types, opConstant, append([]uint32{tid, id}, words...)...)
	}
	e.constID[key] = id
	return id
}

func (e *emitter) composite(t *ir.Type, elems []uint32) uint32 {
	tid := e.typ(t)
	var kb strings.Builder
	kb.WriteString("c" + strconv.Itoa(int(tid)))
	for _, x := range elems {
		kb.WriteString("," + strconv.Itoa(int(x)))
	}
	if id, ok := e.constID[kb.String()]; ok {
		return id
	}
	id := e.newID()
	put(&e.types, opConstantComposite, append([]uint32{tid, id}, elems...)...)
	e.constID[kb.String()] = id
	return id
}

func (e *emitter) special(kind string, o op, t *ir.Type) uint32 {
	tid := e.typ(t)
	key := kind + strconv.Itoa(int(tid))
	if id, ok := e.constID[key]; ok {
		return id
	}
	id := e.newID()
	put(&e.types, o, tid, id)
	e.constID[key] = id
	return id
}

// splat returns a constant of the scalar or vector type t whose every component has the given bits.
func (e *emitter) splat(t *ir.Type, bits uint64) uint32 {
	if t.Kind == ir.KVector {
		s := e.scalar(t.Elem, bits)
		el := make([]uint32, t.N)
		for i := range el {
			el[i] = s
		}
		return e.composite(t, el)
	}
	return e.scalar(t, bits)
}

func (e *emitter) constant(c *ir.Const) uint32 {
	switch c.Kind {
	case ir.ConstNull:
		return e.special("n", opConstantNull, c.Ty)
	case ir.ConstUndef:
		return e.special("u", opUndef, c.Ty)
	case ir.ConstScalar:
		return e.scalar(c.Ty, c.Bits)
	}
	if c.Ty.Kind == ir.KMatrix {
		var el []uint32
		for _, x := range c.Elems {
			el = append(el, e.constant(x))
		}
		switch {
		case c.Ty.Rows == 1 && c.Ty.Cols == 1, c.Ty.Rows == 1:
			return el[0] // the single row is the whole vector (or scalar)
		case c.Ty.Cols == 1:
			return e.composite(e.mapMat(c.Ty), el)
		}
		return e.composite(c.Ty, el)
	}
	el := make([]uint32, len(c.Elems))
	for i, x := range c.Elems {
		el[i] = e.constant(x)
	}
	return e.composite(c.Ty, el)
}

// mapMat is the IR type that holds the SPIR-V representation of a degenerate matrix.
func (e *emitter) mapMat(t *ir.Type) *ir.Type {
	switch {
	case t.Rows == 1 && t.Cols == 1:
		return t.Elem
	case t.Rows == 1:
		return e.ts.Vector(t.Elem, t.Cols)
	case t.Cols == 1:
		return e.ts.Vector(t.Elem, t.Rows)
	}
	return t
}

func (e *emitter) spec(s *ir.SpecConst) uint32 {
	if id, ok := e.specID[s]; ok {
		return id
	}
	tid := e.typ(s.Ty)
	id := e.newID()
	switch {
	case s.Ty.Kind == ir.KBool && s.Default != 0:
		put(&e.types, opSpecConstantTrue, tid, id)
	case s.Ty.Kind == ir.KBool:
		put(&e.types, opSpecConstantFalse, tid, id)
	default:
		put(&e.types, opSpecConstant, tid, id, uint32(s.Default))
	}
	e.decorate(id, decSpecId, s.ID)
	e.name(id, s.Name)
	e.specID[s] = id
	return id
}

// wideViews declares, for each storage buffer that 64-bit word-pair atomics reach, a second variable at the
// same binding whose block is an array of 64-bit integers, and marks both Aliased (SPIR-V 2.18.2: two
// variables of one binding may overlap).
func (e *emitter) wideViews(funcs []*ir.Func) {
	for _, f := range funcs {
		for _, b := range f.Blocks {
			for _, in := range b.Insts {
				if !in.WideAtomic() {
					continue
				}
				g, _ := wideRoot(in)
				if g == nil {
					e.unsupported(in.Pos, "a 64-bit atomic on a byte-address buffer needs the buffer itself, not one passed to a function")
					return
				}
				if e.wide[g] != nil {
					continue
				}
				blk := e.ts.Struct("type.RWByteAddressBuffer.wide", []ir.Member{{Name: "data", Type: e.ts.Array(e.ts.U64, 0, 8), Offset: 0}}, true, 0)
				v := &ir.Global{Name: g.Name + "_wide", Space: ir.SpaceStorage, Pointee: blk, Ptr: e.ts.Pointer(ir.SpaceStorage, blk),
					Set: g.Set, Binding: g.Binding, Location: -1}
				e.globalVar(v)
				e.decorate(e.globalID[g], decAliased)
				e.decorate(e.globalID[v], decAliased)
				if e.wide == nil {
					e.wide = map[*ir.Global]*ir.Global{}
				}
				e.wide[g] = v
				e.wideOrder = append(e.wideOrder, g)
			}
		}
	}
}

// wideRoot returns the buffer a word-pair atomic addresses and the word index it starts at.
func wideRoot(in *ir.Inst) (*ir.Global, ir.Value) {
	ch, ok := in.Args[0].(*ir.Inst)
	if !ok || ch.Op != ir.OpAccessChain || len(ch.Args) != 3 {
		return nil, nil
	}
	g, ok := ch.Args[0].(*ir.Global)
	if !ok || g.Space != ir.SpaceStorage {
		return nil, nil
	}
	return g, ch.Args[2]
}
