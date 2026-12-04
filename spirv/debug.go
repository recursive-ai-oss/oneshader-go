package spirv

import (
	"strconv"
	"unicode/utf8"

	"recursiveai.org/go/oneshader/ir"
)

// DebugLevel says how much source information the module carries.
type DebugLevel uint8

// Debug levels.
const (
	// DebugNone emits no source information.
	DebugNone DebugLevel = iota
	// DebugLines emits OpString, OpSource and OpLine.
	DebugLines
	// DebugFull adds the NonSemantic.Shader.DebugInfo.100 description of functions, parameters and locals.
	DebugFull
)

// Source is the text of one source file; Name is the file name the IR positions carry.
type Source struct {
	// Name is the file name recorded in the debug information.
	Name string
	// Text is the file contents.
	Text []byte
}

const (
	opSourceContinued op = 2
	opSource          op = 3
	opString          op = 7
	opLine            op = 8

	// Instruction numbers of NonSemantic.Shader.DebugInfo.100.
	diInfoNone      = 0
	diCompUnit      = 1
	diTypeBasic     = 2
	diTypeVector    = 6
	diTypeFunction  = 8
	diFunction      = 20
	diScope         = 23
	diLocalVariable = 26
	diDeclare       = 28
	diValue         = 29
	diExpression    = 31
	diInlinedAt     = 25
	diSource        = 35
	diLine          = 103
	diFuncDef       = 101
	diSourceCont    = 102

	sourceLangHLSL = 5
	// maxStringBytes keeps one OpString or OpSource literal well inside the 65535-word instruction limit.
	maxStringBytes = 60000
)

// debugState is the emitter's source-information bookkeeping.
type debugState struct {
	str    []uint32 // OpString, OpSource, OpSourceContinued: before OpName
	global []uint32 // DebugInfo declarations: after the types, before the functions
	ext    uint32   // the extended instruction set id, 0 until first needed
	files  map[string]uint32
	order  []string
	srcID  map[string]uint32
	cu     uint32
	voidT  uint32
	none   uint32
	expr   uint32
	types  map[*ir.Type]uint32
	inl    map[*ir.InlineSite]uint32
	inlFn  map[*ir.InlineSite]uint32
	callee map[string]uint32
}

func (e *emitter) dbg() *debugState {
	if e.ds == nil {
		e.ds = &debugState{files: map[string]uint32{}, srcID: map[string]uint32{}, types: map[*ir.Type]uint32{}}
	}
	return e.ds
}

// mainFile is the name of the first source, which positions without a file belong to.
func (e *emitter) mainFile() string {
	if len(e.opt.Sources) > 0 {
		return e.opt.Sources[0].Name
	}
	return ""
}

// shown is the file name debug information carries.
func (e *emitter) shown(name string) string {
	if e.opt.FileName != nil {
		return e.opt.FileName(name)
	}
	return name
}

// fileID returns the OpString id of a source file name, creating it on first use.
func (e *emitter) fileID(name string) uint32 {
	if name == "" {
		name = e.mainFile()
	}
	d := e.dbg()
	if id, ok := d.files[name]; ok {
		return id
	}
	id := e.newID()
	d.files[name] = id
	d.order = append(d.order, name)
	put(&d.str, opString, append([]uint32{id}, strWords(e.shown(name))...)...)
	return id
}

// sourceText returns the text of a named source, nil when the caller did not supply it.
func (e *emitter) sourceText(name string) []byte {
	for _, s := range e.opt.Sources {
		if s.Name == name {
			return s.Text
		}
	}
	return nil
}

// cleanText cuts a text into literals SPIR-V can hold: no NUL, no split rune, each under maxStringBytes.
func cleanText(b []byte) []string {
	var out []string
	for len(b) > 0 {
		n := len(b)
		if n > maxStringBytes {
			n = maxStringBytes
			for n > 0 && !utf8.RuneStart(b[n]) {
				n--
			}
		}
		chunk := make([]byte, n)
		for i, c := range b[:n] {
			if c == 0 {
				c = ' '
			}
			chunk[i] = c
		}
		out = append(out, string(chunk))
		b = b[n:]
	}
	return out
}

// finishDebug writes OpSource for every file that positions named, once all of them are known.
func (e *emitter) finishDebug() {
	d := e.ds
	if d == nil {
		return
	}
	for _, name := range d.order {
		id := d.files[name]
		chunks := cleanText(e.sourceText(name))
		if len(chunks) == 0 {
			put(&d.str, opSource, sourceLangHLSL, 600, id)
			continue
		}
		put(&d.str, opSource, append([]uint32{sourceLangHLSL, 600, id}, strWords(chunks[0])...)...)
		for _, c := range chunks[1:] {
			put(&d.str, opSourceContinued, strWords(c)...)
		}
	}
}

// line emits OpLine before an instruction whose position differs from the previous one in the block.
func (e *emitter) line(in *ir.Inst) {
	if e.opt.Debug == DebugNone || in.Pos.Line == 0 || in.Op == ir.OpPhi || in.Op == ir.OpAlloca {
		return
	}
	fs := e.fs
	if e.opt.Debug == DebugFull {
		e.debugScopeFor(in)
	}
	if in.Pos == fs.lastPos {
		return
	}
	fs.lastPos = in.Pos
	col := uint32(max(in.Pos.Col, 1))
	e.emit(opLine, e.fileID(in.Pos.File), uint32(in.Pos.Line), col)
	if e.opt.Debug == DebugFull {
		src, ln, c := e.diSourceOf(in.Pos.File), e.u32(uint32(in.Pos.Line)), e.u32(col)
		e.diBody(diLine, src, ln, ln, c, c)
	}
}

// debugScopeFor emits DebugScope when the instruction belongs to another function or inlined call than the
// previous one.
func (e *emitter) debugScopeFor(in *ir.Inst) {
	fs := e.fs
	scope, inl := fs.dfn, uint32(0)
	if in.Inlined != nil {
		scope, inl = e.inlineScope(in.Inlined)
	}
	if scope == fs.scope && inl == fs.inlined {
		return
	}
	fs.scope, fs.inlined = scope, inl
	if inl != 0 {
		e.diBody(diScope, scope, inl)
	} else {
		e.diBody(diScope, scope)
	}
}

// inlineScope returns the DebugFunction of an inlined callee and the DebugInlinedAt of its call.
func (e *emitter) inlineScope(s *ir.InlineSite) (scope, at uint32) {
	d := e.dbg()
	if id, ok := d.inl[s]; ok {
		return d.inlFn[s], id
	}
	if d.inl == nil {
		d.inl, d.inlFn = map[*ir.InlineSite]uint32{}, map[*ir.InlineSite]uint32{}
	}
	fn := e.diCallee(s)
	host := e.fs.dfn
	ops := []uint32{e.u32(uint32(max(s.CallPos.Line, 1)))}
	if s.Outer != nil {
		oscope, oat := e.inlineScope(s.Outer)
		ops = append(ops, oscope, oat)
	} else {
		ops = append(ops, host)
	}
	at = e.di(diInlinedAt, ops...)
	d.inl[s], d.inlFn[s] = at, fn
	return fn, at
}

// diCallee declares the DebugFunction of a function that was inlined away, once per name and position.
func (e *emitter) diCallee(s *ir.InlineSite) uint32 {
	d := e.dbg()
	key := s.Func + "@" + strconv.Itoa(s.FuncPos.Line) + ":" + strconv.Itoa(s.FuncPos.Col) + s.FuncPos.File
	if d.callee == nil {
		d.callee = map[string]uint32{}
	}
	if id, ok := d.callee[key]; ok {
		return id
	}
	cu := e.diUnit()
	src := e.diSourceOf(s.FuncPos.File)
	fty := e.di(diTypeFunction, e.u32(0), e.diNone())
	line, col := uint32(max(s.FuncPos.Line, 1)), uint32(max(s.FuncPos.Col, 1))
	name := e.diStr(s.Func)
	id := e.di(diFunction, name, fty, src, e.u32(line), e.u32(col), cu, name, e.u32(0), e.u32(line))
	d.callee[key] = id
	return id
}

// ---- DebugInfo.100 ----

func (e *emitter) diExt() uint32 {
	d := e.dbg()
	if d.ext == 0 {
		d.ext = e.newID()
		e.ext("SPV_KHR_non_semantic_info")
		d.voidT = e.typ(e.ts.Void)
	}
	return d.ext
}

// di appends a DebugInfo declaration to the global section and returns its id.
func (e *emitter) di(inst uint32, ops ...uint32) uint32 {
	ext := e.diExt()
	d := e.ds
	id := e.newID()
	put(&d.global, opExtInst, append([]uint32{d.voidT, id, ext, inst}, ops...)...)
	return id
}

// diBody appends a DebugInfo instruction to the function body being emitted.
func (e *emitter) diBody(inst uint32, ops ...uint32) {
	ext := e.diExt()
	e.emitR(opExtInst, e.ds.voidT, append([]uint32{ext, inst}, ops...)...)
}

func (e *emitter) diStr(s string) uint32 {
	id := e.newID()
	put(&e.dbg().str, opString, append([]uint32{id}, strWords(s)...)...)
	return id
}

func (e *emitter) diNone() uint32 {
	e.diExt()
	if e.ds.none == 0 {
		e.ds.none = e.di(diInfoNone)
	}
	return e.ds.none
}

// diSource returns the DebugSource of a file.
func (e *emitter) diSourceOf(name string) uint32 {
	if name == "" {
		name = e.mainFile()
	}
	d := e.dbg()
	if id, ok := d.srcID[name]; ok {
		return id
	}
	file := e.fileID(name)
	chunks := cleanText(e.sourceText(name))
	var id uint32
	if len(chunks) == 0 {
		id = e.di(diSource, file)
	} else {
		id = e.di(diSource, file, e.diStr(chunks[0]))
		for _, c := range chunks[1:] {
			e.di(diSourceCont, e.diStr(c))
		}
	}
	d.srcID[name] = id
	return id
}

// diUnit returns the compilation unit, which scopes every function.
func (e *emitter) diUnit() uint32 {
	d := e.dbg()
	if d.cu == 0 {
		src := e.diSourceOf("")
		d.cu = e.di(diCompUnit, e.u32(1), e.u32(5), src, e.u32(sourceLangHLSL))
	}
	return d.cu
}

func (e *emitter) diExpression() uint32 {
	d := e.dbg()
	if d.expr == 0 {
		d.expr = e.di(diExpression)
	}
	return d.expr
}

// diType describes an IR type: scalars and vectors precisely, anything else by its printed name.
func (e *emitter) diType(t *ir.Type) uint32 {
	d := e.dbg()
	if id, ok := d.types[t]; ok {
		return id
	}
	var id uint32
	switch {
	case t.Kind == ir.KVector:
		id = e.di(diTypeVector, e.diType(t.Elem), e.u32(uint32(t.N)))
	default:
		enc, size := uint32(0), uint32(0)
		switch t.Kind {
		case ir.KBool:
			enc, size = 2, 32
		case ir.KFloat:
			enc, size = 3, uint32(t.Width)
		case ir.KInt:
			enc, size = 6, uint32(t.Width)
			if t.Signed {
				enc = 4
			}
		}
		id = e.di(diTypeBasic, e.diStr(t.String()), e.u32(size), e.u32(enc), e.u32(0))
	}
	d.types[t] = id
	return id
}

// diFunction declares a function and returns its id.
func (e *emitter) diFunction(f *ir.Func) uint32 {
	cu := e.diUnit()
	src := e.diSourceOf(f.Pos.File)
	ptys := make([]uint32, 0, len(f.Params))
	for _, p := range f.Params {
		ptys = append(ptys, e.diType(derefParam(p.Ty)))
	}
	ret := e.diNone()
	if f.Ret != nil && f.Ret.Kind != ir.KVoid {
		ret = e.diType(f.Ret)
	}
	fty := e.di(diTypeFunction, append([]uint32{e.u32(0), ret}, ptys...)...)
	line := uint32(max(f.Pos.Line, 1))
	col := uint32(max(f.Pos.Col, 1))
	name := e.diStr(f.Name)
	return e.di(diFunction, name, fty, src, e.u32(line), e.u32(col), cu, name, e.u32(0), e.u32(line))
}

func derefParam(t *ir.Type) *ir.Type {
	if t.Kind == ir.KPointer {
		return t.Elem
	}
	return t
}

// diFunctionBody opens a function's scope and describes its parameters and locals. The entry block's
// variables have been emitted, so declarations may follow.
func (e *emitter) diFunctionBody(f *ir.Func, fid uint32, entry *ir.Block) {
	dfn := e.diFunction(f)
	e.fs.dfn, e.fs.scope, e.fs.inlined = dfn, dfn, 0
	e.diBody(diScope, dfn)
	e.diBody(diFuncDef, dfn, fid)
	src := e.diSourceOf(f.Pos.File)
	expr := e.diExpression()
	local := func(name string, t *ir.Type, pos ir.Pos, arg int) uint32 {
		ops := []uint32{e.diStr(name), e.diType(t), src, e.u32(uint32(max(pos.Line, 1))), e.u32(uint32(max(pos.Col, 1))), dfn, e.u32(0)}
		if arg > 0 {
			ops = append(ops, e.u32(uint32(arg)))
		}
		return e.di(diLocalVariable, ops...)
	}
	for i, p := range f.Params {
		if p.Name == "" {
			continue
		}
		lv := local(p.Name, derefParam(p.Ty), f.Pos, i+1)
		if p.Ty.Kind == ir.KPointer {
			e.diBody(diDeclare, lv, e.fs.vals[p], expr)
		} else {
			e.diBody(diValue, lv, e.fs.vals[p], expr)
		}
	}
	for _, in := range entry.Insts {
		if in.Op == ir.OpAlloca && in.Name != "" {
			e.diBody(diDeclare, local(in.Name, in.Ty.Elem, in.Pos, 0), e.fs.vals[in], expr)
		}
	}
	_ = strconv.Itoa
}
