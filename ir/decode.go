package ir

import (
	"fmt"
	"io"
)

// DecodeError describes malformed binary input. It wraps ErrFormat.
type DecodeError struct {
	Offset int // byte offset where the problem was found
	Msg    string
}

// Error implements error: it describes what went wrong.
func (e *DecodeError) Error() string {
	return fmt.Sprintf("ir: decode at byte %d: %s", e.Offset, e.Msg)
}

// Unwrap returns ErrFormat.
func (e *DecodeError) Unwrap() error { return ErrFormat }

// Decode reads a binary module with default Limits. See DecodeWith.
func Decode(data []byte) (*Module, error) { return DecodeWith(data, Limits{}) }

// DecodeFrom reads all of r (at most 1<<30 bytes) and decodes it.
func DecodeFrom(r io.Reader, lim Limits) (*Module, error) {
	data, err := io.ReadAll(io.LimitReader(r, 1<<30+1))
	if err != nil {
		return nil, err
	}
	if len(data) > 1<<30 {
		return nil, &DecodeError{Msg: "input larger than 1 GiB"}
	}
	return DecodeWith(data, lim)
}

// DecodeWith reads a binary module written by Encode. The input is untrusted: every count is checked
// against the bytes that remain and against lim before anything is allocated for it, nothing recurses
// on the data, and the decoded module is verified with lim before it is returned. A malformed input
// gives a *DecodeError (errors.Is(err, ErrFormat)); a well-formed one that is not a valid module gives
// the verifier's error. A newer format version gives ErrVersion. Decode never panics.
func DecodeWith(data []byte, lim Limits) (*Module, error) {
	lim = lim.withDefaults()
	d := &decoder{b: data, lim: lim}
	m := d.run()
	if d.err != nil {
		return nil, d.err
	}
	if err := VerifyWith(m, lim); err != nil {
		return nil, fmt.Errorf("ir: decoded module is invalid: %w", err)
	}
	return m, nil
}

type decoder struct {
	b   []byte
	i   int
	lim Limits
	err error
	ver uint64 // binary format version

	m      *Module
	strs   []string
	consts []*Const
	debug  bool
}

func (d *decoder) fail(f string, a ...any) {
	if d.err == nil {
		d.err = &DecodeError{Offset: d.i, Msg: fmt.Sprintf(f, a...)}
	}
}

func (d *decoder) left() int { return len(d.b) - d.i }

func (d *decoder) u() uint64 {
	if d.err != nil {
		return 0
	}
	var v uint64
	for s := uint(0); s < 70; s += 7 {
		if d.i >= len(d.b) {
			d.fail("unexpected end of input")
			return 0
		}
		c := d.b[d.i]
		d.i++
		if s == 63 && c > 1 {
			d.fail("varint overflows 64 bits")
			return 0
		}
		v |= uint64(c&0x7f) << s
		if c < 0x80 {
			return v
		}
	}
	d.fail("varint too long")
	return 0
}

func (d *decoder) s() int64 {
	v := d.u()
	return int64(v>>1) ^ -int64(v&1)
}

// small reads an unsigned value that must be below max.
func (d *decoder) small(what string, max int) int {
	v := d.u()
	if d.err != nil {
		return 0
	}
	if v >= uint64(max) {
		d.fail("%s %d out of range (limit %d)", what, v, max)
		return 0
	}
	return int(v)
}

// count reads an element count: at most limit, and at most the remaining bytes divided by minBytes.
func (d *decoder) count(what string, limit, minBytes int) int {
	v := d.u()
	if d.err != nil {
		return 0
	}
	if v > uint64(limit) || v > uint64(d.left()/minBytes) {
		d.fail("%s count %d is more than the limit or the input can hold", what, v)
		return 0
	}
	return int(v)
}

func (d *decoder) byte() byte {
	if d.err != nil {
		return 0
	}
	if d.i >= len(d.b) {
		d.fail("unexpected end of input")
		return 0
	}
	c := d.b[d.i]
	d.i++
	return c
}

func (d *decoder) int(what string) int {
	v := d.s()
	if d.err == nil && (v < -1<<31 || v > 1<<31-1) {
		d.fail("%s %d out of range", what, v)
		return 0
	}
	return int(v)
}

func (d *decoder) str() string {
	i := d.small("string", len(d.strs))
	if d.err != nil {
		return ""
	}
	return d.strs[i]
}

func (d *decoder) typ(known int) *Type {
	i := d.small("type", known)
	if d.err != nil {
		return nil
	}
	return d.m.Types.all[i]
}

func (d *decoder) run() *Module {
	if len(d.b) < len(binMagic) || string(d.b[:len(binMagic)]) != binMagic {
		d.fail("missing magic %q", binMagic)
		return nil
	}
	d.i = len(binMagic)
	v := d.u()
	if d.err == nil && v != binVersion && v != 1 {
		d.err = fmt.Errorf("%w: %d (this reader supports 1 and %d)", ErrVersion, v, binVersion)
		return nil
	}
	d.ver = v
	flags := d.u()
	if flags&^binFlagDebug != 0 {
		d.fail("unknown flags %#x", flags)
	}
	d.debug = flags&binFlagDebug != 0
	n := d.count("string", 1<<24, 1)
	d.strs = make([]string, 1, n+1)
	for k := 0; k < n && d.err == nil; k++ {
		l := d.count("string length", 1<<24, 1)
		if d.err != nil {
			break
		}
		d.strs = append(d.strs, string(d.b[d.i:d.i+l]))
		d.i += l
	}
	if d.err != nil {
		return nil
	}
	d.m = NewModule()
	d.types()
	d.constPool()
	d.module()
	if d.err == nil && d.left() != 0 {
		d.fail("%d trailing bytes", d.left())
	}
	if d.err != nil {
		return nil
	}
	return d.m
}

func (d *decoder) types() {
	ts := d.m.Types
	n := d.count("type", DefaultMaxTypes-firstEncodedType, 2)
	for k := 0; k < n && d.err == nil; k++ {
		known := len(ts.all)
		kind := Kind(d.small("type kind", int(KCoop)+1))
		var t *Type
		switch kind {
		case KVector:
			e := d.typ(known)
			t = ts.Vector(e, d.small("vector size", 5))
		case KMatrix:
			e := d.typ(known)
			r := d.small("rows", 5)
			t = ts.Matrix(e, r, d.small("columns", 5))
		case KArray:
			e := d.typ(known)
			cnt := d.small("array length", 1<<31)
			t = ts.Array(e, cnt, d.small("array stride", 1<<31))
		case KStruct:
			name := d.str()
			layout := d.small("struct flags", 2) == 1
			size := d.small("struct size", 1<<31)
			nf := d.count("struct field", 1<<16, 5)
			fields := make([]Member, 0, nf)
			for j := 0; j < nf && d.err == nil; j++ {
				var m Member
				m.Name = d.str()
				m.Type = d.typ(known)
				m.Offset = d.int("offset")
				mf := d.small("member flags", 4)
				m.RowMajor, m.Relaxed = mf&1 != 0, mf&2 != 0
				m.MatrixStride = d.small("matrix stride", 1<<31)
				fields = append(fields, m)
			}
			if d.err == nil {
				t = ts.Struct(name, fields, layout, size)
			}
		case KPointer:
			sp := d.small("address space", int(numSpaces))
			t = ts.Pointer(Space(sp), d.typ(known))
		case KImage:
			var desc ImageDesc
			desc.Sampled = d.typ(known)
			desc.Dim = Dim(d.small("dimension", int(numDims)))
			f := d.small("image flags", 16)
			desc.Depth, desc.Arrayed, desc.MS, desc.Storage = f&1 != 0, f&2 != 0, f&4 != 0, f&8 != 0
			desc.Format = d.str()
			if d.err == nil {
				t = ts.Image(desc)
			}
		case KSampler:
			t = ts.Sampler(d.small("sampler flags", 2) == 1)
		case KCoop:
			e := d.typ(known)
			r := d.small("rows", 1025)
			c := d.small("columns", 1025)
			t = ts.Coop(e, r, c, CoopUse(d.small("cooperative matrix use", int(numCoopUses))))
		default:
			d.fail("type kind %d cannot be encoded", kind)
		}
		if d.err != nil {
			return
		}
		if t == nil || t.bad() || t.id != known {
			d.fail("type %d is invalid or not in canonical order", known)
			return
		}
	}
}

func (d *decoder) constPool() {
	n := d.count("constant", 1<<24, 2)
	d.consts = make([]*Const, 0, n)
	for k := 0; k < n && d.err == nil; k++ {
		kind := ConstKind(d.small("constant kind", int(ConstUndef)+1))
		ty := d.typ(len(d.m.Types.all))
		c := &Const{Ty: ty, Kind: kind}
		switch kind {
		case ConstScalar:
			c.Bits = d.u()
		case ConstComposite:
			ne := d.count("constant element", 1<<16, 1)
			c.Elems = make([]*Const, 0, ne)
			for j := 0; j < ne && d.err == nil; j++ {
				c.Elems = append(c.Elems, d.constAt(k))
			}
		}
		d.consts = append(d.consts, c)
	}
}

func (d *decoder) constAt(limit int) *Const {
	i := d.small("constant", limit)
	if d.err != nil {
		return nil
	}
	return d.consts[i]
}

func (d *decoder) module() {
	m, lim := d.m, d.lim
	nt := len(m.Types.all)
	for k, n := 0, d.count("specialization constant", 1<<16, 4); k < n && d.err == nil; k++ {
		id := d.u()
		name := d.str()
		ty := d.typ(nt)
		def := d.u()
		if d.err == nil {
			if id > 1<<32-1 {
				d.fail("specialization id %d out of range", id)
				return
			}
			m.Specs = append(m.Specs, &SpecConst{ID: uint32(id), Name: name, Ty: ty, Default: def})
		}
	}
	for k, n := 0, d.count("global", lim.MaxGlobals, 10); k < n && d.err == nil; k++ {
		g := &Global{Name: d.str()}
		g.Space = Space(d.small("address space", int(numSpaces)))
		g.Pointee = d.typ(nt)
		g.Set, g.Binding, g.Location, g.Component = d.int("set"), d.int("binding"), d.int("location"), d.int("component")
		g.BuiltIn = BuiltIn(d.small("built-in", int(numBuiltIns)))
		f := d.small("global flags", 256)
		g.Flat, g.NoPerspective, g.Centroid, g.Sample, g.Invariant = f&1 != 0, f&2 != 0, f&4 != 0, f&8 != 0, f&16 != 0
		g.NonWritable, g.NonReadable, g.Counter = f&32 != 0, f&64 != 0, f&128 != 0
		g.ImageFormat = d.str()
		if d.ver >= 2 {
			g.TexelComponents = d.small("texel components", 5)
			g.Semantic = d.str()
			g.SemanticIndex = d.small("semantic index", 1<<20)
		}
		if ci := d.u(); ci != 0 && d.err == nil {
			if ci-1 >= uint64(len(d.consts)) {
				d.fail("constant %d out of range", ci-1)
				return
			}
			g.Init = d.consts[ci-1]
		}
		if d.err != nil {
			return
		}
		g.Ptr = m.Types.Pointer(g.Space, g.Pointee)
		if g.Ptr.bad() {
			d.fail("global %q has a pointee that cannot be pointed to", g.Name)
			return
		}
		m.Globals = append(m.Globals, g)
	}
	nf := d.count("function", lim.MaxFuncs, 4)
	for k := 0; k < nf && d.err == nil; k++ {
		f := &Func{Name: d.str(), Mod: m}
		f.Ret = d.typ(nt)
		np := d.count("parameter", lim.MaxOperands, 2)
		for j := 0; j < np && d.err == nil; j++ {
			p := &Param{Name: d.str(), Index: j}
			p.Ty = d.typ(nt)
			f.Params = append(f.Params, p)
		}
		m.Funcs = append(m.Funcs, f)
	}
	total := 0
	for _, f := range m.Funcs {
		if d.err != nil {
			return
		}
		d.function(f, &total)
	}
	for k, n := 0, d.count("entry point", lim.MaxFuncs, 7); k < n && d.err == nil; k++ {
		e := &EntryPoint{Name: d.str()}
		e.Stage = Stage(d.small("stage", int(numStages)))
		fi := d.small("function", len(m.Funcs))
		for j := range e.WorkgroupSize {
			e.WorkgroupSize[j] = d.int("workgroup size")
		}
		f := d.small("entry flags", 4)
		e.EarlyFragmentTests, e.FullSubgroups = f&1 != 0, f&2 != 0
		e.Depth = DepthMode(d.small("depth mode", int(numDepthModes)))
		if d.err == nil {
			e.Func = m.Funcs[fi]
			m.Entries = append(m.Entries, e)
		}
	}
}

func (d *decoder) pos() Pos {
	file := d.str()
	line := d.small("line", 1<<31)
	col := d.small("column", 1<<31)
	return Pos{File: file, Line: line, Col: col}
}

func (d *decoder) function(f *Func, total *int) {
	m, lim := d.m, d.lim
	if d.debug {
		f.Pos = d.pos()
	}
	nb := d.count("block", lim.MaxBlocks, 6)
	if d.err != nil {
		return
	}
	type pending struct{ merge, cont, n int }
	pend := make([]pending, nb)
	f.Blocks = make([]*Block, nb)
	ninst := 0
	for bi := 0; bi < nb && d.err == nil; bi++ {
		b := &Block{Name: d.str(), Func: f}
		st := d.small("block structure", 3)
		h := d.small("hint", int(numHints))
		b.Structure, b.Hint = Structure(st), Hint(h)
		pend[bi].merge = d.small("merge block", nb+1)
		pend[bi].cont = d.small("continue block", nb+1)
		pend[bi].n = d.count("instruction", lim.MaxInsts, 0+1)
		ninst += pend[bi].n
		if ninst > lim.MaxInsts || *total+ninst > lim.MaxInsts {
			d.fail("more than %d instructions", lim.MaxInsts)
		}
		f.Blocks[bi] = b
	}
	if d.err != nil {
		return
	}
	if ninst > d.left()/8 {
		d.fail("%d instructions cannot fit in the remaining input", ninst)
		return
	}
	*total += ninst
	for bi, b := range f.Blocks {
		if pend[bi].merge > 0 {
			b.Merge = f.Blocks[pend[bi].merge-1]
		}
		if pend[bi].cont > 0 {
			b.Continue = f.Blocks[pend[bi].cont-1]
		}
	}
	all := make([]*Inst, 0, ninst)
	backing := make([]Inst, ninst)
	for bi, b := range f.Blocks {
		b.Insts = make([]*Inst, pend[bi].n)
		for k := range b.Insts {
			in := &backing[len(all)]
			in.Block = b
			b.Insts[k] = in
			all = append(all, in)
		}
	}
	nt := len(m.Types.all)
	for _, in := range all {
		if d.err != nil {
			return
		}
		op := d.small("opcode", int(numOps))
		if d.err == nil && op == 0 {
			d.fail("invalid opcode")
		}
		in.Op = Op(op)
		in.Kind = d.byte()
		in.Ty = d.typ(nt)
		fl := d.byte()
		in.Precise, in.NonUniform, in.Relaxed = fl&1 != 0, fl&2 != 0, fl&16 != 0
		if fl&^31 != 0 || (!d.debug && fl&12 != 0) {
			d.fail("bad instruction flags %#x", fl)
		}
		na := d.count("operand", lim.MaxOperands, 1)
		in.Args = make([]Value, 0, na)
		for j := 0; j < na && d.err == nil; j++ {
			in.Args = append(in.Args, d.ref(f, all))
		}
		ni := d.count("immediate", lim.MaxOperands, 1)
		in.Imm = make([]int64, 0, ni)
		for j := 0; j < ni && d.err == nil; j++ {
			in.Imm = append(in.Imm, d.s())
		}
		ntg := d.count("target", lim.MaxOperands, 1)
		in.Targets = make([]*Block, 0, ntg)
		for j := 0; j < ntg && d.err == nil; j++ {
			in.Targets = append(in.Targets, f.Blocks[d.small("target block", nb)])
		}
		if c := d.small("callee", len(m.Funcs)+1); c > 0 && d.err == nil {
			in.Callee = m.Funcs[c-1]
		}
		if fl&4 != 0 {
			in.Name = d.str()
		}
		if fl&8 != 0 {
			in.Pos = d.pos()
		}
		if len(in.Args) == 0 {
			in.Args = nil
		}
		if len(in.Imm) == 0 {
			in.Imm = nil
		}
		if len(in.Targets) == 0 {
			in.Targets = nil
		}
	}
}

func (d *decoder) ref(f *Func, all []*Inst) Value {
	v := d.u()
	if d.err != nil {
		return nil
	}
	idx := v >> refBits
	var lim int
	switch v & (1<<refBits - 1) {
	case refConst:
		lim = len(d.consts)
	case refSpec:
		lim = len(d.m.Specs)
	case refParam:
		lim = len(f.Params)
	case refGlobal:
		lim = len(d.m.Globals)
	case refInst:
		lim = len(all)
	default:
		d.fail("bad operand tag %d", v&(1<<refBits-1))
		return nil
	}
	if idx >= uint64(lim) {
		d.fail("operand index %d out of range (%d)", idx, lim)
		return nil
	}
	switch v & (1<<refBits - 1) {
	case refConst:
		return d.consts[idx]
	case refSpec:
		return d.m.Specs[idx]
	case refParam:
		return f.Params[idx]
	case refGlobal:
		return d.m.Globals[idx]
	}
	return all[idx]
}
