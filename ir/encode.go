package ir

import (
	"errors"
	"fmt"
	"io"
	"strconv"
)

// Binary form constants. See the package documentation for the layout.
const (
	binMagic   = "OSIR"
	binVersion = 2

	binFlagDebug = 1 << 0 // instruction names, positions, block names and function positions are present

	refConst  = 0
	refSpec   = 1
	refParam  = 2
	refGlobal = 3
	refInst   = 4
	refBits   = 3

	firstEncodedType = 14 // the scalar types every table starts with
)

// ErrFormat is wrapped by every error Decode returns for input that is not a valid binary module.
var ErrFormat = errors.New("ir: malformed binary module")

// ErrVersion is wrapped by the error Decode returns for a binary module of an unsupported version.
var ErrVersion = errors.New("ir: unsupported binary module version")

// EncodeOptions control Encode.
type EncodeOptions struct {
	// StripDebug leaves out instruction names, source positions, block names and function positions.
	// Names of globals, parameters, functions, entry points and structs always stay: they are part of
	// the shader's interface. The zero value keeps everything.
	StripDebug bool
}

// Encode returns the binary form of m with default options. The module must pass Verify.
func Encode(m *Module) ([]byte, error) { return EncodeWith(m, EncodeOptions{}) }

// EncodeTo writes the binary form of m to w.
func EncodeTo(w io.Writer, m *Module) error {
	b, err := Encode(m)
	if err != nil {
		return err
	}
	_, err = w.Write(b)
	return err
}

// EncodeWith returns the binary form of m. It verifies the module first and returns the verifier's
// error if it fails. Identical modules produce identical bytes; a module decoded from bytes encodes
// back to the same bytes.
func EncodeWith(m *Module, opt EncodeOptions) ([]byte, error) {
	if err := Verify(m); err != nil {
		return nil, fmt.Errorf("ir: encode: %w", err)
	}
	e := &encoder{m: m, strip: opt.StripDebug, strIdx: map[string]int{"": 0}, strs: []string{""}, constIdx: map[string]int{},
		typeCount: m.Types.Count()}
	e.types()
	e.module()
	var out []byte
	out = append(out, binMagic...)
	out = encUvarint(out, binVersion)
	flags := uint64(0)
	if !opt.StripDebug {
		flags |= binFlagDebug
	}
	out = encUvarint(out, flags)
	out = encUvarint(out, uint64(len(e.strs)-1))
	for _, s := range e.strs[1:] {
		out = encUvarint(out, uint64(len(s)))
		out = append(out, s...)
	}
	out = append(out, e.typeBuf...)
	out = encUvarint(out, uint64(len(e.consts)))
	out = append(out, e.constBuf...)
	out = append(out, e.body...)
	return out, nil
}

func encUvarint(b []byte, v uint64) []byte {
	for v >= 0x80 {
		b = append(b, byte(v)|0x80)
		v >>= 7
	}
	return append(b, byte(v))
}

func encVarint(b []byte, v int64) []byte {
	return encUvarint(b, uint64(v<<1)^uint64(v>>63))
}

type encoder struct {
	m     *Module
	strip bool

	strs   []string
	strIdx map[string]int

	typeBuf   []byte
	typeCount int

	consts   []*Const
	constIdx map[string]int
	constBuf []byte

	body []byte

	// per function
	instIdx  map[*Inst]int
	blockIdx map[*Block]int
	globIdx  map[*Global]int
	specIdx  map[*SpecConst]int
	funcIdx  map[*Func]int
}

func (e *encoder) str(s string) int {
	if i, ok := e.strIdx[s]; ok {
		return i
	}
	i := len(e.strs)
	e.strs = append(e.strs, s)
	e.strIdx[s] = i
	return i
}

func (e *encoder) u(v uint64)  { e.body = encUvarint(e.body, v) }
func (e *encoder) i(v int64)   { e.body = encVarint(e.body, v) }
func (e *encoder) byte(b byte) { e.body = append(e.body, b) }

func (e *encoder) tu(v uint64) { e.typeBuf = encUvarint(e.typeBuf, v) }

// types writes every type after the predefined scalars in table order. A type's parts always have
// smaller ids, so the decoder rebuilds the same table by calling the constructors in order.
func (e *encoder) types() {
	all := e.m.Types.all
	e.tu(uint64(len(all) - firstEncodedType))
	for _, t := range all[firstEncodedType:] {
		e.tu(uint64(t.Kind))
		switch t.Kind {
		case KVector:
			e.tu(uint64(t.Elem.id))
			e.tu(uint64(t.N))
		case KMatrix:
			e.tu(uint64(t.Elem.id))
			e.tu(uint64(t.Rows))
			e.tu(uint64(t.Cols))
		case KArray:
			e.tu(uint64(t.Elem.id))
			e.tu(uint64(t.N))
			e.tu(uint64(t.Stride))
		case KStruct:
			e.tu(uint64(e.str(t.Name)))
			f := uint64(0)
			if t.Layout {
				f = 1
			}
			e.tu(f)
			e.tu(uint64(t.Size))
			e.tu(uint64(len(t.Fields)))
			for _, m := range t.Fields {
				e.tu(uint64(e.str(m.Name)))
				e.tu(uint64(m.Type.id))
				e.typeBuf = encVarint(e.typeBuf, int64(m.Offset))
				rm := uint64(0)
				if m.RowMajor {
					rm = 1
				}
				if m.Relaxed {
					rm |= 2
				}
				e.tu(rm)
				e.tu(uint64(m.MatrixStride))
			}
		case KPointer:
			e.tu(uint64(t.Space))
			e.tu(uint64(t.Elem.id))
		case KImage:
			e.tu(uint64(t.Elem.id))
			e.tu(uint64(t.Dim))
			f := uint64(0)
			for i, on := range []bool{t.Depth, t.Arrayed, t.MS, t.Storage} {
				if on {
					f |= 1 << uint(i)
				}
			}
			e.tu(f)
			e.tu(uint64(e.str(t.Format)))
		case KSampler:
			f := uint64(0)
			if t.Compare {
				f = 1
			}
			e.tu(f)
		case KCoop:
			e.tu(uint64(t.Elem.id))
			e.tu(uint64(t.Rows))
			e.tu(uint64(t.Cols))
			e.tu(uint64(t.Use))
		}
	}
}

// constRef interns c into the constant pool and returns its index. Pool entries refer only to
// earlier entries, so equal constants share one entry.
func (e *encoder) constRef(c *Const) int {
	var key []byte
	key = append(key, byte(c.Kind))
	key = strconv.AppendInt(key, int64(c.Ty.id), 10)
	var kids []int
	switch c.Kind {
	case ConstScalar:
		key = append(key, ':')
		key = strconv.AppendUint(key, c.Bits, 16)
	case ConstComposite:
		for _, x := range c.Elems {
			k := e.constRef(x)
			kids = append(kids, k)
			key = append(key, ',')
			key = strconv.AppendInt(key, int64(k), 10)
		}
	}
	if i, ok := e.constIdx[string(key)]; ok {
		return i
	}
	i := len(e.consts)
	e.consts = append(e.consts, c)
	e.constIdx[string(key)] = i
	b := e.constBuf
	b = encUvarint(b, uint64(c.Kind))
	b = encUvarint(b, uint64(c.Ty.id))
	switch c.Kind {
	case ConstScalar:
		b = encUvarint(b, c.Bits)
	case ConstComposite:
		b = encUvarint(b, uint64(len(kids)))
		for _, k := range kids {
			b = encUvarint(b, uint64(k))
		}
	}
	e.constBuf = b
	return i
}

func (e *encoder) module() {
	m := e.m
	e.globIdx = map[*Global]int{}
	e.specIdx = map[*SpecConst]int{}
	e.funcIdx = map[*Func]int{}
	e.u(uint64(len(m.Specs)))
	for i, s := range m.Specs {
		e.specIdx[s] = i
		e.u(uint64(s.ID))
		e.u(uint64(e.str(s.Name)))
		e.u(uint64(s.Ty.id))
		e.u(s.Default)
	}
	e.u(uint64(len(m.Globals)))
	for i, g := range m.Globals {
		e.globIdx[g] = i
		e.u(uint64(e.str(g.Name)))
		e.u(uint64(g.Space))
		e.u(uint64(g.Pointee.id))
		e.i(int64(g.Set))
		e.i(int64(g.Binding))
		e.i(int64(g.Location))
		e.i(int64(g.Component))
		e.u(uint64(g.BuiltIn))
		f := uint64(0)
		for j, on := range []bool{g.Flat, g.NoPerspective, g.Centroid, g.Sample, g.Invariant, g.NonWritable, g.NonReadable, g.Counter} {
			if on {
				f |= 1 << uint(j)
			}
		}
		e.u(f)
		e.u(uint64(e.str(g.ImageFormat)))
		e.u(uint64(g.TexelComponents))
		e.u(uint64(e.str(g.Semantic)))
		e.u(uint64(g.SemanticIndex))
		if g.Init != nil {
			e.u(uint64(e.constRef(g.Init)) + 1)
		} else {
			e.u(0)
		}
	}
	e.u(uint64(len(m.Funcs)))
	for i, f := range m.Funcs {
		e.funcIdx[f] = i
		e.u(uint64(e.str(f.Name)))
		e.u(uint64(f.Ret.id))
		e.u(uint64(len(f.Params)))
		for _, p := range f.Params {
			e.u(uint64(e.str(p.Name)))
			e.u(uint64(p.Ty.id))
		}
	}
	for _, f := range m.Funcs {
		e.function(f)
	}
	e.u(uint64(len(m.Entries)))
	for _, en := range m.Entries {
		e.u(uint64(e.str(en.Name)))
		e.u(uint64(en.Stage))
		e.u(uint64(e.funcIdx[en.Func]))
		for _, w := range en.WorkgroupSize {
			e.i(int64(w))
		}
		f := uint64(0)
		if en.EarlyFragmentTests {
			f |= 1
		}
		if en.FullSubgroups {
			f |= 2
		}
		e.u(f)
		e.u(uint64(en.Depth))
	}
}

func (e *encoder) pos(p Pos) {
	e.u(uint64(e.str(p.File)))
	e.u(uint64(p.Line))
	e.u(uint64(p.Col))
}

func (e *encoder) function(f *Func) {
	e.instIdx = map[*Inst]int{}
	e.blockIdx = map[*Block]int{}
	n := 0
	for bi, b := range f.Blocks {
		e.blockIdx[b] = bi
		for _, in := range b.Insts {
			e.instIdx[in] = n
			n++
		}
	}
	if !e.strip {
		e.pos(f.Pos)
	}
	e.u(uint64(len(f.Blocks)))
	for _, b := range f.Blocks {
		if e.strip {
			e.u(0)
		} else {
			e.u(uint64(e.str(b.Name)))
		}
		e.byte(byte(b.Structure))
		e.byte(byte(b.Hint))
		e.u(e.blockRef(b.Merge))
		e.u(e.blockRef(b.Continue))
		e.u(uint64(len(b.Insts)))
	}
	for _, b := range f.Blocks {
		for _, in := range b.Insts {
			e.inst(in)
		}
	}
}

func (e *encoder) blockRef(b *Block) uint64 {
	if b == nil {
		return 0
	}
	return uint64(e.blockIdx[b]) + 1
}

func (e *encoder) ref(v Value) {
	switch x := v.(type) {
	case *Const:
		e.u(uint64(e.constRef(x))<<refBits | refConst)
	case *SpecConst:
		e.u(uint64(e.specIdx[x])<<refBits | refSpec)
	case *Param:
		e.u(uint64(x.Index)<<refBits | refParam)
	case *Global:
		e.u(uint64(e.globIdx[x])<<refBits | refGlobal)
	case *Inst:
		e.u(uint64(e.instIdx[x])<<refBits | refInst)
	}
}

func (e *encoder) inst(in *Inst) {
	e.byte(byte(in.Op))
	e.byte(in.Kind)
	e.u(uint64(in.Ty.id))
	f := byte(0)
	if in.Precise {
		f |= 1
	}
	if in.NonUniform {
		f |= 2
	}
	if in.Relaxed {
		f |= 16
	}
	hasName := !e.strip && in.Name != ""
	hasPos := !e.strip && in.Pos != (Pos{})
	if hasName {
		f |= 4
	}
	if hasPos {
		f |= 8
	}
	e.byte(f)
	e.u(uint64(len(in.Args)))
	for _, a := range in.Args {
		e.ref(a)
	}
	e.u(uint64(len(in.Imm)))
	for _, v := range in.Imm {
		e.i(v)
	}
	e.u(uint64(len(in.Targets)))
	for _, t := range in.Targets {
		e.u(uint64(e.blockIdx[t]))
	}
	if in.Callee != nil {
		e.u(uint64(e.funcIdx[in.Callee]) + 1)
	} else {
		e.u(0)
	}
	if hasName {
		e.u(uint64(e.str(in.Name)))
	}
	if hasPos {
		e.pos(in.Pos)
	}
}
