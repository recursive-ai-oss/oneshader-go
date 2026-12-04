package wgsl

import (
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/ir"
)

// Buffers are raw 32-bit words: a constant buffer is array<vec4<u32>, N> (WGSL 13.4.1 gives uniform
// arrays a 16-byte stride, so one vec4 per row) and a structured or byte-address buffer is array<u32>
// (array<atomic<u32>> when something reaches it atomically). Every access computes its byte offset from
// the reflected layout, so the bytes match the SPIR-V target's by construction.

// offset is a byte offset into a buffer: a constant plus dynamic u32 terms.
type offset struct {
	c     int64
	terms []string
}

func (o offset) add(c int64) offset {
	o.c += c
	return o
}

// addTerm adds idx (a u32 expression) times scale bytes.
func (o offset) addTerm(idx string, scale int64) offset {
	t := idx
	if scale != 1 {
		t = atom(idx) + " * " + strconv.FormatInt(scale, 10) + "u"
	}
	ts := make([]string, len(o.terms), len(o.terms)+1)
	copy(ts, o.terms)
	o.terms = append(ts, t)
	return o
}

func (o offset) isConst() bool { return len(o.terms) == 0 }

// expr is the offset as a u32 expression.
func (o offset) expr() string {
	if len(o.terms) == 0 {
		return strconv.FormatInt(o.c, 10) + "u"
	}
	s := strings.Join(o.terms, " + ")
	if o.c != 0 {
		s += " + " + strconv.FormatInt(o.c, 10) + "u"
	}
	if len(o.terms) == 1 && o.c == 0 {
		return atom(s)
	}
	return "(" + s + ")"
}

// matInfo says how a matrix leaf is packed in a laid-out buffer.
type matInfo struct {
	rowMajor bool
	stride   int
}

// place is a pointer value. Memory outside buffers is addressed by a WGSL reference expression; a buffer
// has no WGSL type, so its pointer is a byte offset into the buffer's words.
type place struct {
	buf     *ir.Global // set for uniform, storage and push-constant memory
	off     offset
	mi      matInfo
	vstride int // buffer vectors: bytes between components when not the natural size
	expr    string
	ty      *ir.Type // pointee
	root    *ir.Global
	space   ir.Space
}

func elemSize(t *ir.Type) int64 {
	s := t.ScalarOf()
	if s.Kind == ir.KBool {
		return 4
	}
	return int64(s.Width / 8)
}

func (e *emitter) isUniformBuf(g *ir.Global) bool {
	return g.Space == ir.SpaceUniform || g.Space == ir.SpacePushConstant
}

// word returns the u32 word that holds byte offset off (rounded down to 4).
func (e *emitter) word(g *ir.Global, off offset) string {
	name := e.gname[g]
	if e.isUniformBuf(g) {
		if off.isConst() {
			return name + "[" + strconv.FormatInt(off.c>>4, 10) + "][" + strconv.FormatInt((off.c>>2)&3, 10) + "]"
		}
		x := off.expr()
		return name + "[" + x + " >> 4u][(" + x + " >> 2u) & 3u]"
	}
	var idx string
	if off.isConst() {
		idx = strconv.FormatInt(off.c>>2, 10)
	} else {
		idx = off.expr() + " >> 2u"
	}
	if e.atomicG[g] {
		return "atomicLoad(&" + name + "[" + idx + "])"
	}
	return name + "[" + idx + "]"
}

// storeWord writes a statement that sets the word at byte offset off.
func (e *emitter) storeWord(g *ir.Global, off offset, val string) {
	name := e.gname[g]
	var idx string
	if off.isConst() {
		idx = strconv.FormatInt(off.c>>2, 10)
	} else {
		idx = off.expr() + " >> 2u"
	}
	if e.atomicG[g] {
		e.fs.line("atomicStore(&%s[%s], %s);", name, idx, val)
		return
	}
	e.fs.line("%s[%s] = %s;", name, idx, val)
}

// fromWord converts a loaded u32 word to scalar type t (32-bit).
func fromWord(t *ir.Type, w string) string {
	switch {
	case t.Kind == ir.KBool:
		return "(" + w + " != 0u)"
	case t.Kind == ir.KInt && !t.Signed:
		return w
	case t.Kind == ir.KInt:
		return "bitcast<i32>(" + w + ")"
	}
	return "bitcast<f32>(" + w + ")"
}

// toWord converts a scalar value of type t (32-bit) to the u32 word that stores it.
func toWord(t *ir.Type, v string) string {
	switch {
	case t.Kind == ir.KBool:
		return "select(0u, 1u, " + v + ")"
	case t.Kind == ir.KInt && !t.Signed:
		return v
	}
	return "bitcast<u32>(" + v + ")"
}

func isHalf(t *ir.Type) bool { return t.Kind == ir.KFloat && t.Width == 16 && !t.BF16 }

// halfSelect returns the index (0 or 1) of the half of the word that holds the f16 at off.
func halfSelect(off offset) string {
	if off.isConst() {
		return strconv.FormatInt((off.c>>1)&1, 10)
	}
	return "((" + off.expr() + " >> 1u) & 1u)"
}

// loadScalar reads one scalar at off.
func (e *emitter) loadScalar(g *ir.Global, t *ir.Type, off offset) string {
	if isHalf(t) {
		e.f16 = true
		return "f16(unpack2x16float(" + e.word(g, off) + ")[" + halfSelect(off) + "])"
	}
	return fromWord(t, e.word(g, off))
}

// loadBuf returns an expression for the value of type ty stored at off in g's buffer. vs is the byte
// distance between the components of a vector when it is not their natural size (a row of a
// column-major matrix); mi describes matrices below ty.
func (e *emitter) loadBuf(g *ir.Global, ty *ir.Type, off offset, mi matInfo, vs int) string {
	switch ty.Kind {
	case ir.KBool, ir.KInt, ir.KFloat:
		return e.loadScalar(g, ty, off)
	case ir.KVector:
		return e.loadVector(g, ty, off, vs)
	case ir.KMatrix:
		if v := e.vecOf(ty); v != ty {
			return e.loadVector(g, v, off, 0)
		}
		sz := elemSize(ty)
		rows := make([]string, ty.Rows)
		rt := e.ts.Vector(ty.Elem, ty.Cols)
		for i := range rows {
			if mi.rowMajor {
				rows[i] = e.loadVector(g, rt, off.add(int64(i*mi.stride)), 0)
			} else {
				rows[i] = e.loadVector(g, rt, off.add(int64(i)*sz), mi.stride)
			}
		}
		return e.tname(ty) + "(" + strings.Join(rows, ", ") + ")"
	case ir.KArray, ir.KStruct:
		return e.helperLoad(g, ty, mi) + "(" + off.expr() + ")"
	}
	e.fail("cannot read %s from a buffer", ty)
	return "0u"
}

func (e *emitter) loadVector(g *ir.Global, ty *ir.Type, off offset, vs int) string {
	if ty.Kind != ir.KVector { // a degenerate matrix reduced to a scalar
		return e.loadScalar(g, ty, off)
	}
	sz := elemSize(ty)
	step := sz
	if vs != 0 {
		step = int64(vs)
	}
	el := ty.Elem
	vt := e.tname(ty)
	// 32-bit components of a constant buffer that sit in one row are read as a swizzle
	if e.isUniformBuf(g) && off.isConst() && vs == 0 && sz == 4 && el.Kind != ir.KBool && off.c%4 == 0 && off.c%16+int64(ty.N)*4 <= 16 {
		lane := off.c % 16 / 4
		sw := e.gname[g] + "[" + strconv.FormatInt(off.c>>4, 10) + "]." + "xyzw"[lane:lane+int64(ty.N)]
		if el.Kind == ir.KInt && !el.Signed {
			return sw
		}
		return "bitcast<" + vt + ">(" + sw + ")"
	}
	if isHalf(el) && vs == 0 && ty.N == 2 && off.isConst() && off.c%4 == 0 {
		e.f16 = true
		return "vec2<f16>(unpack2x16float(" + e.word(g, off) + "))"
	}
	parts := make([]string, ty.N)
	for i := range parts {
		parts[i] = e.loadScalar(g, el, off.add(int64(i)*step))
	}
	return vt + "(" + strings.Join(parts, ", ") + ")"
}

// helperLoad returns the name of a function that reads a struct or array from g at a byte offset.
func (e *emitter) helperLoad(g *ir.Global, ty *ir.Type, mi matInfo) string {
	key := "ld:" + e.gname[g] + ":" + strconv.Itoa(ty.ID()) + ":" + strconv.FormatBool(mi.rowMajor) + ":" + strconv.Itoa(mi.stride)
	if n, ok := e.helperSeen[key]; ok {
		return n
	}
	name := e.names.fresh("osh_ld" + strconv.Itoa(e.helperSeq))
	e.helperSeq++
	e.helperSeen[key] = name
	rt := e.tname(ty.Plain())
	o := offset{terms: []string{"o"}}
	var body string
	switch ty.Kind {
	case ir.KStruct:
		parts := make([]string, len(ty.Fields))
		for i, f := range ty.Fields {
			parts[i] = e.loadBuf(g, f.Type, o.add(int64(f.Offset)), matInfo{f.RowMajor, f.MatrixStride}, 0)
		}
		if len(parts) == 0 {
			parts = []string{"0u"}
		}
		body = "  return " + rt + "(" + strings.Join(parts, ", ") + ");\n"
	default:
		el := e.loadBuf(g, ty.Elem, o.addTerm("i", int64(ty.Stride)), mi, 0)
		n := strconv.Itoa(ty.N)
		body = "  var r: " + rt + ";\n  for (var i = 0u; i < " + n + "u; i = i + 1u) {\n    r[i] = " + el + ";\n  }\n  return r;\n"
	}
	e.helpers = append(e.helpers, "fn "+name+"(o: u32) -> "+rt+" {\n"+body+"}\n")
	return name
}

// storeBuf writes statements that store val (an expression of the plain type of ty) at off.
func (e *emitter) storeBuf(g *ir.Global, ty *ir.Type, off offset, mi matInfo, vs int, val string) {
	fs := e.fs
	switch ty.Kind {
	case ir.KBool, ir.KInt, ir.KFloat:
		e.storeScalar(g, ty, off, val)
	case ir.KVector:
		e.storeVector(g, ty, off, vs, val)
	case ir.KMatrix:
		if v := e.vecOf(ty); v != ty {
			e.storeVector(g, v, off, 0, val)
			return
		}
		t := fs.temp(val)
		sz := elemSize(ty)
		rt := e.ts.Vector(ty.Elem, ty.Cols)
		for i := 0; i < ty.Rows; i++ {
			row := t + "[" + strconv.Itoa(i) + "]"
			if mi.rowMajor {
				e.storeVector(g, rt, off.add(int64(i*mi.stride)), 0, row)
			} else {
				e.storeVector(g, rt, off.add(int64(i)*sz), mi.stride, row)
			}
		}
	case ir.KArray, ir.KStruct:
		fs.line("%s(%s, %s);", e.helperStore(g, ty, mi), off.expr(), val)
	default:
		e.fail("cannot write %s to a buffer", ty)
	}
}

func (e *emitter) storeScalar(g *ir.Global, t *ir.Type, off offset, val string) {
	fs := e.fs
	if !isHalf(t) {
		e.storeWord(g, off, toWord(t, val))
		return
	}
	// A half shares its word with a neighbour another invocation may write, so only its own 16 bits
	// change, with atomics on the word.
	e.f16 = true
	name := e.gname[g]
	var w, sh string
	if off.isConst() {
		w = strconv.FormatInt(off.c>>2, 10)
		sh = strconv.FormatInt(((off.c>>1)&1)*16, 10) + "u"
	} else {
		x := fs.temp(off.expr())
		w = x + " >> 2u"
		sh = "(((" + x + " >> 1u) & 1u) * 16u)"
	}
	bits := "(pack2x16float(vec2<f32>(f32(" + val + "), 0.0f)) & 0xffffu)"
	fs.line("atomicAnd(&%s[%s], ~(0xffffu << %s));", name, w, sh)
	fs.line("atomicOr(&%s[%s], %s << %s);", name, w, bits, sh)
}

func (e *emitter) storeVector(g *ir.Global, ty *ir.Type, off offset, vs int, val string) {
	if ty.Kind != ir.KVector {
		e.storeScalar(g, ty, off, val)
		return
	}
	step := elemSize(ty)
	if vs != 0 {
		step = int64(vs)
	}
	t := e.fs.temp(val)
	for i := 0; i < ty.N; i++ {
		e.storeScalar(g, ty.Elem, off.add(int64(i)*step), t+"."+string("xyzw"[i]))
	}
}

// helperStore returns the name of a function that writes a struct or array to g at a byte offset.
func (e *emitter) helperStore(g *ir.Global, ty *ir.Type, mi matInfo) string {
	key := "st:" + e.gname[g] + ":" + strconv.Itoa(ty.ID()) + ":" + strconv.FormatBool(mi.rowMajor) + ":" + strconv.Itoa(mi.stride)
	if n, ok := e.helperSeen[key]; ok {
		return n
	}
	name := e.names.fresh("osh_st" + strconv.Itoa(e.helperSeq))
	e.helperSeq++
	e.helperSeen[key] = name
	rt := e.tname(ty.Plain())
	// the helper body is written with a function state of its own
	saved := e.fs
	fs := &fstate{e: e, vals: map[ir.Value]string{}, places: map[ir.Value]*place{}, parent: []int{0}, budget: 1 << 20}
	e.fs = fs
	o := offset{terms: []string{"o"}}
	fs.ind = 1
	switch ty.Kind {
	case ir.KStruct:
		for i, f := range ty.Fields {
			e.storeBuf(g, f.Type, o.add(int64(f.Offset)), matInfo{f.RowMajor, f.MatrixStride}, 0, "v."+e.memberName(ty, i))
		}
	default:
		fs.line("for (var i = 0u; i < %du; i = i + 1u) {", ty.N)
		fs.ind++
		e.storeBuf(g, ty.Elem, o.addTerm("i", int64(ty.Stride)), mi, 0, "v[i]")
		fs.ind--
		fs.line("}")
	}
	body := fs.text()
	e.fs = saved
	e.helpers = append(e.helpers, "fn "+name+"(o: u32, v: "+rt+") {\n"+body+"}\n")
	return name
}
