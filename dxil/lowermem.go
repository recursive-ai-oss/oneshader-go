package dxil

import (
	"recursiveai.org/go/oneshader/ir"
)

// ---- values ----

// konst flattens a constant into scalar LLVM constants.
func (x *fx) konst(c *ir.Const) []lval {
	switch c.Kind {
	case ir.ConstScalar:
		t := x.lty(c.Ty)
		if t.k == tInt {
			return []lval{x.b.m.ci(t, c.Bits)}
		}
		return []lval{x.b.m.cf(t, c.Bits)}
	case ir.ConstComposite:
		var out []lval
		for _, e := range c.Elems {
			out = append(out, x.konst(e)...)
		}
		return out
	}
	ls := x.leaves(c.Ty)
	out := make([]lval, len(ls))
	for i, l := range ls {
		t := x.lty(l)
		// An undefined value reads as zero: a driver compiler may turn an undef that feeds a branch condition into a fault.
		out[i] = x.zero(t)
	}
	return out
}

// get returns the flattened scalars of a value operand.
func (x *fx) get(v ir.Value) []lval {
	switch v := v.(type) {
	case *ir.Const:
		return x.konst(v)
	case *ir.SpecConst:
		t := x.lty(v.Ty)
		if t.k == tInt {
			return []lval{x.b.m.ci(t, v.Default)}
		}
		return []lval{x.b.m.cf(t, v.Default)}
	case *ir.Inst:
		if vs, ok := x.vals[v]; ok {
			return vs
		}
	}
	x.fail(CodeInternal, "operand used before its definition (%T)", v)
	return []lval{x.b.m.undef(x.b.tt.i32)}
}

func (x *fx) get1(v ir.Value) lval {
	vs := x.get(v)
	if len(vs) == 0 {
		x.fail(CodeInternal, "empty operand")
		return x.b.m.undef(x.b.tt.i32)
	}
	return vs[0]
}

// idx32 returns an index operand as an i32 value.
func (x *fx) idx32(v ir.Value) lval {
	l := x.get1(v)
	if l.lt().w == 64 {
		return x.cast(cTrunc, x.b.tt.i32, l)
	}
	if l.lt().w != 32 {
		return x.cast(cZExt, x.b.tt.i32, l)
	}
	return l
}

// ---- places ----

func (x *fx) placeOf(v ir.Value) *place {
	switch v := v.(type) {
	case *ir.Global:
		if p, ok := x.pl[v]; ok {
			return p
		}
		p := &place{g: v, obj: x.objs[v], ty: v.Pointee, desc: true}
		x.pl[v] = p
		return p
	case *ir.Inst:
		if p, ok := x.pl[v]; ok {
			return p
		}
	}
	x.fail(CodeUnsupported, "a pointer that is not an address of a variable, resource or element of one")
	return &place{ty: x.m.Types.I32}
}

func scalarBytes(t *ir.Type) int64 {
	switch t.Kind {
	case ir.KBool:
		return 4
	case ir.KInt, ir.KFloat:
		return int64(t.Width / 8)
	}
	return 4
}

func (p *place) clone() *place {
	q := *p
	q.dyn = append([]dynTerm(nil), p.dyn...)
	return &q
}

func (x *fx) allocObj(t *ir.Type) *memObj {
	o := &memObj{ty: t}
	cnt := x.counts(t)
	for c := 0; c < nCls; c++ {
		if cnt[c] == 0 {
			continue
		}
		at := x.b.tt.array(x.clsTy(c), cnt[c])
		a := &linst{k: kAlloca, t: x.b.tt.ptr(at, 0), ops: []lval{x.i32(1)}, align: 4, id: -1}
		x.allocs = append(x.allocs, a)
		o.ptr[c], o.size[c] = a, cnt[c]
	}
	return o
}

func (p *place) isRes() bool {
	return p.g != nil && (p.g.Space == ir.SpaceStorage || p.g.Space == ir.SpaceUniform || p.g.Space == ir.SpacePushConstant || p.g.Space == ir.SpaceUniformConstant)
}

func (p *place) isBuf() bool {
	return p.g != nil && (p.g.Space == ir.SpaceStorage || p.g.Space == ir.SpaceUniform || p.g.Space == ir.SpacePushConstant)
}

// chain applies an access chain to a place.
func (x *fx) chain(base *place, idx []ir.Value) *place {
	p := base.clone()
	for _, iv := range idx {
		c, isC := constIdx(iv)
		t := p.ty
		switch t.Kind {
		case ir.KStruct:
			if !isC || c < 0 || int(c) >= len(t.Fields) {
				x.fail(CodeInvalid, "struct member index")
				return p
			}
			f := &t.Fields[c]
			p.desc = false
			if p.isBuf() {
				p.boff += int64(f.Offset)
				p.mem = f
			} else {
				for k := int64(0); k < c; k++ {
					n := x.counts(t.Fields[k].Type)
					for cl := 0; cl < nCls; cl++ {
						p.foff[cl] += int64(n[cl])
					}
				}
			}
			p.ty = f.Type
		case ir.KArray:
			if p.isRes() && p.desc {
				ix := x.arrIndex(iv)
				if p.arr != nil {
					ix = x.bin(bAdd, x.bin(bMul, p.arr, x.i32(t.N)), ix)
				}
				p.arr = ix
				p.ty = t.Elem
				break
			}
			if p.isBuf() {
				stride := int64(t.Stride)
				if isC {
					p.boff += c * stride
				} else {
					p.dyn = append(p.dyn, dynTerm{idx: x.idx32(iv), stride: stride})
				}
			} else {
				n := x.counts(t.Elem)
				if isC {
					for cl := 0; cl < nCls; cl++ {
						p.foff[cl] += c * int64(n[cl])
					}
				} else {
					p.dyn = append(p.dyn, dynTerm{idx: x.idx32(iv), elem: t.Elem})
				}
			}
			p.ty = t.Elem
		case ir.KVector:
			sz := scalarBytes(t.Elem)
			if p.vstride != 0 {
				sz = p.vstride
				p.vstride = 0
			}
			if !isC {
				if p.isBuf() {
					p.dyn = append(p.dyn, dynTerm{idx: x.idx32(iv), stride: sz})
				} else {
					p.dyn = append(p.dyn, dynTerm{idx: x.idx32(iv), elem: t.Elem})
				}
			} else if p.isBuf() {
				p.boff += c * sz
			} else {
				p.foff[x.classOf(t.Elem)] += c
			}
			p.ty = t.Elem
		case ir.KMatrix:
			row := x.m.Types.RowType(t)
			if p.isBuf() {
				if p.mem == nil {
					x.unsupported("indexing a matrix in a buffer without a layout")
					return p
				}
				if !p.mem.RowMajor && t.Cols > 1 {
					// A row of a column-major matrix takes one element from each column.
					sz := scalarBytes(t.Elem)
					if isC {
						p.boff += c * sz
					} else {
						p.dyn = append(p.dyn, dynTerm{idx: x.idx32(iv), stride: sz})
					}
					p.vstride = int64(p.mem.MatrixStride)
					p.ty = row
					continue
				}
				if isC {
					p.boff += c * int64(p.mem.MatrixStride)
				} else {
					p.dyn = append(p.dyn, dynTerm{idx: x.idx32(iv), stride: int64(p.mem.MatrixStride)})
				}
			} else if isC {
				p.foff[x.classOf(t.Elem)] += c * int64(t.Cols)
			} else {
				p.dyn = append(p.dyn, dynTerm{idx: x.idx32(iv), elem: row})
			}
			p.ty = row
		default:
			x.fail(CodeInvalid, "chain into %s", t)
			return p
		}
	}
	return p
}

func constIdx(v ir.Value) (int64, bool) {
	c, ok := v.(*ir.Const)
	if !ok || c.Kind != ir.ConstScalar || c.Ty.Kind != ir.KInt {
		return 0, false
	}
	if c.Ty.Signed {
		sh := uint(64 - c.Ty.Width)
		return int64(c.Bits<<sh) >> sh, true
	}
	return int64(c.Bits), true
}

func (x *fx) arrIndex(v ir.Value) lval {
	if c, ok := constIdx(v); ok {
		return x.i32(int(c))
	}
	return x.idx32(v)
}

// mulAdd computes sum(idx*k) as an i32 value, or nil when there are no terms.
func (x *fx) dynSum(terms []dynTerm, k func(dynTerm) int64) lval {
	var acc lval
	for _, d := range terms {
		s := k(d)
		var t lval = d.idx
		if s != 1 {
			t = x.bin(bMul, d.idx, x.i32(int(s)))
		}
		if acc == nil {
			acc = t
		} else {
			acc = x.bin(bAdd, acc, t)
		}
	}
	return acc
}

func (x *fx) plus(v lval, k int64) lval {
	if v == nil {
		return x.i32(int(k))
	}
	if k == 0 {
		return v
	}
	return x.bin(bAdd, v, x.i32(int(k)))
}

// ---- loads and stores ----

func (x *fx) loadPlace(p *place, ty *ir.Type) []lval {
	switch {
	case p.g != nil && p.g.Space == ir.SpaceInput:
		return x.loadInputs(p, ty)
	case p.isBuf():
		if p.g.Space == ir.SpaceStorage {
			return x.loadRaw(p, ty)
		}
		return x.loadCBuf(p, ty)
	case p.obj != nil:
		return x.loadFlat(p, ty)
	}
	x.unsupported("loading through this pointer")
	return nil
}

func (x *fx) storePlace(p *place, ty *ir.Type, vs []lval) {
	switch {
	case p.g != nil && p.g.Space == ir.SpaceStorage:
		x.storeRaw(p, ty, vs)
	case p.obj != nil:
		x.storeFlat(p, ty, vs)
	default:
		x.unsupported("storing through this pointer")
	}
}

// flatIndex computes the element index of leaf ordinal k of class c.
func (x *fx) flatIdx(p *place, dyn map[int]lval, c int, k int) lval {
	return x.plus(dyn[c], p.foff[c]+int64(k))
}

func (x *fx) flatDyn(p *place) map[int]lval {
	if len(p.dyn) == 0 {
		return nil
	}
	m := map[int]lval{}
	for c := 0; c < nCls; c++ {
		var acc lval
		for _, d := range p.dyn {
			n := int64(1)
			if d.elem != nil {
				n = int64(x.counts(d.elem)[c])
			}
			if n == 0 {
				continue
			}
			var t lval = d.idx
			if n != 1 {
				t = x.bin(bMul, d.idx, x.i32(int(n)))
			}
			if acc == nil {
				acc = t
			} else {
				acc = x.bin(bAdd, acc, t)
			}
		}
		if acc != nil {
			m[c] = acc
		}
	}
	return m
}

func (x *fx) gepFlat(o *memObj, c int, idx lval) lval {
	pt := o.ptr[c]
	if pt == nil {
		x.fail(CodeInternal, "no storage of that class")
		return x.b.m.undef(x.b.tt.ptr(x.clsTy(c), 0))
	}
	et := x.clsTy(c)
	as := pt.lt().as
	return x.add(&linst{k: kGEP, t: x.b.tt.ptr(et, as), ops: []lval{pt, x.i32(0), idx}})
}

func (x *fx) loadFlat(p *place, ty *ir.Type) []lval {
	dyn := x.flatDyn(p)
	var ord [nCls]int
	var out []lval
	for _, l := range x.leaves(ty.Plain()) {
		c := x.classOf(l)
		ptr := x.gepFlat(p.obj, c, x.flatIdx(p, dyn, c, ord[c]))
		ord[c]++
		v := x.add(&linst{k: kLoad, t: x.clsTy(c), ops: []lval{ptr}, align: 4})
		if l.Kind == ir.KBool {
			v = x.add(&linst{k: kCmp, t: x.b.tt.i1, sub: pNE, ops: []lval{v, x.i32(0)}})
		}
		out = append(out, v)
	}
	return out
}

func (x *fx) storeFlat(p *place, ty *ir.Type, vs []lval) {
	dyn := x.flatDyn(p)
	var ord [nCls]int
	for i, l := range x.leaves(ty.Plain()) {
		c := x.classOf(l)
		ptr := x.gepFlat(p.obj, c, x.flatIdx(p, dyn, c, ord[c]))
		ord[c]++
		v := vs[i]
		if l.Kind == ir.KBool {
			v = x.cast(cZExt, x.b.tt.i32, v)
		}
		x.add(&linst{k: kStore, t: x.b.tt.void, ops: []lval{ptr, v}, align: 4})
	}
}

// ---- layouts ----

type leafAt struct {
	off  int64
	leaf *ir.Type
}

// placeLayout is walkLayout for the type read or written at p; a row of a column-major matrix spreads its elements
// a column apart.
func (x *fx) placeLayout(p *place, ty *ir.Type, out *[]leafAt) {
	x.walkLayout(ty, p.mem, 0, out)
	if p.vstride != 0 && ty.Kind == ir.KVector {
		for i := range *out {
			(*out)[i].off = int64(i) * p.vstride
		}
	}
}

// walkLayout lists the scalar leaves of a laid-out type with their byte offsets, in flat order.
func (x *fx) walkLayout(t *ir.Type, mem *ir.Member, base int64, out *[]leafAt) {
	switch t.Kind {
	case ir.KBool, ir.KInt, ir.KFloat:
		*out = append(*out, leafAt{base, t})
	case ir.KVector:
		sz := scalarBytes(t.Elem)
		for i := 0; i < t.N; i++ {
			*out = append(*out, leafAt{base + int64(i)*sz, t.Elem})
		}
	case ir.KMatrix:
		sz := scalarBytes(t.Elem)
		stride, rowMajor := int64(t.Cols)*sz, true
		if mem != nil {
			stride, rowMajor = int64(mem.MatrixStride), mem.RowMajor
		}
		for r := 0; r < t.Rows; r++ {
			for c := 0; c < t.Cols; c++ {
				if rowMajor {
					*out = append(*out, leafAt{base + int64(r)*stride + int64(c)*sz, t.Elem})
				} else {
					*out = append(*out, leafAt{base + int64(c)*stride + int64(r)*sz, t.Elem})
				}
			}
		}
	case ir.KArray:
		if t.N == 0 || len(*out)+t.N > maxLeaves {
			x.unsupported("whole-value access to a runtime-sized or huge array")
			return
		}
		for i := 0; i < t.N; i++ {
			x.walkLayout(t.Elem, mem, base+int64(i)*int64(t.Stride), out)
		}
	case ir.KStruct:
		for i := range t.Fields {
			f := &t.Fields[i]
			x.walkLayout(f.Type, f, base+int64(f.Offset), out)
		}
	}
}

// handleOf returns the handle of a resource place, creating one for descriptor arrays.
func (x *fx) handleOf(p *place) lval {
	ri := x.resOf[p.g]
	if ri == nil {
		x.fail(CodeInternal, "no resource record for %s", p.g.Name)
		return nil
	}
	if !ri.array {
		return x.handles[p.g]
	}
	idx := p.arr
	if idx == nil {
		idx = x.i32(0)
	}
	return x.createHandle(ri, x.bin(bAdd, idx, x.i32(int(ri.lower))), p.nonU)
}

func (x *fx) createHandle(ri *resInfo, index lval, nonUniform bool) lval {
	if x.bindingHandles() {
		return x.createBoundHandle(ri, index, nonUniform)
	}
	return x.dxop(opCreateHandle, "createHandle", nil, x.b.handleTy, fnReadOnly,
		x.b.m.i8(ri.class), x.i32(ri.id), index, x.b.m.i1(nonUniform))
}

// bindingHandles reports whether handles come from CreateHandleFromBinding: shader model 6.6 retired
// CreateHandle, and 64-bit atomics need 6.6.
func (x *fx) bindingHandles() bool { return max(x.needSM, x.o.ShaderModel) >= 6 }

// createBoundHandle is CreateHandleFromBinding plus AnnotateHandle (shader model 6.6). The properties follow the
// resource's kind: bit 12 marks a UAV, bit 15 a comparison sampler; the second word is the constant buffer size,
// or the component type and count of a typed resource.
func (x *fx) createBoundHandle(ri *resInfo, index lval, nonUniform bool) lval {
	m, tt := x.b.m, x.b.tt
	upper := ri.lower + ri.size - 1
	if ri.size == 0xFFFFFFFF {
		upper = 0xFFFFFFFF
	}
	bind := m.agg(x.b.resBindTy(), []*lconst{m.i32(int(ri.lower)), m.i32(int(upper)), m.i32(int(ri.space)), m.i8(ri.class)})
	h := x.dxop(opCreateHandleFromBinding, "createHandleFromBinding", nil, x.b.handleTy, fnReadNone, bind, index, m.i1(nonUniform))
	w0, w1 := uint32(ri.kind), uint32(0)
	if ri.class == rcUAV {
		w0 |= 1 << 12
	}
	if ri.cmp {
		w0 |= 1 << 15
	}
	switch {
	case ri.kind == rkCBuffer:
		w1 = uint32(ri.bytes)
	case ri.comp != 0:
		w1 = uint32(ri.comp) | uint32(ri.count)<<8
	}
	props := m.agg(x.b.resPropsTy(), []*lconst{m.i32(int(w0)), m.i32(int(w1))})
	_ = tt
	return x.dxop(opAnnotateHandle, "annotateHandle", nil, x.b.handleTy, fnReadNone, h, props)
}

func (x *fx) bufAddr(p *place) (lval, int64) {
	if len(p.dyn) == 0 {
		return nil, p.boff
	}
	return x.dynSum(p.dyn, func(d dynTerm) int64 { return d.stride }), p.boff
}

func (x *fx) loadRaw(p *place, ty *ir.Type) []lval {
	var ls []leafAt
	x.placeLayout(p, ty, &ls)
	h := x.handleOf(p)
	dyn, st := x.bufAddr(p)
	out := make([]lval, len(ls))
	for i := 0; i < len(ls); {
		j := x.runEnd(ls, i)
		l := ls[i]
		ct, sz := x.rawTy(l.leaf), scalarBytes(l.leaf)
		var r lval
		if sz == 4 {
			r = x.dxop(opBufferLoad, "bufferLoad", ct, x.b.resRetOf(ct), fnReadOnly, h, x.plus(dyn, st+l.off), x.b.m.undef(x.b.tt.i32))
		} else {
			x.need64(ct)
			r = x.dxop(opRawBufferLoad, "rawBufferLoad", ct, x.b.resRetOf(ct), fnReadOnly, h, x.plus(dyn, st+l.off), x.b.m.undef(x.b.tt.i32),
				x.b.m.i8(1<<uint(j-i)-1), x.i32(int(sz)))
		}
		for k := i; k < j; k++ {
			v := x.extract(r, k-i)
			if ls[k].leaf.Kind == ir.KBool {
				v = x.cmp(pNE, v, x.i32(0))
			}
			out[k] = v
		}
		i = j
	}
	return out
}

// runEnd returns the end of the run of leaves starting at i that one buffer access covers: up to four
// consecutive scalars of the same type.
func (x *fx) runEnd(ls []leafAt, i int) int {
	sz := scalarBytes(ls[i].leaf)
	ct := x.rawTy(ls[i].leaf)
	j := i + 1
	for j < len(ls) && j-i < 4 && ls[j].off == ls[j-1].off+sz && x.rawTy(ls[j].leaf) == ct {
		j++
	}
	return j
}

// rawTy is the DXIL overload a leaf is loaded and stored with.
func (x *fx) rawTy(t *ir.Type) *ltype {
	switch x.classOf(t) {
	case clsF32:
		return x.b.tt.f32
	case clsF16:
		return x.b.tt.half
	case clsI16:
		return x.b.tt.i16
	case clsI64:
		return x.b.tt.i64
	case clsF64:
		return x.b.tt.f64
	}
	return x.b.tt.i32
}

func (x *fx) storeRaw(p *place, ty *ir.Type, vs []lval) {
	var ls []leafAt
	x.placeLayout(p, ty, &ls)
	h := x.handleOf(p)
	dyn, st := x.bufAddr(p)
	for i := 0; i < len(ls); {
		j := x.runEnd(ls, i)
		l := ls[i]
		ct, sz := x.rawTy(l.leaf), scalarBytes(l.leaf)
		u := x.b.m.undef(x.b.tt.i32)
		args := []lval{h, x.plus(dyn, st+l.off), u}
		for k := 0; k < 4; k++ {
			if i+k < j {
				v := vs[i+k]
				if ls[i+k].leaf.Kind == ir.KBool {
					v = x.cast(cZExt, x.b.tt.i32, v)
				}
				args = append(args, v)
			} else {
				args = append(args, x.b.m.undef(ct))
			}
		}
		args = append(args, x.b.m.i8(1<<uint(j-i)-1))
		if sz == 4 {
			x.dxop(opBufferStore, "bufferStore", ct, x.b.tt.void, fnNoUnwind, args...)
		} else {
			x.need64(ct)
			args = append(args, x.i32(int(sz)))
			x.dxop(opRawBufferStore, "rawBufferStore", ct, x.b.tt.void, fnNoUnwind, args...)
		}
		i = j
	}
}

func (x *fx) loadCBuf(p *place, ty *ir.Type) []lval {
	var ls []leafAt
	x.placeLayout(p, ty, &ls)
	h := x.handleOf(p)
	var dynRow lval
	byteAddressed := false // elements not a whole number of 16-byte rows apart need a byte offset
	for _, d := range p.dyn {
		if d.stride%16 != 0 {
			byteAddressed = true
		}
	}
	if len(p.dyn) > 0 && !byteAddressed {
		dynRow = x.dynSum(p.dyn, func(d dynTerm) int64 { return d.stride / 16 })
	}
	type key struct {
		row int64
		t   *ltype
	}
	cache := map[key]lval{}
	out := make([]lval, len(ls))
	for i, l := range ls {
		off := p.boff + l.off
		sz := scalarBytes(l.leaf)
		row, col := off/16, int((off%16)/sz)
		t := x.rawTy(l.leaf)
		if sz != 4 {
			x.need64(t)
		}
		if byteAddressed {
			// The elements are not whole rows apart, so the row and the lane inside it come from the byte address. Loads go through the
			// legacy form (a whole 16-byte row) in every case: the byte-offset form is not accepted by every driver.
			var dynB lval
			if len(p.dyn) > 0 {
				dynB = x.dynSum(p.dyn, func(d dynTerm) int64 { return d.stride })
			}
			a := x.plus(dynB, off)
			r := x.dxop(opCBufferLoadLegacy, "cbufferLoadLegacy", t, x.b.cbufRetOf(t), fnReadOnly, h, x.bin(bLShr, a, x.i32(4)))
			lanes := int(16 / sz)
			lane := x.bin(bAnd, x.bin(bLShr, a, x.i32(bitsLog2(sz))), x.i32(lanes-1))
			var v lval = x.extract(r, 0)
			for k := 1; k < lanes; k++ {
				v = x.sel(x.cmp(pEQ, lane, x.i32(k)), x.extract(r, k), v)
			}
			if l.leaf.Kind == ir.KBool {
				v = x.cmp(pNE, v, x.i32(0))
			}
			out[i] = v
			continue
		}
		k := key{row, t}
		r, ok := cache[k]
		if !ok {
			r = x.dxop(opCBufferLoadLegacy, "cbufferLoadLegacy", t, x.b.cbufRetOf(t), fnReadOnly, h, x.plus(dynRow, row))
			cache[k] = r
		}
		v := x.extract(r, col)
		if l.leaf.Kind == ir.KBool {
			v = x.cmp(pNE, v, x.i32(0))
		}
		out[i] = v
	}
	return out
}

func (x *fx) loadInputs(p *place, ty *ir.Type) []lval {
	ls := x.leaves(ty.Plain())
	out := make([]lval, len(ls))
	if len(p.dyn) > 0 {
		x.unsupported("dynamic indexing of a stage input")
		return nil
	}
	sb := x.sigIn[p.g]
	first := int(p.foff[x.classOf(x.leaves(p.g.Pointee)[0])])
	for i, l := range ls {
		out[i] = x.inputLeaf(sb, first+i, l)
	}
	return out
}

func (x *fx) inputLeaf(sb *sigBind, j int, l *ir.Type) lval {
	g := sb.g
	if x.e.Stage == ir.StageCompute {
		switch g.BuiltIn {
		case ir.BuiltInGlobalInvocationID:
			return x.dxop(opThreadID, "threadId", x.b.tt.i32, x.b.tt.i32, fnReadNone, x.i32(j))
		case ir.BuiltInLocalInvocationID:
			return x.dxop(opThreadIDInGroup, "threadIdInGroup", x.b.tt.i32, x.b.tt.i32, fnReadNone, x.i32(j))
		case ir.BuiltInWorkgroupID:
			return x.dxop(opGroupID, "groupId", x.b.tt.i32, x.b.tt.i32, fnReadNone, x.i32(j))
		case ir.BuiltInLocalInvocationIndex:
			return x.dxop(opFlattenedThread, "flattenedThreadIdInGroup", x.b.tt.i32, x.b.tt.i32, fnReadNone)
		case ir.BuiltInSubgroupSize:
			return x.dxop(opWaveGetLaneCount, "waveGetLaneCount", nil, x.b.tt.i32, fnReadNone)
		case ir.BuiltInSubgroupLocalInvocationID:
			return x.dxop(opWaveGetLaneIndex, "waveGetLaneIndex", nil, x.b.tt.i32, fnReadNone)
		}
		x.unsupported("compute input %s", g.BuiltIn)
		return x.b.m.undef(x.b.tt.i32)
	}
	if len(sb.kids) > 0 {
		for _, k := range sb.kids {
			if j >= k.first && j < k.first+len(k.leaves) {
				return x.inputLeaf(k, j-k.first, l)
			}
		}
	}
	if sb.skip || sb.el == nil {
		return x.zero(x.lty(l))
	}
	cols := sb.el.cols
	sb.el.use |= 1 << uint(j%cols+max(sb.el.startCol, 0))
	t := x.lty(l)
	rt := t
	if l.Kind == ir.KBool {
		rt = x.b.tt.i32
	}
	row, col := j/cols, j%cols
	v := x.dxop(opLoadInput, "loadInput", rt, rt, fnReadNone, x.i32(sb.el.id), x.i32(row), x.b.m.i8(col), x.b.m.undef(x.b.tt.i32))
	var r lval = v
	if l.Kind == ir.KBool {
		r = x.cmp(pNE, v, x.i32(0))
	}
	return r
}

// prologue creates the handles of plain resources and the outputs' shadow memory.
func (x *fx) prologue() {
	for _, ri := range x.res {
		if !ri.array {
			x.handles[ri.g] = x.createHandle(ri, x.i32(int(ri.lower)), false)
		}
	}
	for _, sb := range x.outList {
		o := x.allocObj(sb.g.Pointee)
		sb.obj = o
		x.objs[sb.g] = o
		// start from zero so unwritten outputs are defined
		var ord [nCls]int
		for _, l := range x.leaves(sb.g.Pointee) {
			c := x.classOf(l)
			ptr := x.gepFlat(o, c, x.i32(ord[c]))
			ord[c]++
			x.add(&linst{k: kStore, t: x.b.tt.void, ops: []lval{ptr, x.zero(x.clsTy(c))}, align: 4})
		}
	}
}

// epilogue copies the output shadows to the signature at a return.
func (x *fx) epilogue() {
	for _, el := range x.si.outputs {
		var sb *sigBind // the variable, or the part of one that this element holds
		for _, s := range x.outList {
			if s.el == el {
				sb = s
			}
			for _, k := range s.kids {
				if k.el == el {
					sb = k
				}
			}
		}
		if sb == nil {
			continue
		}
		base := sb
		if sb.parent != nil {
			base = sb.parent
		}
		// the position of each leaf of the variable in its class's flattened array
		var ord [nCls]int
		for j, l := range base.leaves {
			c := x.classOf(l)
			at := ord[c]
			ord[c]++
			if j < sb.first || j >= sb.first+len(sb.leaves) {
				continue
			}
			ptr := x.gepFlat(base.obj, c, x.i32(at))
			v := lval(x.add(&linst{k: kLoad, t: x.clsTy(c), ops: []lval{ptr}, align: 4}))
			t := x.lty(l)
			if l.Kind == ir.KBool {
				v = x.cast(cZExt, x.b.tt.i32, v)
				t = x.b.tt.i32
			}
			k := j - sb.first
			cols := el.cols
			x.dxop(opStoreOutput, "storeOutput", t, x.b.tt.void, fnNoUnwind, x.i32(el.id), x.i32(k/cols), x.b.m.i8(k%cols), v)
		}
	}
}

// need64 raises the shader model for a raw access wider than 32 bits: 64-bit values need 6.3, other
// sub-word or raw accesses 6.2.
func (x *fx) need64(t *ltype) {
	if t.w == 64 || t.k == tDouble {
		x.need(3, "64-bit raw buffer and constant buffer access")
		return
	}
	x.need(2, "raw buffer access of 16-bit values")
}

// bufferLength is the element count of the runtime array that ends a storage block: the buffer's byte size
// (a raw buffer's dimension), less the array's offset, over its element stride.
func (x *fx) bufferLength(in *ir.Inst) lval {
	p := x.placeOf(in.Args[0])
	t := p.ty
	if p.g == nil || t.Kind != ir.KStruct || len(t.Fields) == 0 {
		x.unsupported("the length of a buffer that is not a block ending in a runtime array")
		return x.i32(0)
	}
	last := &t.Fields[len(t.Fields)-1]
	if last.Type.Kind != ir.KArray || last.Type.Stride <= 0 {
		x.unsupported("the length of a buffer that is not a block ending in a runtime array")
		return x.i32(0)
	}
	h := x.handleOf(p)
	d := x.dxop(opGetDimensions, "getDimensions", nil, x.b.dimsTy, fnReadOnly, h, x.b.m.undef(x.b.tt.i32))
	bytes := x.extract(d, 0)
	rest := x.bin(bSub, bytes, x.i32(last.Offset))
	return x.bin(bUDiv, rest, x.i32(last.Type.Stride))
}

// bitsLog2 is log2 of a power-of-two size.
func bitsLog2(n int64) int {
	k := 0
	for n > 1 {
		n >>= 1
		k++
	}
	return k
}
