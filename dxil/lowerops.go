package dxil

import (
	"recursiveai.org/go/oneshader/ir"
)

func (x *fx) lowerBlock(b *ir.Block) {
	for _, in := range b.Insts {
		x.pos = in.Pos
		x.lowerInst(in)
		if len(x.errs) > 0 {
			return
		}
	}
}

func (x *fx) set(in *ir.Inst, vs []lval) { x.vals[in] = vs }

func (x *fx) leaf0(v ir.Value) *ir.Type { return x.leaves(v.Type())[0] }

func isFloat(t *ir.Type) bool { return t.Kind == ir.KFloat }

// bcast expands a scalar operand to n components.
func bcast(a []lval, n int) []lval {
	if len(a) == n || len(a) != 1 {
		return a
	}
	o := make([]lval, n)
	for i := range o {
		o[i] = a[0]
	}
	return o
}

func (x *fx) lowerInst(in *ir.Inst) {
	tt := x.b.tt
	switch in.Op {
	case ir.OpAlloca:
		x.pl[in] = &place{obj: x.allocObj(in.Ty.Elem), ty: in.Ty.Elem}
	case ir.OpAccessChain:
		pl := x.chain(x.placeOf(in.Args[0]), in.Args[1:])
		if in.NonUniform {
			pl.nonU = true
		}
		x.pl[in] = pl
	case ir.OpLoad:
		p := x.placeOf(in.Args[0])
		x.set(in, x.loadPlace(p, p.ty))
	case ir.OpStore:
		p := x.placeOf(in.Args[0])
		x.storePlace(p, p.ty, x.get(in.Args[1]))
	case ir.OpAdd, ir.OpSub, ir.OpMul, ir.OpDiv, ir.OpRem, ir.OpAnd, ir.OpOr, ir.OpXor, ir.OpShl, ir.OpShr:
		x.set(in, x.binary(in))
	case ir.OpNeg:
		l := x.leaf0(in.Args[0])
		var out []lval
		for _, a := range x.get(in.Args[0]) {
			if isFloat(l) {
				out = append(out, x.fbin(bSub, x.b.m.cf(a.lt(), negZero(a.lt())), a, in.Precise))
			} else {
				out = append(out, x.bin(bSub, x.zero(a.lt()), a))
			}
		}
		x.set(in, out)
	case ir.OpNot:
		var out []lval
		for _, a := range x.get(in.Args[0]) {
			if a.lt().w == 1 {
				out = append(out, x.bin(bXor, a, x.b.m.i1(true)))
			} else {
				out = append(out, x.bin(bXor, a, x.b.m.ci(a.lt(), ^uint64(0))))
			}
		}
		x.set(in, out)
	case ir.OpEq, ir.OpNe, ir.OpLt, ir.OpLe, ir.OpGt, ir.OpGe:
		x.set(in, x.compare(in))
	case ir.OpSelect:
		c, a, b := x.get(in.Args[0]), x.get(in.Args[1]), x.get(in.Args[2])
		out := make([]lval, len(a))
		for i := range a {
			ci := c[0]
			if len(c) > 1 {
				ci = c[i]
			}
			out[i] = x.sel(ci, a[i], b[i])
		}
		x.set(in, out)
	case ir.OpAny, ir.OpAll:
		a := x.get(in.Args[0])
		r := a[0]
		for _, v := range a[1:] {
			if in.Op == ir.OpAny {
				r = x.bin(bOr, r, v)
			} else {
				r = x.bin(bAnd, r, v)
			}
		}
		x.set(in, []lval{r})
	case ir.OpConvert:
		src := x.leaves(in.Args[0].Type())
		dst := x.leaves(in.Ty)
		a := bcast(x.get(in.Args[0]), len(dst))
		out := make([]lval, len(dst))
		for i := range dst {
			out[i] = x.convert(src[min(i, len(src)-1)], dst[i], a[i])
		}
		x.set(in, out)
	case ir.OpBitcast:
		src := x.leaves(in.Args[0].Type())
		dst := x.leaves(in.Ty)
		a := x.get(in.Args[0])
		if len(src) != len(dst) {
			x.set(in, x.bitcastRegroup(src, dst, a))
			break
		}
		out := make([]lval, len(dst))
		for i := range dst {
			out[i] = x.bitcast(src[i], dst[i], a[i])
		}
		x.set(in, out)
	case ir.OpConstruct:
		x.set(in, x.construct(in))
	case ir.OpExtract:
		off, n := x.walkIdx(in.Args[0].Type(), in.Imm)
		x.set(in, append([]lval(nil), x.get(in.Args[0])[off:off+n]...))
	case ir.OpInsert:
		agg := append([]lval(nil), x.get(in.Args[0])...)
		off, n := x.walkIdx(in.Args[0].Type(), in.Imm)
		copy(agg[off:off+n], x.get(in.Args[1]))
		x.set(in, agg)
	case ir.OpExtractDyn:
		v := x.get(in.Args[0])
		x.set(in, []lval{x.dynPick(v, x.get1(in.Args[1]))})
	case ir.OpInsertDyn:
		v := append([]lval(nil), x.get(in.Args[0])...)
		val := x.get1(in.Args[1])
		idx := x.get1(in.Args[2])
		for i := range v {
			v[i] = x.sel(x.cmp(pEQ, idx, x.b.m.ci(idx.lt(), uint64(i))), val, v[i])
		}
		x.set(in, v)
	case ir.OpShuffle:
		a, b := x.get(in.Args[0]), x.get(in.Args[1])
		cat := append(append([]lval(nil), a...), b...)
		out := make([]lval, len(in.Imm))
		for i, c := range in.Imm {
			if c < 0 || int(c) >= len(cat) {
				out[i] = x.b.m.undef(cat[0].lt())
			} else {
				out[i] = cat[c]
			}
		}
		x.set(in, out)
	case ir.OpCall:
		x.unsupported("a call to %s survived inlining", in.Callee.Name)
	case ir.OpIntrinsic:
		x.set(in, x.intrinsic(in))
	case ir.OpDerivative:
		x.set(in, x.deriv(in))
	case ir.OpDot, ir.OpMatMul, ir.OpTranspose:
		x.set(in, x.matrixOp(in))
	case ir.OpAtomic, ir.OpAtomicCompEx, ir.OpAtomicLoad, ir.OpAtomicStore:
		x.atomic(in)
	case ir.OpBufferLength:
		x.set(in, []lval{x.bufferLength(in)})
	case ir.OpBarrier:
		f := ir.BarrierFlags(in.Imm[0])
		mode := 0
		if f&ir.BarrierGroupSync != 0 {
			mode |= 1
		}
		if f&(ir.BarrierDevice|ir.BarrierImage) != 0 {
			mode |= 2
		}
		if f&ir.BarrierGroupMemory != 0 {
			mode |= 8
		}
		x.dxop(opBarrier, "barrier", nil, tt.void, fnNoDuplicate, x.i32(mode))
	case ir.OpWave:
		x.set(in, x.wave(in))
	case ir.OpTexSample, ir.OpTexSampleBias, ir.OpTexSampleLevel, ir.OpTexSampleGrad, ir.OpTexSampleCmp, ir.OpTexSampleCmpLvl0, ir.OpTexGather,
		ir.OpTexLoad, ir.OpTexStore, ir.OpTexQuerySize, ir.OpTexQueryLevels, ir.OpTexQuerySamples, ir.OpTexGatherCmp, ir.OpTexQueryLod:
		x.set(in, x.texture(in))
	case ir.OpTexAtomic, ir.OpTexAtomicCompEx:
		x.set(in, x.texAtomic(in))
	case ir.OpPhi:
		ls := x.leaves(in.Ty)
		ps := make([]*linst, len(ls))
		vs := make([]lval, len(ls))
		for i, l := range ls {
			ps[i] = x.add(&linst{k: kPhi, t: x.lty(l)})
			vs[i] = ps[i]
		}
		x.phis = append(x.phis, phiFix{in, ps})
		x.set(in, vs)
	case ir.OpBr:
		x.add(&linst{k: kBr, blocks: []*lblock{x.blocks[in.Targets[0]]}})
	case ir.OpCondBr:
		x.add(&linst{k: kBr, ops: []lval{x.get1(in.Args[0])}, blocks: []*lblock{x.blocks[in.Targets[0]], x.blocks[in.Targets[1]]}})
	case ir.OpSwitch:
		sel := x.get1(in.Args[0])
		sw := &linst{k: kSwitch, ops: []lval{sel}, blocks: []*lblock{x.blocks[in.Targets[0]]}}
		for i, cv := range in.Imm {
			sw.cases = append(sw.cases, x.b.m.ci(sel.lt(), uint64(cv)))
			sw.blocks = append(sw.blocks, x.blocks[in.Targets[i+1]])
		}
		x.add(sw)
	case ir.OpRet:
		x.epilogue()
		x.add(&linst{k: kRet})
	case ir.OpKill:
		x.dxop(opDiscard, "discard", nil, tt.void, fnNoUnwind, x.b.m.i1(true))
		x.epilogue()
		x.add(&linst{k: kRet})
	case ir.OpUnreachable:
		x.add(&linst{k: kUnreachable})
	case ir.OpCoopLoad, ir.OpCoopStore, ir.OpCoopMulAdd, ir.OpCoopLength:
		x.unsupported("cooperative matrices have no portable DXIL form: shader model 6.6 has no cooperative matrix type or instruction (%s); compile this shader for SPIR-V or MSL", in.Op)
	default:
		x.unsupported("the %s instruction", in.Op)
	}
}

func negZero(t *ltype) uint64 {
	switch t.k {
	case tHalf:
		return 0x8000
	case tDouble:
		return 1 << 63
	}
	return 1 << 31
}

func (x *fx) binary(in *ir.Inst) []lval {
	l := x.leaf0(in.Args[0])
	a, b := x.get(in.Args[0]), x.get(in.Args[1])
	n := len(x.leaves(in.Ty))
	a, b = bcast(a, n), bcast(b, n)
	out := make([]lval, n)
	for i := range out {
		out[i] = x.scalarBin(in.Op, l, a[i], b[i], in.Precise)
	}
	return out
}

func (x *fx) scalarBin(op ir.Op, l *ir.Type, a, b lval, precise bool) lval {
	fl := isFloat(l)
	signed := l.Kind == ir.KInt && l.Signed
	switch op {
	case ir.OpAdd:
		return x.fbin(bAdd, a, b, precise)
	case ir.OpSub:
		return x.fbin(bSub, a, b, precise)
	case ir.OpMul:
		return x.fbin(bMul, a, b, precise)
	case ir.OpDiv:
		switch {
		case fl:
			return x.fbin(bSDiv, a, b, precise)
		case signed:
			return x.bin(bSDiv, a, b)
		}
		return x.bin(bUDiv, a, b)
	case ir.OpRem:
		switch {
		case fl:
			return x.fbin(bSRem, a, b, precise)
		case signed:
			return x.bin(bSRem, a, b)
		}
		return x.bin(bURem, a, b)
	case ir.OpAnd:
		return x.bin(bAnd, a, b)
	case ir.OpOr:
		return x.bin(bOr, a, b)
	case ir.OpXor:
		return x.bin(bXor, a, b)
	case ir.OpShl, ir.OpShr:
		w := a.lt().w
		b = x.bin(bAnd, b, x.b.m.ci(b.lt(), uint64(w-1)))
		if b.lt() != a.lt() {
			if b.lt().w > a.lt().w {
				b = x.cast(cTrunc, a.lt(), b)
			} else {
				b = x.cast(cZExt, a.lt(), b)
			}
		}
		switch {
		case op == ir.OpShl:
			return x.bin(bShl, a, b)
		case signed:
			return x.bin(bAShr, a, b)
		}
		return x.bin(bLShr, a, b)
	}
	return a
}

func (x *fx) compare(in *ir.Inst) []lval {
	l := x.leaf0(in.Args[0])
	a, b := x.get(in.Args[0]), x.get(in.Args[1])
	out := make([]lval, len(a))
	for i := range a {
		out[i] = x.cmp(cmpPred(in.Op, l), a[i], b[i])
	}
	return out
}

func cmpPred(op ir.Op, l *ir.Type) int {
	if isFloat(l) {
		switch op {
		case ir.OpEq:
			return pFOEQ
		case ir.OpNe:
			return pFUNE
		case ir.OpLt:
			return pFOLT
		case ir.OpLe:
			return pFOLE
		case ir.OpGt:
			return pFOGT
		}
		return pFOGE
	}
	signed := l.Kind == ir.KInt && l.Signed
	switch op {
	case ir.OpEq:
		return pEQ
	case ir.OpNe:
		return pNE
	case ir.OpLt:
		if signed {
			return pSLT
		}
		return pULT
	case ir.OpLe:
		if signed {
			return pSLE
		}
		return pULE
	case ir.OpGt:
		if signed {
			return pSGT
		}
		return pUGT
	}
	if signed {
		return pSGE
	}
	return pUGE
}

func (x *fx) convert(from, to *ir.Type, a lval) lval {
	tt := x.b.tt
	lt := x.lty(to)
	switch {
	case from.Kind == ir.KBool && to.Kind == ir.KBool:
		return a
	case from.Kind == ir.KBool && to.Kind == ir.KInt:
		return x.cast(cZExt, lt, a)
	case from.Kind == ir.KBool && to.Kind == ir.KFloat:
		return x.cast(cUIToFP, lt, a)
	case to.Kind == ir.KBool && from.Kind == ir.KInt:
		return x.cmp(pNE, a, x.zero(a.lt()))
	case to.Kind == ir.KBool && from.Kind == ir.KFloat:
		return x.cmp(pFUNE, a, x.zero(a.lt()))
	case from.Kind == ir.KInt && to.Kind == ir.KInt:
		switch {
		case from.Width == to.Width:
			return a
		case from.Width > to.Width:
			return x.cast(cTrunc, lt, a)
		case from.Signed:
			return x.cast(cSExt, lt, a)
		}
		return x.cast(cZExt, lt, a)
	case from.Kind == ir.KInt && to.Kind == ir.KFloat:
		if from.Signed {
			return x.cast(cSIToFP, lt, a)
		}
		return x.cast(cUIToFP, lt, a)
	case from.Kind == ir.KFloat && to.Kind == ir.KInt:
		if to.Signed {
			return x.cast(cFPToSI, lt, a)
		}
		return x.cast(cFPToUI, lt, a)
	case from.Kind == ir.KFloat && to.Kind == ir.KFloat:
		switch {
		case from.Width == to.Width:
			return a
		case from.Width > to.Width:
			return x.cast(cFPTrunc, lt, a)
		}
		return x.cast(cFPExt, lt, a)
	}
	_ = tt
	x.unsupported("conversion from %s to %s", from, to)
	return a
}

func (x *fx) bitcast(from, to *ir.Type, a lval) lval {
	lt := x.lty(to)
	if a.lt() == lt {
		return a
	}
	return x.cast(cBitcast, lt, a)
}

func (x *fx) construct(in *ir.Inst) []lval {
	n := len(x.leaves(in.Ty))
	var out []lval
	for _, a := range in.Args {
		out = append(out, x.get(a)...)
	}
	if len(in.Args) == 1 && len(out) == 1 && n > 1 {
		return bcast(out, n)
	}
	if len(out) != n {
		x.fail(CodeInternal, "construct has %d scalars for %s (%d)", len(out), in.Ty, n)
		return make([]lval, n)
	}
	return out
}

// walkIdx returns the flat offset and size of the part of t picked by constant indices.
func (x *fx) walkIdx(t *ir.Type, idx []int64) (off, n int) {
	for _, i := range idx {
		switch t.Kind {
		case ir.KStruct:
			for k := int64(0); k < i; k++ {
				off += len(x.leaves(t.Fields[k].Type))
			}
			t = t.Fields[i].Type
		case ir.KArray:
			off += int(i) * len(x.leaves(t.Elem))
			t = t.Elem
		case ir.KVector:
			off += int(i)
			t = t.Elem
		case ir.KMatrix:
			off += int(i) * t.Cols
			t = x.m.Types.RowType(t)
		}
	}
	return off, len(x.leaves(t))
}

func (x *fx) dynPick(v []lval, idx lval) lval {
	if c, ok := idx.(*lconst); ok && int(c.bits) < len(v) {
		return v[c.bits]
	}
	r := v[len(v)-1]
	for i := len(v) - 2; i >= 0; i-- {
		r = x.sel(x.cmp(pEQ, idx, x.b.m.ci(idx.lt(), uint64(i))), v[i], r)
	}
	return r
}

// bitcastRegroup reinterprets scalars whose count changes (uint2 as double, a 64-bit integer as uint2): every
// source scalar becomes 32-bit pieces, low piece first, and the pieces are regrouped into the destination scalars.
func (x *fx) bitcastRegroup(src, dst []*ir.Type, a []lval) []lval {
	tt := x.b.tt
	var pieces []lval
	for i, s := range src {
		switch {
		case s.Kind == ir.KFloat && s.Width == 64:
			x.flags |= 1 << 6 // double extensions: SplitDouble (shader flag 11.1 double extensions)
			sp := x.dxop(opSplitDouble, "splitDouble", tt.f64, x.b.splitDoubleTy(), fnReadNone, a[i])
			pieces = append(pieces, x.extract(sp, 0), x.extract(sp, 1))
		case s.Width == 64:
			pieces = append(pieces, x.cast(cTrunc, tt.i32, a[i]), x.cast(cTrunc, tt.i32, x.bin(bLShr, a[i], x.b.m.ci(tt.i64, 32))))
		case s.Width == 32:
			pieces = append(pieces, x.bitcast(s, &ir.Type{Kind: ir.KInt, Width: 32}, a[i]))
		default:
			x.unsupported("reinterpreting %s as %s", src[i], dst[0])
			return make([]lval, len(dst))
		}
	}
	out := make([]lval, len(dst))
	at := 0
	for i, d := range dst {
		need := 1
		if d.Width == 64 {
			need = 2
		}
		if d.Width != 32 && d.Width != 64 || at+need > len(pieces) {
			x.unsupported("reinterpreting %s as %s", src[0], d)
			return out
		}
		switch {
		case d.Kind == ir.KFloat && d.Width == 64:
			x.flags |= 1 << 6 // MakeDouble
			out[i] = x.dxop(opMakeDouble, "makeDouble", tt.f64, tt.f64, fnReadNone, pieces[at], pieces[at+1])
		case d.Width == 64:
			lo := x.cast(cZExt, tt.i64, pieces[at])
			hi := x.bin(bShl, x.cast(cZExt, tt.i64, pieces[at+1]), x.b.m.ci(tt.i64, 32))
			out[i] = x.bin(bOr, lo, hi)
		default:
			out[i] = x.bitcast(&ir.Type{Kind: ir.KInt, Width: 32}, d, pieces[at])
		}
		at += need
	}
	return out
}
