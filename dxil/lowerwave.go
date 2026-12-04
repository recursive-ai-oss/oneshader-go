package dxil

import "recursiveai.org/go/oneshader/ir"

func (x *fx) atomic(in *ir.Inst) {
	p := x.placeOf(in.Args[0])
	tt := x.b.tt
	switch in.Op {
	case ir.OpAtomicLoad:
		x.set(in, x.loadPlace(p, p.ty))
		return
	case ir.OpAtomicStore:
		x.storePlace(p, p.ty, x.get(in.Args[1]))
		return
	}
	leaf := x.leaves(p.ty)[0]
	if in.WideAtomic() {
		leaf = in.Args[1].Type() // the 64-bit value at the byte offset of the first word
	}
	if leaf.Kind != ir.KInt || (leaf.Width != 32 && leaf.Width != 64) {
		x.unsupported("atomic operations on %s (shader model 6.6 has 32 and 64-bit integer atomics)", leaf)
		return
	}
	it, cls := tt.i32, clsI32
	if leaf.Width == 64 {
		it, cls = tt.i64, clsI64
		x.flags |= 1 << 20
		x.need(6, "64-bit atomic operations")
	}
	signed := leaf.Signed
	val0 := x.get1(in.Args[1])
	val := val0
	if p.g != nil && p.g.Space == ir.SpaceStorage {
		h := x.handleOf(p)
		if ri := x.resOf[p.g]; ri != nil && leaf.Width == 64 {
			ri.psvFlags |= 1
		}
		dyn, st := x.bufAddr(p)
		off := x.plus(dyn, st)
		u := x.b.m.undef(tt.i32) // the unused coordinate operands are i32 whatever the value width
		if in.Op == ir.OpAtomicCompEx {
			nv := x.get1(in.Args[2])
			r := x.dxop(opAtomicCmpXchg, "atomicCompareExchange", it, it, fnNoUnwind, h, off, u, u, val, nv)
			x.set(in, []lval{r})
			return
		}
		op, val := x.bufAtomicOp(ir.AtomicKind(in.Kind), signed, val0, it)
		r := x.dxop(opAtomicBinOp, "atomicBinOp", it, it, fnNoUnwind, h, x.i32(op), off, u, u, val)
		x.set(in, []lval{r})
		return
	}
	if p.obj != nil && leaf.Width == 64 {
		x.flags |= 1 << 28 // 64-bit atomics on group shared memory
	}
	if p.obj == nil {
		x.unsupported("atomic operations on this memory")
		return
	}
	dyn := x.flatDyn(p)
	ptr := x.gepFlat(p.obj, cls, x.flatIdx(p, dyn, cls, 0))
	if in.Op == ir.OpAtomicCompEx {
		nv := x.get1(in.Args[2])
		st := tt.anon(it, tt.i1)
		c := x.add(&linst{k: kCmpXchg, t: st, ops: []lval{ptr, val, nv}})
		x.set(in, []lval{x.extract(c, 0)})
		return
	}
	op := 0 // xchg
	switch ir.AtomicKind(in.Kind) {
	case ir.AtomicAdd:
		op = 1
	case ir.AtomicSub:
		op = 2
	case ir.AtomicAnd:
		op = 3
	case ir.AtomicOr:
		op = 5
	case ir.AtomicXor:
		op = 6
	case ir.AtomicMax:
		op = 9
		if signed {
			op = 7
		}
	case ir.AtomicMin:
		op = 10
		if signed {
			op = 8
		}
	}
	r := x.add(&linst{k: kAtomicRMW, t: it, sub: op, ops: []lval{ptr, val}})
	x.set(in, []lval{r})
}

func (x *fx) wave(in *ir.Inst) []lval {
	tt := x.b.tt
	x.flags |= 1 << 19
	k := ir.WaveKind(in.Kind)
	var a [][]lval
	for _, v := range in.Args {
		a = append(a, x.get(v))
	}
	lt := tt.i32
	if len(in.Args) > 0 {
		lt = a[0][0].lt()
	}
	var leaf *ir.Type
	if len(in.Args) > 0 {
		leaf = x.leaf0(in.Args[0])
	}
	per := func(f func(v lval) lval) []lval {
		o := make([]lval, len(a[0]))
		for i, v := range a[0] {
			o[i] = f(v)
		}
		return o
	}
	sign := func() lval {
		if leaf != nil && leaf.Kind == ir.KInt && !leaf.Signed || leaf != nil && leaf.Kind == ir.KBool {
			return x.b.m.i8(1)
		}
		return x.b.m.i8(0)
	}
	opCode := func() int {
		switch k {
		case ir.WaveSum, ir.WavePrefixSum:
			return 0
		case ir.WaveProduct, ir.WavePrefixProduct:
			return 1
		case ir.WaveMin:
			return 2
		}
		return 3
	}
	switch k {
	case ir.WaveIsFirstLane:
		return []lval{x.dxop(opWaveIsFirstLane, "waveIsFirstLane", nil, tt.i1, fnNoUnwind)}
	case ir.WaveAnyTrue:
		return []lval{x.dxop(opWaveAnyTrue, "waveAnyTrue", nil, tt.i1, fnNoUnwind, a[0][0])}
	case ir.WaveAllTrue:
		return []lval{x.dxop(opWaveAllTrue, "waveAllTrue", nil, tt.i1, fnNoUnwind, a[0][0])}
	case ir.WaveAllEqual:
		o := make([]lval, 0, len(a[0]))
		var all lval
		for _, v := range a[0] {
			r := x.dxop(opWaveAllEqual, "waveActiveAllEqual", v.lt(), tt.i1, fnNoUnwind, v)
			if all == nil {
				all = r
			} else {
				all = x.bin(bAnd, all, r)
			}
		}
		_ = o
		return []lval{all}
	case ir.WaveBallot:
		st := tt.named("dx.types.fouri32", tt.i32, tt.i32, tt.i32, tt.i32)
		r := x.dxop(opWaveBallot, "waveActiveBallot", nil, st, fnNoUnwind, a[0][0])
		return []lval{x.extract(r, 0), x.extract(r, 1), x.extract(r, 2), x.extract(r, 3)}
	case ir.WaveReadLaneAt:
		return per(func(v lval) lval {
			return x.dxop(opWaveReadLaneAt, "waveReadLaneAt", v.lt(), v.lt(), fnNoUnwind, v, a[1][0])
		})
	case ir.WaveReadFirst:
		return per(func(v lval) lval { return x.dxop(opWaveReadFirst, "waveReadLaneFirst", v.lt(), v.lt(), fnNoUnwind, v) })
	case ir.WaveSum, ir.WaveProduct, ir.WaveMin, ir.WaveMax:
		return per(func(v lval) lval {
			return x.dxop(opWaveActiveOp, "waveActiveOp", v.lt(), v.lt(), fnNoUnwind, v, x.b.m.i8(opCode()), sign())
		})
	case ir.WaveBitAnd, ir.WaveBitOr, ir.WaveBitXor:
		return per(func(v lval) lval {
			return x.dxop(opWaveActiveBit, "waveActiveBit", v.lt(), v.lt(), fnNoUnwind, v, x.b.m.i8(int(k-ir.WaveBitAnd)))
		})
	case ir.WavePrefixSum, ir.WavePrefixProduct:
		return per(func(v lval) lval {
			return x.dxop(opWavePrefixOp, "wavePrefixOp", v.lt(), v.lt(), fnNoUnwind, v, x.b.m.i8(opCode()), sign())
		})
	case ir.WaveCountBits:
		return []lval{x.dxop(opWaveAllBitCount, "waveAllOp", nil, tt.i32, fnNoUnwind, a[0][0])}
	case ir.WavePrefixCountBits:
		return []lval{x.dxop(opWavePrefixBitCnt, "wavePrefixOp", nil, tt.i32, fnNoUnwind, a[0][0])}
	case ir.WaveMatch:
		// Shader model 6.5: one value per component is not meaningful, so a vector is matched component by component and the
		// partitions intersected.
		x.need(5, "WaveMatch")
		st := tt.named("dx.types.fouri32", tt.i32, tt.i32, tt.i32, tt.i32)
		var acc []lval
		for _, v := range a[0] {
			r := x.dxop(opWaveMatch, "waveMatch", v.lt(), st, fnNoUnwind, v)
			m := []lval{x.extract(r, 0), x.extract(r, 1), x.extract(r, 2), x.extract(r, 3)}
			if acc == nil {
				acc = m
			} else {
				for i := range acc {
					acc[i] = x.bin(bAnd, acc[i], m[i])
				}
			}
		}
		return acc
	case ir.WaveMultiPrefixSum, ir.WaveMultiPrefixProduct, ir.WaveMultiPrefixBitAnd, ir.WaveMultiPrefixBitOr, ir.WaveMultiPrefixBitXor:
		x.need(5, "WaveMultiPrefix operations")
		bitsSign := func(kind int) lval {
			if kind >= 1 && kind <= 3 {
				return x.b.m.i8(0) // bit operations have no signedness
			}
			return sign()
		}
		kind := map[ir.WaveKind]int{ir.WaveMultiPrefixSum: 0, ir.WaveMultiPrefixBitAnd: 1, ir.WaveMultiPrefixBitOr: 2, ir.WaveMultiPrefixBitXor: 3, ir.WaveMultiPrefixProduct: 4}[k]
		return per(func(v lval) lval {
			return x.dxop(opWaveMultiPrefixOp, "waveMultiPrefixOp", v.lt(), v.lt(), fnNoUnwind, v, a[1][0], a[1][1], a[1][2], a[1][3], x.b.m.i8(kind), bitsSign(kind))
		})
	case ir.WaveMultiPrefixCountBits:
		x.need(5, "WaveMultiPrefixCountBits")
		return []lval{x.dxop(opWaveMultiPrefixBitCount, "waveMultiPrefixBitCount", nil, tt.i32, fnNoUnwind, a[0][0], a[1][0], a[1][1], a[1][2], a[1][3])}
	case ir.QuadSwapX, ir.QuadSwapY, ir.QuadSwapDiagonal:
		return per(func(v lval) lval {
			return x.dxop(opQuadOp, "quadOp", v.lt(), v.lt(), fnNoUnwind, v, x.b.m.i8(int(k-ir.QuadSwapX)))
		})
	case ir.QuadReadLaneAt:
		return per(func(v lval) lval {
			return x.dxop(opQuadReadLaneAt, "quadReadLaneAt", v.lt(), v.lt(), fnNoUnwind, v, a[1][0])
		})
	}
	_ = lt
	x.unsupported("the %s wave operation", k)
	return nil
}

// bufAtomicOp maps an atomic kind to the AtomicBinOp operation code; subtraction becomes an addition of the negated value.
func (x *fx) bufAtomicOp(k ir.AtomicKind, signed bool, val lval, it *ltype) (int, lval) {
	switch k {
	case ir.AtomicSub:
		return 0, x.bin(bSub, x.zero(it), val)
	case ir.AtomicAnd:
		return 1, val
	case ir.AtomicOr:
		return 2, val
	case ir.AtomicXor:
		return 3, val
	case ir.AtomicMin:
		if signed {
			return 4, val
		}
		return 6, val
	case ir.AtomicMax:
		if signed {
			return 5, val
		}
		return 7, val
	case ir.AtomicExchange:
		return 8, val
	}
	return 0, val
}

// texAtomic lowers an atomic on a texel of a read-write texture to the typed-resource form of the same operations.
func (x *fx) texAtomic(in *ir.Inst) []lval {
	tt := x.b.tt
	img, it := x.imageOf(in.Args[0])
	h := x.handleOf(img)
	co := x.padTo(x.get(in.Args[1]), 3, tt.i32)
	signed := it.Elem.Signed
	val := x.get1(in.Args[len(in.Args)-1])
	if in.Op == ir.OpTexAtomicCompEx {
		r := x.dxop(opAtomicCmpXchg, "atomicCompareExchange", tt.i32, tt.i32, fnNoUnwind, h, co[0], co[1], co[2], x.get1(in.Args[2]), val)
		return []lval{r}
	}
	op, val := x.bufAtomicOp(ir.AtomicKind(in.Kind), signed, val, tt.i32)
	return []lval{x.dxop(opAtomicBinOp, "atomicBinOp", tt.i32, tt.i32, fnNoUnwind, h, x.i32(op), co[0], co[1], co[2], val)}
}
