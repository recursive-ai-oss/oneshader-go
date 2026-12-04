package spirv

import (
	"recursiveai.org/go/oneshader/ir"
)

func skind(t *ir.Type) byte {
	s := t.ScalarOf()
	switch {
	case s.Kind == ir.KBool:
		return 'b'
	case s.Kind == ir.KFloat:
		return 'f'
	case s.Signed:
		return 's'
	}
	return 'u'
}

// vecOf maps a degenerate matrix type to the vector or scalar that represents it.
func (e *emitter) vecOf(t *ir.Type) *ir.Type {
	if t.Kind == ir.KMatrix {
		return e.mapMat(t)
	}
	return t
}

func (e *emitter) memOps(sp ir.Space) []uint32 {
	if e.vmm && (sp == ir.SpaceWorkgroup || sp == ir.SpaceStorage || sp == ir.SpaceUniform) {
		return []uint32{0x20} // NonPrivatePointer
	}
	return nil
}

func (e *emitter) inst(in *ir.Inst) {
	fs := e.fs
	a := in.Args
	var res uint32
	if in.HasValue() {
		res = fs.vals[in]
	}
	R := func(o op, args ...uint32) { e.emit(o, append([]uint32{e.rtype(in), res}, args...)...) }
	switch in.Op {
	case ir.OpLoad:
		p := a[0].Type()
		e.loadValue(p.Elem, e.val(a[0]), p.Space, res)
	case ir.OpStore:
		p := a[0].Type()
		e.storeValue(p.Elem, e.val(a[0]), p.Space, e.val(a[1]))
	case ir.OpAccessChain:
		e.chain(in, res)
	case ir.OpBufferLength:
		R(opArrayLength, e.val(a[0]), uint32(len(a[0].Type().Elem.Fields)-1))
	case ir.OpAdd, ir.OpSub, ir.OpMul, ir.OpDiv, ir.OpRem:
		e.arith(in, res)
	case ir.OpNeg:
		t := e.vecOf(a[0].Type())
		if t.Kind == ir.KMatrix {
			e.perColumn(in, res, t, nil, func(x, _ uint32, ct uint32) uint32 { return e.emitR(opFNegate, ct, x) })
			return
		}
		if skind(t) == 'f' {
			R(opFNegate, e.val(a[0]))
			e.noContraction(in, res)
		} else {
			R(opSNegate, e.val(a[0]))
		}
	case ir.OpAnd, ir.OpOr, ir.OpXor:
		k := skind(in.Ty)
		var o op
		switch {
		case in.Op == ir.OpAnd && k == 'b':
			o = opLogicalAnd
		case in.Op == ir.OpOr && k == 'b':
			o = opLogicalOr
		case in.Op == ir.OpXor && k == 'b':
			o = opLogicalNotEqual
		case in.Op == ir.OpAnd:
			o = opBitwiseAnd
		case in.Op == ir.OpOr:
			o = opBitwiseOr
		default:
			o = opBitwiseXor
		}
		R(o, e.val(a[0]), e.val(a[1]))
	case ir.OpNot:
		if skind(in.Ty) == 'b' {
			R(opLogicalNot, e.val(a[0]))
		} else {
			R(opNot, e.val(a[0]))
		}
	case ir.OpShl:
		R(opShiftLeftLogical, e.val(a[0]), e.val(a[1]))
	case ir.OpShr:
		if skind(in.Ty) == 's' {
			R(opShiftRightArithmetic, e.val(a[0]), e.val(a[1]))
		} else {
			R(opShiftRightLogical, e.val(a[0]), e.val(a[1]))
		}
	case ir.OpMatMul:
		x, y := a[0].Type(), a[1].Type()
		switch {
		case x.Kind == ir.KMatrix && y.Kind == ir.KMatrix:
			R(opMatrixTimesMatrix, e.val(a[1]), e.val(a[0]))
		case x.Kind == ir.KMatrix:
			R(opVectorTimesMatrix, e.val(a[1]), e.val(a[0]))
		default:
			R(opMatrixTimesVector, e.val(a[1]), e.val(a[0]))
		}
	case ir.OpTranspose:
		R(opTranspose, e.val(a[0]))
	case ir.OpDot:
		R(opDot, e.val(a[0]), e.val(a[1]))
	case ir.OpEq, ir.OpNe, ir.OpLt, ir.OpLe, ir.OpGt, ir.OpGe:
		R(compareOp(in.Op, skind(a[0].Type())), e.val(a[0]), e.val(a[1]))
	case ir.OpSelect:
		c := e.val(a[0])
		if x := a[1].Type(); x.Kind == ir.KVector && a[0].Type().Kind != ir.KVector && e.ver < uint32(V14) {
			parts := make([]uint32, x.N)
			for i := range parts {
				parts[i] = c
			}
			c = e.emitR(opCompositeConstruct, e.typ(e.ts.Vector(e.ts.Bool, x.N)), parts...)
		}
		R(opSelect, c, e.val(a[1]), e.val(a[2]))
	case ir.OpAny:
		R(opAny, e.val(a[0]))
	case ir.OpAll:
		R(opAll, e.val(a[0]))
	case ir.OpConvert:
		e.convert(in, res)
	case ir.OpBitcast:
		if a[0].Type() == in.Ty {
			R(opCopyObject, e.val(a[0]))
		} else {
			R(opBitcast, e.val(a[0]))
		}
	case ir.OpConstruct:
		e.construct(in, res)
	case ir.OpExtract:
		idx := e.compositeIndices(a[0].Type(), in.Imm)
		if len(idx) == 0 {
			R(opCopyObject, e.val(a[0]))
		} else {
			R(opCompositeExtract, append([]uint32{e.val(a[0])}, idx...)...)
		}
	case ir.OpInsert:
		idx := e.compositeIndices(a[0].Type(), in.Imm)
		if len(idx) == 0 {
			R(opCopyObject, e.val(a[1]))
		} else {
			R(opCompositeInsert, append([]uint32{e.val(a[1]), e.val(a[0])}, idx...)...)
		}
	case ir.OpExtractDyn:
		R(opVectorExtractDynamic, e.val(a[0]), e.val(a[1]))
	case ir.OpInsertDyn:
		R(opVectorInsertDynamic, e.val(a[0]), e.val(a[1]), e.val(a[2]))
	case ir.OpShuffle:
		comps := make([]uint32, len(in.Imm))
		for i, c := range in.Imm {
			comps[i] = uint32(c) // -1 becomes 0xFFFFFFFF, "no preference"
		}
		R(opVectorShuffle, append([]uint32{e.val(a[0]), e.val(a[1])}, comps...)...)
	case ir.OpCall:
		args := make([]uint32, len(a))
		for i, x := range a {
			args[i] = e.val(x)
		}
		fid := e.calleeID(in.Callee)
		if in.Ty.Kind == ir.KVoid {
			e.emit(opFunctionCall, append([]uint32{e.typ(in.Ty), e.newID(), fid}, args...)...)
		} else {
			R(opFunctionCall, append([]uint32{fid}, args...)...)
		}
	case ir.OpIntrinsic:
		e.intrinsic(in, res)
	case ir.OpDerivative:
		e.cap(capShader)
		var o op
		switch ir.Deriv(in.Kind) {
		case ir.DerivDdx:
			o = opDPdx
		case ir.DerivDdy:
			o = opDPdy
		case ir.DerivFwidth:
			o = opFwidth
		case ir.DerivDdxCoarse:
			o = opDPdxCoarse
		case ir.DerivDdyCoarse:
			o = opDPdyCoarse
		case ir.DerivDdxFine:
			o = opDPdxFine
		default:
			o = opDPdyFine
		}
		if o >= opDPdxFine {
			e.cap(capDerivativeControl)
		}
		R(o, e.val(a[0]))
	case ir.OpAtomic, ir.OpAtomicCompEx, ir.OpAtomicLoad, ir.OpAtomicStore:
		e.atomic(in, res)
	case ir.OpBarrier:
		e.barrier(ir.BarrierFlags(in.Imm[0]))
	case ir.OpWave:
		e.wave(in, res)
	case ir.OpTexSample, ir.OpTexSampleBias, ir.OpTexSampleLevel, ir.OpTexSampleGrad, ir.OpTexSampleCmp, ir.OpTexSampleCmpLvl0, ir.OpTexGather,
		ir.OpTexLoad, ir.OpTexStore, ir.OpTexQuerySize, ir.OpTexQueryLevels, ir.OpTexQuerySamples,
		ir.OpTexGatherCmp, ir.OpTexQueryLod, ir.OpTexAtomic, ir.OpTexAtomicCompEx:
		e.texture(in, res)
	case ir.OpCoopLoad:
		mo := e.memOps(a[0].Type().Space)
		args := []uint32{e.val(a[0]), e.u32(uint32(in.Imm[0])), e.val(a[1])}
		if mo != nil {
			args = append(args, mo...)
		}
		R(opCooperativeMatrixLoadKHR, args...)
	case ir.OpCoopStore:
		mo := e.memOps(a[0].Type().Space)
		args := []uint32{e.val(a[0]), e.val(a[1]), e.u32(uint32(in.Imm[0])), e.val(a[2])}
		if mo != nil {
			args = append(args, mo...)
		}
		e.emit(opCooperativeMatrixStoreKHR, args...)
	case ir.OpCoopMulAdd:
		R(opCooperativeMatrixMulAddKHR, e.val(a[0]), e.val(a[1]), e.val(a[2]))
	case ir.OpCoopLength:
		R(opCooperativeMatrixLengthKHR, e.typ(a[0].Type()))
	case ir.OpPhi:
		args := make([]uint32, 0, 2*len(a))
		for i, v := range a {
			args = append(args, e.val(v), fs.blocks[in.Targets[i]])
		}
		R(opPhi, args...)
	case ir.OpBr:
		e.emit(opBranch, fs.blocks[in.Targets[0]])
	case ir.OpCondBr:
		t0 := in.Targets[0]
		if h, ok := fs.backTo[in.Block]; ok {
			t0 = h // the fused back edge (see fusableLoop)
		}
		e.emit(opBranchConditional, e.val(a[0]), fs.blocks[t0], fs.blocks[in.Targets[1]])
	case ir.OpSwitch:
		words := []uint32{e.val(a[0]), fs.blocks[in.Targets[0]]}
		wide := a[0].Type().Width == 64
		for i, c := range in.Imm {
			words = append(words, uint32(c))
			if wide {
				words = append(words, uint32(uint64(c)>>32))
			}
			words = append(words, fs.blocks[in.Targets[i+1]])
		}
		e.emit(opSwitch, words...)
	case ir.OpRet:
		if len(a) == 0 {
			e.emit(opReturn)
		} else {
			e.emit(opReturnValue, e.val(a[0]))
		}
	case ir.OpKill:
		e.emit(opKill)
	case ir.OpUnreachable:
		e.emit(opUnreachable)
	default:
		e.unsupported(in.Pos, "opcode %s", in.Op)
	}
}

func (e *emitter) calleeID(f *ir.Func) uint32 {
	id, ok := e.fids[f]
	if !ok {
		e.fail(e.fs.pos, "call to @%s, which was not emitted", f.Name)
		return 1
	}
	return id
}

func (e *emitter) noContraction(in *ir.Inst, id uint32) {
	if in.Precise && skind(in.Ty) == 'f' {
		e.decorate(id, decNoContraction)
	}
}

func compareOp(o ir.Op, k byte) op {
	switch k {
	case 'b':
		if o == ir.OpEq {
			return opLogicalEqual
		}
		return opLogicalNotEqual
	case 'f':
		switch o {
		case ir.OpEq:
			return opFOrdEqual
		case ir.OpNe:
			return opFUnordNotEqual // HLSL's != is true for NaN
		case ir.OpLt:
			return opFOrdLessThan
		case ir.OpLe:
			return opFOrdLessThanEqual
		case ir.OpGt:
			return opFOrdGreaterThan
		}
		return opFOrdGreaterThanEqual
	}
	signed := k == 's'
	switch o {
	case ir.OpEq:
		return opIEqual
	case ir.OpNe:
		return opINotEqual
	case ir.OpLt:
		if signed {
			return opSLessThan
		}
		return opULessThan
	case ir.OpLe:
		if signed {
			return opSLessThanEqual
		}
		return opULessThanEqual
	case ir.OpGt:
		if signed {
			return opSGreaterThan
		}
		return opUGreaterThan
	}
	if signed {
		return opSGreaterThanEqual
	}
	return opUGreaterThanEqual
}

func arithOp(o ir.Op, k byte) op {
	switch o {
	case ir.OpAdd:
		if k == 'f' {
			return opFAdd
		}
		return opIAdd
	case ir.OpSub:
		if k == 'f' {
			return opFSub
		}
		return opISub
	case ir.OpMul:
		if k == 'f' {
			return opFMul
		}
		return opIMul
	case ir.OpDiv:
		switch k {
		case 'f':
			return opFDiv
		case 's':
			return opSDiv
		}
		return opUDiv
	}
	switch k { // Rem: C's remainder, taking the dividend's sign
	case 'f':
		return opFRem
	case 's':
		return opSRem
	}
	return opUMod
}

// perColumn applies f to each column (HLSL row) of matrix operands and rebuilds the matrix; SPIR-V's
// arithmetic instructions do not take matrices.
func (e *emitter) perColumn(in *ir.Inst, res uint32, t *ir.Type, _ []uint32, f func(x, y, colType uint32) uint32) {
	col := e.typ(e.ts.Vector(t.Elem, t.Cols))
	parts := make([]uint32, t.Rows)
	for i := 0; i < t.Rows; i++ {
		x := e.emitR(opCompositeExtract, col, e.val(in.Args[0]), uint32(i))
		var y uint32
		if len(in.Args) > 1 {
			y = e.emitR(opCompositeExtract, col, e.val(in.Args[1]), uint32(i))
		}
		parts[i] = f(x, y, col)
		e.noContraction(in, parts[i])
	}
	e.emit(opCompositeConstruct, append([]uint32{e.typ(t), res}, parts...)...)
}

func (e *emitter) arith(in *ir.Inst, res uint32) {
	a := in.Args
	x, y := e.vecOf(a[0].Type()), e.vecOf(a[1].Type())
	k := skind(x)
	if in.Op == ir.OpMul && x != y {
		switch {
		case x.Kind == ir.KVector && y.Kind != ir.KVector && y.Kind != ir.KMatrix:
			e.emit(opVectorTimesScalar, e.rtype(in), res, e.val(a[0]), e.val(a[1]))
		case y.Kind == ir.KVector && x.Kind != ir.KVector && x.Kind != ir.KMatrix:
			e.emit(opVectorTimesScalar, e.rtype(in), res, e.val(a[1]), e.val(a[0]))
		case x.Kind == ir.KMatrix:
			e.emit(opMatrixTimesScalar, e.rtype(in), res, e.val(a[0]), e.val(a[1]))
		default:
			e.emit(opMatrixTimesScalar, e.rtype(in), res, e.val(a[1]), e.val(a[0]))
		}
		e.noContraction(in, res)
		return
	}
	o := arithOp(in.Op, k)
	if x.Kind == ir.KMatrix {
		e.perColumn(in, res, x, nil, func(p, q, ct uint32) uint32 { return e.emitR(o, ct, p, q) })
		return
	}
	e.emit(o, e.rtype(in), res, e.val(a[0]), e.val(a[1]))
	e.noContraction(in, res)
}

// compositeIndices maps IR extract/insert indices to SPIR-V's: a matrix with one row or one column is a
// vector or scalar there, so the row index (always 0) or column index (always 0) disappears.
func (e *emitter) compositeIndices(t *ir.Type, idx []int64) []uint32 {
	var out []uint32
	for _, ix := range idx {
		switch t.Kind {
		case ir.KMatrix:
			if t.Rows == 1 {
				// the row is the whole vector; the next index (if any) addresses its components
				t = e.ts.RowType(t)
				continue
			}
			out = append(out, uint32(ix))
			t = e.ts.RowType(t)
			continue
		case ir.KStruct:
			out = append(out, uint32(ix))
			t = t.Fields[ix].Type
			continue
		}
		out = append(out, uint32(ix))
		if t.Kind == ir.KArray || t.Kind == ir.KVector {
			t = t.Elem
		}
	}
	return out
}

func (e *emitter) chain(in *ir.Inst, res uint32) {
	a := in.Args
	blk := e.isBlockPtr(a[0])
	cur := a[0].Type().Elem
	space := a[0].Type().Space
	var idx []uint32
	for _, ix := range a[1:] {
		var id uint32
		if c, ok := ix.(*ir.Const); ok && c.Kind == ir.ConstScalar {
			id = e.constIndex(c)
		} else {
			id = e.val(ix)
			if (space == ir.SpaceUniformConstant || isBlockSpace(space)) && cur.Kind == ir.KArray {
				if cur.N != 0 { // a runtime array is indexed through RuntimeDescriptorArray instead
					e.dynamicIndexCap(cur, space)
				}
				if in.NonUniform {
					e.nonUniformCap(cur, space)
				}
			}
		}
		if cur.Kind != ir.KArray {
			blk = false
		}
		switch cur.Kind {
		case ir.KMatrix:
			if cur.Rows == 1 {
				cur = e.ts.RowType(cur)
				continue // the row is the whole SPIR-V vector
			}
			cur = e.ts.RowType(cur)
		case ir.KStruct:
			v, _ := constIdx(ix)
			cur = cur.Fields[v].Type
		default:
			cur = cur.Elem
		}
		idx = append(idx, id)
	}
	e.fs.blockPtr[in] = blk
	e.emit(opAccessChain, append([]uint32{e.rtype(in), res, e.val(a[0])}, idx...)...)
}

func constIdx(v ir.Value) (int, bool) {
	c, ok := v.(*ir.Const)
	if !ok || c.Kind != ir.ConstScalar {
		return 0, false
	}
	return int(c.Bits), true
}

// constIndex returns a 32-bit constant for a constant index of any integer type.
func (e *emitter) constIndex(c *ir.Const) uint32 {
	if c.Ty.Width == 32 {
		return e.constant(c)
	}
	return e.i32(int32(c.Bits))
}

func (e *emitter) dynamicIndexCap(arr *ir.Type, sp ir.Space) {
	core := arr
	for core.Kind == ir.KArray {
		core = core.Elem
	}
	switch {
	case core.Kind == ir.KSampler || core.Kind == ir.KImage && !core.Storage:
		e.cap(capSampledImageArrayDynamic)
	case core.Kind == ir.KImage:
		e.cap(capStorageImageArrayDynamic)
	case sp == ir.SpaceUniform:
		e.cap(capUniformBufferArrayDynamic)
	case sp == ir.SpaceStorage:
		e.cap(capStorageBufferArrayDynamic)
	}
}

func (e *emitter) loadValue(t *ir.Type, p uint32, sp ir.Space, res uint32) uint32 {
	if res == 0 {
		res = e.newID()
	}
	plain := t.Plain()
	if t != plain && (t.Kind == ir.KStruct || t.Kind == ir.KArray) {
		var parts []uint32
		switch t.Kind {
		case ir.KStruct:
			for i, f := range t.Fields {
				parts = append(parts, e.loadValue(f.Type, e.memberPtr(sp, f.Type, p, e.i32(int32(i))), sp, 0))
			}
		default:
			if t.N == 0 || t.N > 4096 {
				e.unsupported(e.fs.pos, "cannot load a whole array of %d elements from a laid-out buffer", t.N)
				return res
			}
			for i := 0; i < t.N; i++ {
				parts = append(parts, e.loadValue(t.Elem, e.memberPtr(sp, t.Elem, p, e.i32(int32(i))), sp, 0))
			}
		}
		if e.charge(len(parts)) {
			e.emit(opCompositeConstruct, append([]uint32{e.typ(plain), res}, parts...)...)
		}
		return res
	}
	e.emit(opLoad, append([]uint32{e.typ(plain), res, p}, e.memOps(sp)...)...)
	return res
}

func (e *emitter) charge(n int) bool {
	e.fs.budget -= n + 2
	if e.fs.budget < 0 {
		e.unsupported(e.fs.pos, "aggregate copy between a buffer and a variable is too large to unroll")
		return false
	}
	return true
}

func (e *emitter) memberPtr(sp ir.Space, member *ir.Type, base, idx uint32) uint32 {
	if !e.charge(1) {
		return 1
	}
	return e.emitR(opAccessChain, e.ptrType(e.ts.Pointer(sp, member), false), base, idx)
}

func (e *emitter) storeValue(t *ir.Type, p uint32, sp ir.Space, v uint32) {
	plain := t.Plain()
	if t != plain && (t.Kind == ir.KStruct || t.Kind == ir.KArray) {
		switch t.Kind {
		case ir.KStruct:
			for i, f := range t.Fields {
				x := e.emitR(opCompositeExtract, e.typ(f.Type.Plain()), v, uint32(i))
				e.storeValue(f.Type, e.memberPtr(sp, f.Type, p, e.i32(int32(i))), sp, x)
			}
		default:
			if t.N == 0 || t.N > 4096 {
				e.unsupported(e.fs.pos, "cannot store a whole array of %d elements to a laid-out buffer", t.N)
				return
			}
			for i := 0; i < t.N; i++ {
				x := e.emitR(opCompositeExtract, e.typ(t.Elem.Plain()), v, uint32(i))
				e.storeValue(t.Elem, e.memberPtr(sp, t.Elem, p, e.i32(int32(i))), sp, x)
			}
		}
		return
	}
	e.emit(opStore, append([]uint32{p, v}, e.memOps(sp)...)...)
}

func (e *emitter) construct(in *ir.Inst, res uint32) {
	t := in.Ty
	args := make([]uint32, len(in.Args))
	for i, v := range in.Args {
		args[i] = e.val(v)
	}
	switch t.Kind {
	case ir.KVector:
		if len(args) == 1 && in.Args[0].Type() == t.Elem {
			for len(args) < t.N {
				args = append(args, args[0])
			}
		}
	case ir.KCoop:
		e.emit(opCompositeConstruct, e.typ(t), res, args[0])
		return
	case ir.KMatrix:
		row := e.ts.RowType(t)
		if len(args) == t.Rows*t.Cols && t.Rows*t.Cols > 1 {
			if t.Cols > 1 {
				rows := make([]uint32, t.Rows)
				for r := 0; r < t.Rows; r++ {
					rows[r] = e.emitR(opCompositeConstruct, e.typ(row), args[r*t.Cols:(r+1)*t.Cols]...)
				}
				args = rows
			}
		}
		if t.Rows == 1 && t.Cols == 1 || t.Rows == 1 {
			e.emit(opCopyObject, e.typ(t), res, args[0])
			return
		}
	}
	e.emit(opCompositeConstruct, append([]uint32{e.typ(t), res}, args...)...)
}

func (e *emitter) convert(in *ir.Inst, res uint32) {
	src, dst := in.Args[0].Type(), in.Ty
	x := e.val(in.Args[0])
	rt := e.typ(dst)
	sk, dk := skind(src), skind(dst)
	ss, ds := src.ScalarOf(), dst.ScalarOf()
	switch {
	case src == dst:
		e.emit(opCopyObject, rt, res, x)
	case sk == 'b':
		one, zero := e.splatOf(dst, 1), e.splatOf(dst, 0)
		e.emit(opSelect, rt, res, x, one, zero)
	case dk == 'b':
		zero := e.splatOf(src, 0)
		if sk == 'f' {
			e.emit(opFUnordNotEqual, rt, res, x, zero)
		} else {
			e.emit(opINotEqual, rt, res, x, zero)
		}
	case sk != 'f' && dk != 'f':
		switch {
		case ss.Width == ds.Width:
			e.emit(opBitcast, rt, res, x)
		case sk == 's':
			e.emit(opSConvert, rt, res, x)
		case ds.Signed:
			// UConvert zero-extends but needs an unsigned result type (SPIR-V 3.37.11): widen, then reinterpret.
			ut := e.ts.Int(ds.Width, false)
			if dst.Kind == ir.KVector {
				ut = e.ts.Vector(ut, dst.N)
			}
			e.emit(opBitcast, rt, res, e.emitR(opUConvert, e.typ(ut), x))
		default:
			e.emit(opUConvert, rt, res, x)
		}
	case sk != 'f':
		if sk == 's' {
			e.emit(opConvertSToF, rt, res, x)
		} else {
			e.emit(opConvertUToF, rt, res, x)
		}
	case dk != 'f':
		if dk == 's' {
			e.emit(opConvertFToS, rt, res, x)
		} else {
			e.emit(opConvertFToU, rt, res, x)
		}
	default: // float to float
		if ss == ds {
			e.emit(opCopyObject, rt, res, x)
		} else if (ss.BF16 && ds.Width != 32) || (ds.BF16 && ss.Width != 32) {
			// bfloat16 converts only to and from 32-bit float (SPV_KHR_bfloat16): go through it.
			mid := e.typ(e.ts.Vector(e.ts.F32, 2))
			_ = mid
			f32 := e.ts.F32
			if src.Kind == ir.KVector {
				f32v := e.ts.Vector(e.ts.F32, src.N)
				m := e.emitR(opFConvert, e.typ(f32v), x)
				e.emit(opFConvert, rt, res, m)
			} else {
				m := e.emitR(opFConvert, e.typ(f32), x)
				e.emit(opFConvert, rt, res, m)
			}
		} else {
			e.emit(opFConvert, rt, res, x)
		}
	}
}

// splatOf returns a constant of the scalar or vector type like with each component the numeric value v
// (0 or 1) in that type's own representation.
func (e *emitter) splatOf(t *ir.Type, v uint64) uint32 {
	s := t.ScalarOf()
	var bits uint64
	if s.Kind == ir.KFloat && v == 1 {
		switch {
		case s.BF16:
			bits = 0x3f80
		case s.Width == 16:
			bits = 0x3c00
		case s.Width == 32:
			bits = 0x3f800000
		default:
			bits = 0x3ff0000000000000
		}
	} else {
		bits = v
	}
	return e.splat(t, bits)
}

func (e *emitter) nonUniformCap(arr *ir.Type, sp ir.Space) {
	core := arr
	for core.Kind == ir.KArray {
		core = core.Elem
	}
	switch {
	case core.Kind == ir.KSampler || core.Kind == ir.KImage && !core.Storage:
		e.cap(capSampledImageNonUniform)
	case core.Kind == ir.KImage:
		e.cap(capStorageImageNonUniform)
	case sp == ir.SpaceUniform:
		e.cap(capUniformBufferNonUniform)
	case sp == ir.SpaceStorage:
		e.cap(capStorageBufferNonUniform)
	}
}
