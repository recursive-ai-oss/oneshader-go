package spirv

import (
	"recursiveai.org/go/oneshader/ir"
)

func (e *emitter) glExt(in *ir.Inst, res uint32, inst uint32, args ...ir.Value) {
	ids := []uint32{e.rtype(in), res, e.glslID(), inst}
	for _, a := range args {
		ids = append(ids, e.val(a))
	}
	e.emit(opExtInst, ids...)
}

func (e *emitter) intrinsic(in *ir.Inst, res uint32) {
	a := in.Args
	k := skind(a[0].Type())
	pick := func(f, s, u uint32) uint32 {
		switch k {
		case 'f':
			return f
		case 's':
			return s
		}
		return u
	}
	direct := func(o op) { e.emit(o, e.rtype(in), res, e.val(a[0])) }
	switch ir.Intrinsic(in.Kind) {
	case ir.IntrAbs:
		e.glExt(in, res, pick(glFAbs, glSAbs, glSAbs), a...)
	case ir.IntrSign:
		e.glExt(in, res, pick(glFSign, glSSign, glSSign), a...)
	case ir.IntrFloor:
		e.glExt(in, res, glFloor, a...)
	case ir.IntrCeil:
		e.glExt(in, res, glCeil, a...)
	case ir.IntrRound:
		e.glExt(in, res, glRoundEven, a...)
	case ir.IntrTrunc:
		e.glExt(in, res, glTrunc, a...)
	case ir.IntrFract:
		e.glExt(in, res, glFract, a...)
	case ir.IntrSqrt:
		e.glExt(in, res, glSqrt, a...)
	case ir.IntrRsqrt:
		e.glExt(in, res, glInverseSqrt, a...)
	case ir.IntrExp:
		e.glExt(in, res, glExp, a...)
	case ir.IntrExp2:
		e.glExt(in, res, glExp2, a...)
	case ir.IntrLog:
		e.glExt(in, res, glLog, a...)
	case ir.IntrLog2:
		e.glExt(in, res, glLog2, a...)
	case ir.IntrPow:
		e.glExt(in, res, glPow, a...)
	case ir.IntrSin:
		e.glExt(in, res, glSin, a...)
	case ir.IntrCos:
		e.glExt(in, res, glCos, a...)
	case ir.IntrTan:
		e.glExt(in, res, glTan, a...)
	case ir.IntrAsin:
		e.glExt(in, res, glAsin, a...)
	case ir.IntrAcos:
		e.glExt(in, res, glAcos, a...)
	case ir.IntrAtan:
		e.glExt(in, res, glAtan, a...)
	case ir.IntrAtan2:
		e.glExt(in, res, glAtan2, a...)
	case ir.IntrSinh:
		e.glExt(in, res, glSinh, a...)
	case ir.IntrCosh:
		e.glExt(in, res, glCosh, a...)
	case ir.IntrTanh:
		e.glExt(in, res, glTanh, a...)
	case ir.IntrMin:
		e.glExt(in, res, pick(glFMin, glSMin, glUMin), a...)
	case ir.IntrMax:
		e.glExt(in, res, pick(glFMax, glSMax, glUMax), a...)
	case ir.IntrClamp:
		e.glExt(in, res, pick(glFClamp, glSClamp, glUClamp), a...)
	case ir.IntrLerp:
		e.glExt(in, res, glFMix, a...)
	case ir.IntrStep:
		e.glExt(in, res, glStep, a...)
	case ir.IntrSmoothstep:
		e.glExt(in, res, glSmoothStep, a...)
	case ir.IntrFma:
		e.glExt(in, res, glFma, a...)
	case ir.IntrLength:
		e.glExt(in, res, glLength, a...)
	case ir.IntrDistance:
		e.glExt(in, res, glDistance, a...)
	case ir.IntrCross:
		e.glExt(in, res, glCross, a...)
	case ir.IntrNormalize:
		e.glExt(in, res, glNormalize, a...)
	case ir.IntrReflect:
		e.glExt(in, res, glReflect, a...)
	case ir.IntrRefract:
		e.glExt(in, res, glRefract, a...)
	case ir.IntrFaceForward:
		e.glExt(in, res, glFaceForward, a...)
	case ir.IntrDeterminant:
		e.glExt(in, res, glDeterminant, a...)
	case ir.IntrDot4AddI8Packed, ir.IntrDot4AddU8Packed:
		// SPV_KHR_integer_dot_product (core in 1.6): OpSDot/OpUDot on 4x8-bit packed operands, then the
		// accumulator is added with a wrapping OpIAdd (the Acc forms saturate, HLSL's dot4add does not).
		e.cap(capDotProduct, capDotProductInput4x8BitPacked)
		e.ext("SPV_KHR_integer_dot_product")
		o := opUDot
		if ir.Intrinsic(in.Kind) == ir.IntrDot4AddI8Packed {
			o = opSDot
		}
		d := e.newID()
		e.emit(o, e.rtype(in), d, e.val(a[0]), e.val(a[1]), 0) // 0 = PackedVectorFormat4x8Bit
		e.emit(opIAdd, e.rtype(in), res, d, e.val(a[2]))
	case ir.IntrInverse:
		e.glExt(in, res, glMatrixInverse, a...)
	case ir.IntrRadians:
		e.glExt(in, res, glRadians, a...)
	case ir.IntrDegrees:
		e.glExt(in, res, glDegrees, a...)
	case ir.IntrIsNan:
		direct(opIsNan)
	case ir.IntrIsInf:
		direct(opIsInf)
	case ir.IntrCountBits:
		direct(opBitCount)
	case ir.IntrReverseBits:
		direct(opBitReverse)
	case ir.IntrFirstBitLow:
		e.glExt(in, res, glFindILsb, a...)
	case ir.IntrFirstBitHigh:
		e.glExt(in, res, pick(glFindSMsb, glFindSMsb, glFindUMsb), a...)
	case ir.IntrPackHalf2x16:
		e.glExt(in, res, glPackHalf2x16, a...)
	case ir.IntrUnpackHalf2x16:
		e.glExt(in, res, glUnpackHalf2x16, a...)
	default:
		e.unsupported(in.Pos, "intrinsic %s", ir.Intrinsic(in.Kind))
	}
}

// deviceScope is the scope of everything visible to the whole dispatch. Under the Vulkan memory model Device scope
// needs the VulkanMemoryModelDeviceScope capability, which Vulkan only offers when the vulkanMemoryModelDeviceScope
// feature is present; QueueFamily scope (SPIR-V 3.27, value 5) covers the same invocations of one dispatch and needs
// nothing, so it is used there, as DXC does.
func (e *emitter) deviceScope() uint32 {
	if e.vmm {
		return e.u32(5)
	}
	return e.u32(1)
}

func (e *emitter) scopeFor(sp ir.Space) uint32 {
	if sp == ir.SpaceWorkgroup {
		return e.u32(2)
	}
	return e.deviceScope()
}

func (e *emitter) atomic(in *ir.Inst, res uint32) {
	a := in.Args
	p := a[0].Type()
	scope, none := e.scopeFor(p.Space), e.u32(0)
	elem := p.Elem
	ptr := uint32(0)
	if in.WideAtomic() {
		elem = a[1].Type()
		g, word := wideRoot(in)
		if g == nil || e.wide[g] == nil {
			e.fail(in.Pos, "a 64-bit word-pair atomic has no buffer view (internal error)")
			return
		}
		half := e.emitR(opShiftRightLogical, e.typ(e.ts.U32), e.val(word), e.u32(1))
		ptr = e.emitR(opAccessChain, e.ptrType(e.ts.Pointer(ir.SpaceStorage, elem), false), e.globalID[e.wide[g]], e.u32(0), half)
	} else {
		ptr = e.val(a[0])
	}
	if elem.Width == 64 {
		e.cap(capInt64Atomics)
	}
	rt := e.rtype(in)
	switch in.Op {
	case ir.OpAtomicLoad:
		e.emit(opAtomicLoad, rt, res, ptr, scope, none)
	case ir.OpAtomicStore:
		e.emit(opAtomicStore, ptr, scope, none, e.val(a[1]))
	case ir.OpAtomicCompEx:
		// SPIR-V takes the new value first, then the comparand.
		e.emit(opAtomicCompareExchange, rt, res, ptr, scope, none, none, e.val(a[2]), e.val(a[1]))
	default:
		e.emit(atomicOpFor(ir.AtomicKind(in.Kind), elem.Signed), rt, res, ptr, scope, none, e.val(a[1]))
	}
}

func atomicOpFor(k ir.AtomicKind, signed bool) op {
	switch k {
	case ir.AtomicAdd:
		return opAtomicIAdd
	case ir.AtomicSub:
		return opAtomicISub
	case ir.AtomicMin:
		return map[bool]op{true: opAtomicSMin, false: opAtomicUMin}[signed]
	case ir.AtomicMax:
		return map[bool]op{true: opAtomicSMax, false: opAtomicUMax}[signed]
	case ir.AtomicAnd:
		return opAtomicAnd
	case ir.AtomicOr:
		return opAtomicOr
	case ir.AtomicXor:
		return opAtomicXor
	}
	return opAtomicExchange
}

// texelPointer emits OpImageTexelPointer for a storage image texel (SPIR-V 3.42.17); atomics on the
// texel use the device scope.
func (e *emitter) texelPointer(img *ir.Type, image, coord uint32) uint32 {
	st := e.typ(img.Elem)
	key := "tp" + itoa(st)
	pt, ok := e.fnTy[key]
	if !ok {
		pt = e.newID()
		put(&e.types, opTypePointer, pt, scImage, st)
		e.fnTy[key] = pt
	}
	return e.emitR(opImageTexelPointer, pt, image, coord, e.u32(0))
}

func (e *emitter) barrier(f ir.BarrierFlags) {
	var sem uint32
	memScope := e.u32(2) // Workgroup
	if f&ir.BarrierGroupMemory != 0 {
		sem |= 0x100
	}
	if f&ir.BarrierDevice != 0 {
		sem |= 0x40 | 0x2 // UniformMemory (buffers) and AcquireRelease below
		memScope = e.deviceScope()
	}
	if f&ir.BarrierImage != 0 {
		sem |= 0x800
	}
	if sem != 0 {
		sem = sem&^0x2 | 0x8 // AcquireRelease
		if e.vmm {
			sem |= 0x2000 | 0x4000 // MakeAvailable, MakeVisible
		}
	}
	if f&ir.BarrierGroupSync != 0 {
		e.emit(opControlBarrier, e.u32(2), memScope, e.u32(sem))
	} else {
		e.emit(opMemoryBarrier, memScope, e.u32(sem))
	}
}

func (e *emitter) wave(in *ir.Inst, res uint32) {
	a := in.Args
	e.cap(capGroupNonUniform)
	sub := e.u32(3) // Subgroup scope
	rt := e.rtype(in)
	k := ir.WaveKind(in.Kind)
	var x *ir.Type
	if len(a) > 0 {
		x = a[0].Type()
	}
	arith := func(f, s, u, i op, group uint32) {
		e.cap(capGroupNonUniformArithmetic)
		o := i
		switch skind(x) {
		case 'f':
			o = f
		case 's':
			o = s
		case 'u':
			o = u
		}
		e.emit(o, rt, res, sub, group, e.val(a[0]))
	}
	switch k {
	case ir.WaveIsFirstLane:
		e.emit(opGroupNonUniformElect, rt, res, sub)
	case ir.WaveAnyTrue:
		e.cap(capGroupNonUniformVote)
		e.emit(opGroupNonUniformAny, rt, res, sub, e.val(a[0]))
	case ir.WaveAllTrue:
		e.cap(capGroupNonUniformVote)
		e.emit(opGroupNonUniformAll, rt, res, sub, e.val(a[0]))
	case ir.WaveAllEqual:
		e.cap(capGroupNonUniformVote)
		e.emit(opGroupNonUniformAllEq, rt, res, sub, e.val(a[0]))
	case ir.WaveBallot:
		e.cap(capGroupNonUniformBallot)
		e.emit(opGroupNonUniformBallot, rt, res, sub, e.val(a[0]))
	case ir.WaveReadLaneAt:
		e.cap(capGroupNonUniformShuffle)
		e.emit(opGroupNonUniformShuffle, rt, res, sub, e.val(a[0]), e.val(a[1]))
	case ir.WaveReadFirst:
		e.cap(capGroupNonUniformBallot)
		e.emit(opGroupNonUniformBcastFirst, rt, res, sub, e.val(a[0]))
	case ir.WaveSum:
		arith(opGroupNonUniformFAdd, opGroupNonUniformIAdd, opGroupNonUniformIAdd, opGroupNonUniformIAdd, 0)
	case ir.WaveProduct:
		arith(opGroupNonUniformFMul, opGroupNonUniformIMul, opGroupNonUniformIMul, opGroupNonUniformIMul, 0)
	case ir.WaveMin:
		arith(opGroupNonUniformFMin, opGroupNonUniformSMin, opGroupNonUniformUMin, 0, 0)
	case ir.WaveMax:
		arith(opGroupNonUniformFMax, opGroupNonUniformSMax, opGroupNonUniformUMax, 0, 0)
	case ir.WaveBitAnd:
		arith(opGroupNonUniformBitAnd, opGroupNonUniformBitAnd, opGroupNonUniformBitAnd, opGroupNonUniformBitAnd, 0)
	case ir.WaveBitOr:
		arith(opGroupNonUniformBitOr, opGroupNonUniformBitOr, opGroupNonUniformBitOr, opGroupNonUniformBitOr, 0)
	case ir.WaveBitXor:
		arith(opGroupNonUniformBitXor, opGroupNonUniformBitXor, opGroupNonUniformBitXor, opGroupNonUniformBitXor, 0)
	case ir.WavePrefixSum:
		arith(opGroupNonUniformFAdd, opGroupNonUniformIAdd, opGroupNonUniformIAdd, opGroupNonUniformIAdd, 2)
	case ir.WavePrefixProduct:
		arith(opGroupNonUniformFMul, opGroupNonUniformIMul, opGroupNonUniformIMul, opGroupNonUniformIMul, 2)
	case ir.WaveCountBits, ir.WavePrefixCountBits:
		e.cap(capGroupNonUniformBallot)
		b := e.emitR(opGroupNonUniformBallot, e.typ(e.ts.Vector(e.ts.U32, 4)), sub, e.val(a[0]))
		g := uint32(0)
		if k == ir.WavePrefixCountBits {
			g = 2
		}
		e.emit(opGroupNonUniformBallotBitCount, rt, res, sub, g, b)
	case ir.QuadSwapX, ir.QuadSwapY, ir.QuadSwapDiagonal:
		e.cap(capGroupNonUniformQuad)
		e.emit(opGroupNonUniformQuadSwap, rt, res, sub, e.val(a[0]), e.u32(uint32(k-ir.QuadSwapX)))
	case ir.QuadReadLaneAt:
		e.cap(capGroupNonUniformQuad)
		e.emit(opGroupNonUniformQuadBroadcast, rt, res, sub, e.val(a[0]), e.val(a[1]))
	default:
		e.fail(in.Pos, "wave operation %s has no SPIR-V form", k)
	}
}

func (e *emitter) offsetConst(in *ir.Inst, imm []int64, dims int) (uint32, bool) {
	if len(imm) == 0 {
		return 0, false
	}
	if len(imm) != dims {
		e.fail(in.Pos, "%s texel offset has %d values for a %d-dimensional image", in.Op, len(imm), dims)
		return 0, false
	}
	if dims == 1 {
		return e.i32(int32(imm[0])), true
	}
	el := make([]uint32, dims)
	for i, v := range imm {
		el[i] = e.i32(int32(v))
	}
	return e.composite(e.ts.Vector(e.ts.I32, dims), el), true
}

func texDims(t *ir.Type) int {
	switch t.Dim {
	case ir.Dim1D, ir.DimBuffer:
		return 1
	case ir.Dim2D:
		return 2
	}
	return 3
}

func (e *emitter) loadHandle(v ir.Value) uint32 {
	t := v.Type().Elem
	id := e.emitR(opLoad, e.typ(t), e.val(v))
	if in, ok := v.(*ir.Inst); ok && in.NonUniform {
		e.cap(capShaderNonUniform)
		e.decorate(id, decNonUniform)
	}
	return id
}

func (e *emitter) texture(in *ir.Inst, res uint32) {
	a := in.Args
	img := a[0].Type().Elem
	rt := e.rtype(in)
	var offs uint32
	var hasOff bool
	switch in.Op {
	case ir.OpTexQueryLevels:
		e.cap(capImageQuery)
		e.emit(opImageQueryLevels, rt, res, e.loadHandle(a[0]))
		return
	case ir.OpTexQuerySamples:
		e.cap(capImageQuery)
		e.emit(opImageQuerySamples, rt, res, e.loadHandle(a[0]))
		return
	case ir.OpTexQuerySize:
		e.cap(capImageQuery)
		h := e.loadHandle(a[0])
		if !img.Storage && !img.MS && img.Dim != ir.DimBuffer {
			lvl := e.i32(0)
			if len(a) == 2 {
				lvl = e.val(a[1])
			}
			e.emit(opImageQuerySizeLod, rt, res, h, lvl)
		} else {
			e.emit(opImageQuerySize, rt, res, h)
		}
		return
	case ir.OpTexAtomic, ir.OpTexAtomicCompEx:
		ptr := e.texelPointer(img, e.val(a[0]), e.val(a[1]))
		scope, none := e.deviceScope(), e.u32(0)
		if in.Op == ir.OpTexAtomicCompEx {
			e.emit(opAtomicCompareExchange, rt, res, ptr, scope, none, none, e.val(a[3]), e.val(a[2]))
		} else {
			e.emit(atomicOpFor(ir.AtomicKind(in.Kind), img.Elem.Signed), rt, res, ptr, scope, none, e.val(a[2]))
		}
		return
	case ir.OpTexQueryLod:
		e.cap(capImageQuery)
		h, s := e.loadHandle(a[0]), e.loadHandle(a[1])
		si := e.emitR(opSampledImage, e.sampledImageType(e.typ(img)), h, s)
		e.emit(opImageQueryLod, rt, res, si, e.val(a[2]))
		return
	case ir.OpTexStore:
		if img.Format == "" {
			e.cap(capStorageImageWriteNoFmt)
		}
		e.emit(opImageWrite, e.loadHandle(a[0]), e.val(a[1]), e.val(a[2]))
		return
	case ir.OpTexLoad:
		h := e.loadHandle(a[0])
		offs, hasOff = e.offsetConst(in, in.Imm, texDims(img))
		var mask uint32
		var ops []uint32
		// image operands follow the mask in ascending bit order: Lod (0x2), ConstOffset (0x8), Sample (0x40)
		if len(a) == 3 && !img.MS {
			mask |= 0x2
			ops = append(ops, e.val(a[2]))
		} else if len(a) == 2 && !img.Storage && !img.MS && img.Dim != ir.DimBuffer {
			mask |= 0x2
			ops = append(ops, e.i32(0))
		}
		if hasOff {
			mask |= 0x8
			ops = append(ops, offs)
		}
		if len(a) == 3 && img.MS {
			mask |= 0x40
			ops = append(ops, e.val(a[2]))
		}
		o := opImageFetch
		if img.Storage {
			o = opImageRead
			if img.Format == "" {
				e.cap(capStorageImageReadNoFmt)
			}
		}
		args := []uint32{rt, res, h, e.val(a[1])}
		if mask != 0 {
			args = append(args, mask)
			args = append(args, ops...)
		}
		e.emit(o, args...)
		return
	}
	// sampling and gathering
	h, s := e.loadHandle(a[0]), e.loadHandle(a[1])
	si := e.emitR(opSampledImage, e.sampledImageType(e.typ(img)), h, s)
	if in0, ok := a[0].(*ir.Inst); ok && in0.NonUniform {
		e.decorate(si, decNonUniform)
	} else if in1, ok := a[1].(*ir.Inst); ok && in1.NonUniform {
		e.decorate(si, decNonUniform)
	}
	coord := e.val(a[2])
	imm := in.Imm
	if in.Op == ir.OpTexGather || in.Op == ir.OpTexGatherCmp {
		imm = imm[1:]
	}
	offs, hasOff = e.offsetConst(in, imm, texDims(img))
	var mask uint32
	var ops []uint32
	add := func(bit uint32, id uint32) { mask |= bit; ops = append(ops, id) }
	var o op
	var extra []uint32
	switch in.Op {
	case ir.OpTexSample:
		o = opImageSampleImplicitLod
	case ir.OpTexSampleBias:
		o = opImageSampleImplicitLod
		add(0x1, e.val(a[3]))
	case ir.OpTexSampleLevel:
		o = opImageSampleExplicitLod
		add(0x2, e.val(a[3]))
	case ir.OpTexSampleGrad:
		o = opImageSampleExplicitLod
		add(0x4, e.val(a[3]))
		ops = append(ops, e.val(a[4]))
	case ir.OpTexSampleCmp:
		o = opImageSampleDrefImplLod
		extra = []uint32{e.val(a[3])}
	case ir.OpTexSampleCmpLvl0:
		o = opImageSampleDrefExplLod
		extra = []uint32{e.val(a[3])}
		add(0x2, e.scalar(e.ts.F32, 0))
	case ir.OpTexGather:
		o = opImageGather
		extra = []uint32{e.u32(uint32(in.Imm[0]))}
	case ir.OpTexGatherCmp:
		o = opImageDrefGather
		extra = []uint32{e.val(a[3])}
	}
	if hasOff {
		add(0x8, offs)
	}
	args := append([]uint32{rt, res, si, coord}, extra...)
	if mask != 0 {
		args = append(args, mask)
		args = append(args, ops...)
	}
	e.emit(o, args...)
}
