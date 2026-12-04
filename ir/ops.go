package ir

// Op is an instruction opcode.
type Op uint8

// Opcodes. Arithmetic and comparisons are component-wise; signedness and float-versus-integer come from
// the operand type. Operand shapes are listed in opInfo and checked by Verify.
const (
	OpInvalid Op = iota

	// Memory.

	OpAlloca      // -> ptr(function, T); Ty is the pointer type
	OpLoad        // ptr -> plain pointee
	OpStore       // ptr, value
	OpAccessChain // ptr, index... -> ptr

	// Arithmetic.

	OpAdd
	OpSub
	OpMul // also vector*scalar and matrix*scalar, in either order
	OpDiv
	OpRem
	OpNeg
	OpAnd
	OpOr
	OpXor
	OpNot
	OpShl
	OpShr // arithmetic for signed, logical for unsigned
	OpMatMul
	OpTranspose
	OpDot
	OpEq
	OpNe
	OpLt
	OpLe
	OpGt
	OpGe
	OpSelect // cond, a, b
	OpAny
	OpAll

	// Conversions and composites.

	OpConvert    // numeric or bool conversion; Ty is the destination
	OpBitcast    // same size reinterpretation; Ty is the destination
	OpConstruct  // Ty from scalars, vectors, rows or elements; one scalar splats a vector or cooperative matrix
	OpExtract    // aggregate, Imm = constant indices
	OpInsert     // aggregate, value, Imm = constant indices
	OpExtractDyn // vector, index
	OpInsertDyn  // vector, value, index
	OpShuffle    // a, b, Imm = component indices (-1 undefined)

	// Calls.

	OpCall       // Callee, args
	OpIntrinsic  // Kind = Intrinsic, args
	OpDerivative // Kind = Deriv, value

	// Atomics and barriers.

	OpAtomic       // Kind = AtomicKind, ptr, value
	OpAtomicCompEx // ptr, comparand, value
	OpAtomicLoad   // ptr
	OpAtomicStore  // ptr, value
	OpBarrier      // Imm[0] = BarrierFlags

	// Wave.

	OpWave // Kind = WaveKind, args

	// Textures; resource operands are pointers.

	OpTexSample        // tex, sampler, coord; Imm = texel offset
	OpTexSampleBias    // tex, sampler, coord, bias
	OpTexSampleLevel   // tex, sampler, coord, level
	OpTexSampleGrad    // tex, sampler, coord, ddx, ddy
	OpTexSampleCmp     // tex, sampler, coord, reference
	OpTexSampleCmpLvl0 // tex, sampler, coord, reference
	OpTexGather        // tex, sampler, coord; Imm[0] = component, then offset
	OpTexLoad          // tex, coord [, level or sample]; Imm = offset
	OpTexStore         // tex, coord, value
	OpTexQuerySize     // tex [, level]; Ty = int or vector of uint
	OpTexQueryLevels   // tex -> u32
	OpTexQuerySamples  // tex -> u32

	// Cooperative matrices.

	OpCoopLoad   // ptr to element, stride; Imm[0] = 0 row-major, 1 column-major; Ty = coop
	OpCoopStore  // ptr, matrix, stride; Imm[0] layout
	OpCoopMulAdd // a, b, c
	OpCoopLength // matrix -> u32

	// Terminators and SSA.

	OpPhi // Args[i] arrives from Targets[i]
	OpBr
	OpCondBr // cond; Targets = [then, else]
	OpSwitch // selector; Targets = [default, case...]; Imm = case values
	OpRet
	OpKill
	OpUnreachable

	// OpTexGatherCmp and the opcodes after it were appended after the first release of the opcode numbering.
	OpTexGatherCmp    // tex, sampler, coord, reference; Imm[0] = 0, then offset
	OpTexQueryLod     // tex, sampler, coord -> vec2 f32: clamped and unclamped level of detail
	OpTexAtomic       // Kind = AtomicKind; storage image, coord, value -> original value
	OpTexAtomicCompEx // storage image, coord, comparand, value -> original value
	OpBufferLength    // pointer to a storage block whose last member is a runtime array -> u32 element count

	numOps
)

var opNames = [...]string{
	OpInvalid: "invalid", OpAlloca: "alloca", OpLoad: "load", OpStore: "store", OpAccessChain: "chain",
	OpAdd: "add", OpSub: "sub", OpMul: "mul", OpDiv: "div", OpRem: "rem", OpNeg: "neg", OpAnd: "and", OpOr: "or",
	OpXor: "xor", OpNot: "not", OpShl: "shl", OpShr: "shr", OpMatMul: "matmul", OpTranspose: "transpose", OpDot: "dot",
	OpEq: "eq", OpNe: "ne", OpLt: "lt", OpLe: "le", OpGt: "gt", OpGe: "ge", OpSelect: "select", OpAny: "any", OpAll: "all",
	OpConvert: "convert", OpBitcast: "bitcast", OpConstruct: "construct", OpExtract: "extract", OpInsert: "insert",
	OpExtractDyn: "extractdyn", OpInsertDyn: "insertdyn", OpShuffle: "shuffle",
	OpCall: "call", OpIntrinsic: "intrinsic", OpDerivative: "deriv",
	OpAtomic: "atomic", OpAtomicCompEx: "atomiccmpxchg", OpAtomicLoad: "atomicload", OpAtomicStore: "atomicstore", OpBarrier: "barrier",
	OpWave:      "wave",
	OpTexSample: "tex.sample", OpTexSampleBias: "tex.samplebias", OpTexSampleLevel: "tex.samplelevel", OpTexSampleGrad: "tex.samplegrad",
	OpTexSampleCmp: "tex.samplecmp", OpTexSampleCmpLvl0: "tex.samplecmplz", OpTexGather: "tex.gather", OpTexLoad: "tex.load",
	OpTexStore: "tex.store", OpTexQuerySize: "tex.size", OpTexQueryLevels: "tex.levels", OpTexQuerySamples: "tex.samples",
	OpCoopLoad: "coop.load", OpCoopStore: "coop.store", OpCoopMulAdd: "coop.muladd", OpCoopLength: "coop.length",
	OpTexGatherCmp: "tex.gathercmp", OpTexQueryLod: "tex.lod", OpTexAtomic: "tex.atomic", OpTexAtomicCompEx: "tex.atomiccmpxchg", OpBufferLength: "bufferlength",
	OpPhi: "phi", OpBr: "br", OpCondBr: "condbr", OpSwitch: "switch", OpRet: "ret", OpKill: "kill", OpUnreachable: "unreachable",
}

// String returns the name of the op as the text form spells it.
func (o Op) String() string {
	if int(o) < len(opNames) && opNames[o] != "" {
		return opNames[o]
	}
	return "op?"
}

// IsTerminator reports whether o ends a block.
func (o Op) IsTerminator() bool {
	switch o {
	case OpBr, OpCondBr, OpSwitch, OpRet, OpKill, OpUnreachable:
		return true
	}
	return false
}

// HasResult reports whether an instruction with this opcode defines a value. Call and the opcodes that
// may return nothing are decided per instruction by its type; see Inst.HasValue.
func (o Op) hasResult() bool {
	switch o {
	case OpStore, OpAtomicStore, OpBarrier, OpTexStore, OpCoopStore, OpBr, OpCondBr, OpSwitch, OpRet, OpKill, OpUnreachable, OpInvalid:
		return false
	}
	return true
}

var opByName = func() map[string]Op {
	m := map[string]Op{}
	for i := Op(1); i < numOps; i++ {
		m[opNames[i]] = i
	}
	return m
}()

// Intrinsic is the function an OpIntrinsic computes. Arguments follow the HLSL intrinsic.
type Intrinsic uint8

// Intrinsics.
const (
	IntrAbs Intrinsic = iota
	IntrSign
	IntrFloor
	IntrCeil
	IntrRound // round half to even, as HLSL's round
	IntrTrunc
	IntrFract
	IntrSqrt
	IntrRsqrt
	IntrExp
	IntrExp2
	IntrLog
	IntrLog2
	IntrPow
	IntrSin
	IntrCos
	IntrTan
	IntrAsin
	IntrAcos
	IntrAtan
	IntrAtan2
	IntrSinh
	IntrCosh
	IntrTanh
	IntrMin
	IntrMax
	IntrClamp
	IntrLerp
	IntrStep
	IntrSmoothstep
	IntrFma
	IntrLength
	IntrDistance
	IntrCross
	IntrNormalize
	IntrReflect
	IntrRefract
	IntrFaceForward
	IntrDeterminant
	IntrInverse
	IntrRadians
	IntrDegrees
	IntrIsNan
	IntrIsInf
	IntrCountBits
	IntrReverseBits
	IntrFirstBitLow
	IntrFirstBitHigh
	IntrPackHalf2x16
	IntrUnpackHalf2x16
	IntrDot4AddI8Packed // dot4add_i8packed(a u32, b u32, acc i32) i32: four signed bytes of a and b multiplied pairwise, summed with acc
	IntrDot4AddU8Packed // dot4add_u8packed(a u32, b u32, acc u32) u32, with unsigned bytes
	numIntrinsics
)

var intrNames = [...]string{"abs", "sign", "floor", "ceil", "round", "trunc", "fract", "sqrt", "rsqrt", "exp", "exp2", "log", "log2",
	"pow", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "min", "max", "clamp", "lerp", "step",
	"smoothstep", "fma", "length", "distance", "cross", "normalize", "reflect", "refract", "faceforward", "determinant", "inverse",
	"radians", "degrees", "isnan", "isinf", "countbits", "reversebits", "firstbitlow", "firstbithigh", "packhalf2x16",
	"unpackhalf2x16", "dot4add_i8packed", "dot4add_u8packed"}

// String returns the name of the intrinsic as the text form spells it.
func (i Intrinsic) String() string {
	if int(i) < len(intrNames) {
		return intrNames[i]
	}
	return "intr?"
}

// Deriv is a screen-space derivative.
type Deriv uint8

// Derivatives.
const (
	DerivDdx Deriv = iota
	DerivDdy
	DerivDdxCoarse
	DerivDdyCoarse
	DerivDdxFine
	DerivDdyFine
	DerivFwidth
	numDerivs
)

var derivNames = [...]string{"ddx", "ddy", "ddx_coarse", "ddy_coarse", "ddx_fine", "ddy_fine", "fwidth"}

// String returns the name of the deriv as the text form spells it.
func (d Deriv) String() string {
	if int(d) < len(derivNames) {
		return derivNames[d]
	}
	return "deriv?"
}

// AtomicKind is the read-modify-write an OpAtomic performs; it returns the original value.
type AtomicKind uint8

// Atomic kinds.
const (
	AtomicAdd AtomicKind = iota
	AtomicSub
	AtomicMin
	AtomicMax
	AtomicAnd
	AtomicOr
	AtomicXor
	AtomicExchange
	numAtomics
)

var atomicNames = [...]string{"add", "sub", "min", "max", "and", "or", "xor", "xchg"}

// String returns the name of the atomickind as the text form spells it.
func (a AtomicKind) String() string {
	if int(a) < len(atomicNames) {
		return atomicNames[a]
	}
	return "atomic?"
}

// WaveKind is a subgroup operation.
type WaveKind uint8

// Wave operations. Arithmetic kinds reduce over the active lanes; Prefix kinds scan exclusively.
const (
	WaveIsFirstLane WaveKind = iota // -> bool
	WaveAnyTrue                     // bool -> bool
	WaveAllTrue
	WaveAllEqual   // value -> bool
	WaveBallot     // bool -> vec(u32,4)
	WaveReadLaneAt // value, lane -> value
	WaveReadFirst  // value
	WaveSum
	WaveProduct
	WaveMin
	WaveMax
	WaveBitAnd
	WaveBitOr
	WaveBitXor
	WavePrefixSum
	WavePrefixProduct
	WaveCountBits       // bool -> u32
	WavePrefixCountBits // bool -> u32
	QuadSwapX           // value
	QuadSwapY
	QuadSwapDiagonal
	QuadReadLaneAt // value, lane (constant 0..3)

	// WaveMatch and the partitioned subgroup operations after it were appended after the first release: the second operand of the multi-prefix forms is the
	// partition mask, a vec(u32,4) such as WaveMatch returns.
	WaveMatch                // value -> vec(u32,4): the lanes holding an equal value
	WaveMultiPrefixSum       // value, mask
	WaveMultiPrefixProduct   // value, mask
	WaveMultiPrefixBitAnd    // value, mask
	WaveMultiPrefixBitOr     // value, mask
	WaveMultiPrefixBitXor    // value, mask
	WaveMultiPrefixCountBits // bool, mask -> u32
	numWaves
)

var waveNames = [...]string{"isfirstlane", "anytrue", "alltrue", "allequal", "ballot", "readlaneat", "readfirst", "sum", "product",
	"min", "max", "bitand", "bitor", "bitxor", "prefixsum", "prefixproduct", "countbits", "prefixcountbits", "quadx", "quady",
	"quaddiag", "quadat", "match", "multiprefixsum", "multiprefixproduct", "multiprefixbitand", "multiprefixbitor", "multiprefixbitxor", "multiprefixcountbits"}

// String returns the name of the wavekind as the text form spells it.
func (w WaveKind) String() string {
	if int(w) < len(waveNames) {
		return waveNames[w]
	}
	return "wave?"
}

// BarrierFlags select what an OpBarrier synchronises.
type BarrierFlags int64

// Barrier flags.
const (
	BarrierGroupSync   BarrierFlags = 1 << iota // all threads of the group reach the barrier
	BarrierGroupMemory                          // groupshared memory is made visible
	BarrierDevice                               // buffer memory is made visible
	BarrierImage                                // image memory is made visible
	barrierAll         = BarrierGroupSync | BarrierGroupMemory | BarrierDevice | BarrierImage
)

// BuiltIn names a stage built-in variable.
type BuiltIn uint8

// Built-ins.
const (
	BuiltInNone BuiltIn = iota
	BuiltInPosition
	BuiltInPointSize
	BuiltInClipDistance
	BuiltInCullDistance
	BuiltInVertexIndex
	BuiltInInstanceIndex
	BuiltInBaseVertex
	BuiltInBaseInstance
	BuiltInFragCoord
	BuiltInFrontFacing
	BuiltInFragDepth
	BuiltInSampleID
	BuiltInSampleMask
	BuiltInSamplePosition
	BuiltInPrimitiveID
	BuiltInLayer
	BuiltInViewportIndex
	BuiltInGlobalInvocationID
	BuiltInLocalInvocationID
	BuiltInWorkgroupID
	BuiltInLocalInvocationIndex
	BuiltInNumWorkgroups
	BuiltInSubgroupSize
	BuiltInSubgroupLocalInvocationID
	BuiltInNumSubgroups
	BuiltInSubgroupID
	BuiltInViewIndex
	numBuiltIns
)

var builtInNames = [...]string{"", "position", "pointsize", "clipdistance", "culldistance", "vertexindex", "instanceindex", "basevertex",
	"baseinstance", "fragcoord", "frontfacing", "fragdepth", "sampleid", "samplemask", "sampleposition", "primitiveid", "layer",
	"viewportindex", "globalinvocationid", "localinvocationid", "workgroupid", "localinvocationindex", "numworkgroups",
	"subgroupsize", "subgrouplocalinvocationid", "numsubgroups", "subgroupid", "viewindex"}

// String returns the name of the builtin as the text form spells it.
func (b BuiltIn) String() string {
	if int(b) < len(builtInNames) {
		return builtInNames[b]
	}
	return "builtin?"
}

func lookupName(names []string, s string) (int, bool) {
	for i, n := range names {
		if n == s {
			return i, true
		}
	}
	return 0, false
}
