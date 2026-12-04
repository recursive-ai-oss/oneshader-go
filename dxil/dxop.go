package dxil

import "strconv"

// DXIL operation numbers (the opcode table of the DXIL specification).
const (
	opLoadInput               = 4
	opStoreOutput             = 5
	opFAbs                    = 6
	opSaturate                = 7
	opIsNaN                   = 8
	opIsInf                   = 9
	opCos                     = 12
	opSin                     = 13
	opTan                     = 14
	opAcos                    = 15
	opAsin                    = 16
	opAtan                    = 17
	opHcos                    = 18
	opHsin                    = 19
	opHtan                    = 20
	opExp                     = 21
	opFrc                     = 22
	opLog                     = 23
	opSqrt                    = 24
	opRsqrt                   = 25
	opRoundNE                 = 26
	opRoundNI                 = 27
	opRoundPI                 = 28
	opRoundZ                  = 29
	opBfrev                   = 30
	opCountbits               = 31
	opFirstbitLo              = 32
	opFirstbitHi              = 33
	opFirstbitSHi             = 34
	opFMax                    = 35
	opFMin                    = 36
	opIMax                    = 37
	opIMin                    = 38
	opUMax                    = 39
	opUMin                    = 40
	opFMad                    = 46
	opFma                     = 47
	opIMad                    = 48
	opUMad                    = 49
	opDot2                    = 54
	opDot3                    = 55
	opDot4                    = 56
	opCreateHandle            = 57
	opCBufferLoad             = 58
	opCBufferLoadLegacy       = 59
	opSample                  = 60
	opSampleBias              = 61
	opSampleLevel             = 62
	opSampleGrad              = 63
	opSampleCmp               = 64
	opSampleCmpLevel0         = 65
	opTextureLoad             = 66
	opTextureStore            = 67
	opBufferLoad              = 68
	opBufferStore             = 69
	opGetDimensions           = 72
	opTextureGather           = 73
	opTextureGatherCmp        = 74
	opAtomicBinOp             = 78
	opAtomicCmpXchg           = 79
	opBarrier                 = 80
	opCalculateLOD            = 81
	opDiscard                 = 82
	opDerivCoarseX            = 83
	opDerivCoarseY            = 84
	opDerivFineX              = 85
	opDerivFineY              = 86
	opSampleIndex             = 90
	opCoverage                = 91
	opThreadID                = 93
	opGroupID                 = 94
	opThreadIDInGroup         = 95
	opFlattenedThread         = 96
	opWaveIsFirstLane         = 110
	opWaveGetLaneIndex        = 111
	opWaveGetLaneCount        = 112
	opWaveAnyTrue             = 113
	opWaveAllTrue             = 114
	opWaveAllEqual            = 115
	opWaveBallot              = 116
	opWaveReadLaneAt          = 117
	opWaveReadFirst           = 118
	opWaveActiveOp            = 119
	opWaveActiveBit           = 120
	opWavePrefixOp            = 121
	opQuadReadLaneAt          = 122
	opQuadOp                  = 123
	opWaveAllBitCount         = 135
	opWaveMatch               = 165
	opWaveMultiPrefixOp       = 166
	opWaveMultiPrefixBitCount = 167
	opWavePrefixBitCnt        = 136
	opViewID                  = 138
	opMakeDouble              = 101
	opSplitDouble             = 102
	opRawBufferLoad           = 139
	opRawBufferStore          = 140
	opInstanceID              = 141 // not used for vertex input; InstanceID is a signature value
	opAnnotateHandle          = 216
	opCreateHandleFromBinding = 217
	opDot4AddI8Packed         = 163
	opDot4AddU8Packed         = 164
)

// Function attribute classes of the dx.op declarations.
const (
	fnReadNone = iota
	fnReadOnly
	fnNoUnwind
	fnNoDuplicate
)

// suffix names an overload type for the dx.op function name.
func (b *lbuild) suffix(t *ltype) string {
	switch t.k {
	case tHalf:
		return ".f16"
	case tFloat:
		return ".f32"
	case tDouble:
		return ".f64"
	case tInt:
		return ".i" + strconv.Itoa(t.w)
	}
	return ""
}

// lbuild builds the LLVM module for one entry point.
type lbuild struct {
	m  *lmodule
	tt *typeTab

	handleTy, dimsTy *ltype
	resRet, cbufRet  map[*ltype]*ltype
}

// splitDoubleTy is %dx.types.splitdouble, the two 32-bit halves of a double.
func (b *lbuild) splitDoubleTy() *ltype {
	return b.tt.named("dx.types.splitdouble", b.tt.i32, b.tt.i32)
}

func (b *lbuild) resBindTy() *ltype {
	return b.tt.named("dx.types.ResBind", b.tt.i32, b.tt.i32, b.tt.i32, b.tt.i8)
}

func (b *lbuild) resPropsTy() *ltype {
	return b.tt.named("dx.types.ResourceProperties", b.tt.i32, b.tt.i32)
}

func newLBuild() *lbuild {
	m := newLModule()
	b := &lbuild{m: m, tt: m.tt, resRet: map[*ltype]*ltype{}, cbufRet: map[*ltype]*ltype{}}
	b.handleTy = m.tt.named("dx.types.Handle", m.tt.ptr(m.tt.i8, 0))
	b.dimsTy = m.tt.named("dx.types.Dimensions", m.tt.i32, m.tt.i32, m.tt.i32, m.tt.i32)
	return b
}

// resRetOf returns %dx.types.ResRet.<suffix>: four components and the status word.
func (b *lbuild) resRetOf(t *ltype) *ltype {
	if r, ok := b.resRet[t]; ok {
		return r
	}
	r := b.tt.named("dx.types.ResRet"+b.suffix(t), t, t, t, t, b.tt.i32)
	b.resRet[t] = r
	return r
}

func (b *lbuild) cbufRetOf(t *ltype) *ltype {
	if r, ok := b.cbufRet[t]; ok {
		return r
	}
	n := 4
	switch t.k {
	case tDouble:
		n = 2
	case tHalf, tInt:
		if t.w == 16 || t.k == tHalf {
			n = 8
		} else if t.w == 64 {
			n = 2
		}
	}
	f := make([]*ltype, n)
	for i := range f {
		f[i] = t
	}
	name := "dx.types.CBufRet" + b.suffix(t)
	if n == 8 {
		name += ".8" // the eight-lane form of the 16-bit overloads
	}
	r := b.tt.named(name, f...)
	b.cbufRet[t] = r
	return r
}

var fnAttrSets = [4][]attr{
	fnReadNone:    {{kind: attrNoUnwind}, {kind: attrReadNone}},
	fnReadOnly:    {{kind: attrNoUnwind}, {kind: attrReadOnly}},
	fnNoUnwind:    {{kind: attrNoUnwind}},
	fnNoDuplicate: {{kind: attrNoDuplicate}, {kind: attrNoUnwind}},
}

// decl returns the declaration of a dx.op function, creating it on first use.
func (b *lbuild) decl(class string, overload *ltype, ret *ltype, cls int, params ...*ltype) *lfunc {
	name := "dx.op." + class
	if overload != nil {
		name += b.suffix(overload)
	}
	if f, ok := b.m.decls[name]; ok {
		return f
	}
	ps := append([]*ltype{b.tt.i32}, params...)
	f := b.m.addFunc(name, b.tt.fn(ret, ps...), true)
	f.attr = b.m.attrSet(fnAttrSets[cls]...)
	b.m.decls[name] = f
	return f
}
