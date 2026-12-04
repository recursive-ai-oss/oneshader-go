package dxil

import "recursiveai.org/go/oneshader/ir"

func (x *fx) coordCount(t *ir.Type) int {
	n := 0
	switch t.Dim {
	case ir.Dim1D, ir.DimBuffer:
		n = 1
	case ir.Dim2D:
		n = 2
	default:
		n = 3
	}
	if t.Arrayed {
		n++
	}
	return n
}

func (x *fx) imageOf(v ir.Value) (*place, *ir.Type) {
	p := x.placeOf(v)
	t := p.ty
	if t.Kind != ir.KImage {
		x.fail(CodeInvalid, "texture operand is %s", t)
		return p, x.m.Types.Image(ir.ImageDesc{Sampled: x.m.Types.F32})
	}
	return p, t
}

// padTo lists n values: the given ones then undef of the type.
func (x *fx) padTo(vs []lval, n int, t *ltype) []lval {
	o := append([]lval(nil), vs...)
	for len(o) < n {
		o = append(o, x.b.m.undef(t))
	}
	return o[:n]
}

func (x *fx) texture(in *ir.Inst) []lval {
	tt := x.b.tt
	img, it := x.imageOf(in.Args[0])
	h := x.handleOf(img)
	nco := x.coordCount(it)
	noff := map[ir.Dim]int{ir.Dim1D: 1, ir.Dim2D: 2, ir.Dim3D: 3}[it.Dim] // cube maps take no offsets
	sampled := x.lty(it.Elem)
	resRet := x.b.resRetOf(sampled)
	n := 0
	if in.Ty != nil && in.Ty.Kind != ir.KVoid {
		n = len(x.leaves(in.Ty))
	}
	take := func(r lval) []lval {
		o := make([]lval, n)
		for i := range o {
			o[i] = x.extract(r, i)
		}
		return o
	}
	offsD := func(start int, zero bool) []lval {
		o := make([]lval, 3)
		for i := range o {
			if start+i < len(in.Imm) && i < nco {
				o[i] = x.i32(int(in.Imm[start+i]))
			} else if zero && i < noff {
				o[i] = x.i32(0) // sampling instructions take explicit zero offsets for the coordinate dimensions
			} else {
				o[i] = x.b.m.undef(tt.i32)
			}
		}
		return o
	}
	offs := func(start int) []lval { return offsD(start, true) }
	uf, ui := x.b.m.undef(tt.f32), x.b.m.undef(tt.i32)
	head := func() ([]lval, lval) {
		smp := x.handleOf(x.placeOf(in.Args[1]))
		return x.padTo(x.get(in.Args[2]), 4, tt.f32), smp
	}
	cat := func(parts ...[]lval) []lval {
		var o []lval
		for _, p := range parts {
			o = append(o, p...)
		}
		return o
	}
	switch in.Op {
	case ir.OpTexSample:
		c, s := head()
		return take(x.dxop(opSample, "sample", sampled, resRet, fnReadOnly, cat([]lval{h, s}, c, offs(0), []lval{uf})...))
	case ir.OpTexSampleBias:
		c, s := head()
		return take(x.dxop(opSampleBias, "sampleBias", sampled, resRet, fnReadOnly, cat([]lval{h, s}, c, offs(0), []lval{x.get1(in.Args[3]), uf})...))
	case ir.OpTexSampleLevel:
		c, s := head()
		return take(x.dxop(opSampleLevel, "sampleLevel", sampled, resRet, fnReadOnly, cat([]lval{h, s}, c, offs(0), []lval{x.get1(in.Args[3])})...))
	case ir.OpTexSampleGrad:
		c, s := head()
		args := cat([]lval{h, s}, c, offs(0), x.padTo(x.get(in.Args[3]), 3, tt.f32), x.padTo(x.get(in.Args[4]), 3, tt.f32), []lval{uf})
		return take(x.dxop(opSampleGrad, "sampleGrad", sampled, resRet, fnReadOnly, args...))
	case ir.OpTexSampleCmp:
		c, s := head()
		return take(x.dxop(opSampleCmp, "sampleCmp", sampled, resRet, fnReadOnly, cat([]lval{h, s}, c, offs(0), []lval{x.get1(in.Args[3]), uf})...))
	case ir.OpTexSampleCmpLvl0:
		c, s := head()
		return take(x.dxop(opSampleCmpLevel0, "sampleCmpLevelZero", sampled, resRet, fnReadOnly, cat([]lval{h, s}, c, offs(0), []lval{x.get1(in.Args[3])})...))
	case ir.OpTexGather:
		c, s := head()
		comp := 0
		if len(in.Imm) > 0 {
			comp = int(in.Imm[0])
		}
		o := offs(1)
		return take(x.dxop(opTextureGather, "textureGather", sampled, resRet, fnReadOnly, cat([]lval{h, s}, c, o[:2], []lval{x.i32(comp)})...))
	case ir.OpTexGatherCmp:
		c, s := head()
		o := offs(1)
		comp := 0
		if len(in.Imm) > 0 {
			comp = int(in.Imm[0])
		}
		return take(x.dxop(opTextureGatherCmp, "textureGatherCmp", sampled, resRet, fnReadOnly, cat([]lval{h, s}, c, o[:2], []lval{x.i32(comp), x.get1(in.Args[3])})...))
	case ir.OpTexQueryLod:
		// The result is (clamped, unclamped) level of detail, as the image-query-lod instruction of SPIR-V gives it.
		c, s := head()
		lod := func(clamped bool) lval {
			return x.dxop(opCalculateLOD, "calculateLOD", tt.f32, tt.f32, fnReadOnly, h, s, c[0], c[1], c[2], x.b.m.i1(clamped))
		}
		return []lval{lod(true), lod(false)}
	case ir.OpTexLoad:
		co := x.get(in.Args[1])
		var extra lval = ui
		if len(in.Args) > 2 {
			extra = x.get1(in.Args[2])
		}
		x.noteTypedUAVLoad(img, it)
		if it.Dim == ir.DimBuffer {
			return take(x.dxop(opBufferLoad, "bufferLoad", sampled, resRet, fnReadOnly, h, co[0], ui))
		}
		return take(x.dxop(opTextureLoad, "textureLoad", sampled, resRet, fnReadOnly, cat([]lval{h, extra}, x.padTo(co, 3, tt.i32), offsD(0, false))...))
	case ir.OpTexStore:
		co := x.get(in.Args[1])
		vs := x.get(in.Args[2])
		v := x.padTo(vs, 4, sampled)
		mask := x.b.m.i8(1<<uint(min(len(vs), 4)) - 1)
		if it.Dim == ir.DimBuffer {
			x.dxop(opBufferStore, "bufferStore", sampled, tt.void, fnNoUnwind, cat([]lval{h, co[0], ui}, v, []lval{mask})...)
			return nil
		}
		x.dxop(opTextureStore, "textureStore", sampled, tt.void, fnNoUnwind, cat([]lval{h}, x.padTo(co, 3, tt.i32), v, []lval{mask})...)
		return nil
	case ir.OpTexQuerySize, ir.OpTexQueryLevels, ir.OpTexQuerySamples:
		var mip lval = x.i32(0)
		if len(in.Args) > 1 {
			mip = x.get1(in.Args[1])
		}
		d := x.dxop(opGetDimensions, "getDimensions", nil, x.b.dimsTy, fnReadOnly, h, mip)
		if in.Op != ir.OpTexQuerySize {
			return []lval{x.extract(d, 3)}
		}
		var idx []int
		switch it.Dim {
		case ir.Dim1D, ir.DimBuffer:
			idx = []int{0}
		case ir.Dim2D, ir.DimCube:
			idx = []int{0, 1}
		default:
			idx = []int{0, 1, 2}
		}
		if it.Arrayed {
			if it.Dim == ir.Dim1D {
				idx = append(idx, 1)
			} else {
				idx = append(idx, 2)
			}
		}
		out := make([]lval, n)
		for i := range out {
			out[i] = x.extract(d, idx[min(i, len(idx)-1)])
		}
		return out
	}
	x.unsupported("the %s instruction", in.Op)
	return nil
}

// noteTypedUAVLoad sets the shader flag for typed unordered-access loads beyond the three single-component 32-bit
// formats every device supports (r32f, r32i, r32u). The validator derives the same fact from the handle's properties,
// which only shader model 6.6 handles carry, so finish sets the flag when handles are annotated.
func (x *fx) noteTypedUAVLoad(img *place, it *ir.Type) {
	if !it.Storage {
		return
	}
	if ri := x.resOf[img.g]; ri != nil && (ri.count != 1 || it.Elem.Width != 32) {
		x.wideUAVLoad = true
	}
}
