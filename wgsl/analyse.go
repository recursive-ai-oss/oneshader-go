package wgsl

import (
	"recursiveai.org/go/oneshader/internal/core"
	"recursiveai.org/go/oneshader/ir"
)

// badKind names what WGSL lacks in a scalar type, or returns "" when the type is available. It looks
// through composites and pointers; depth bounds the walk.
func (e *emitter) badKind(t *ir.Type, depth int) string {
	if t == nil || depth > ir.MaxTypeDepth {
		return ""
	}
	switch t.Kind {
	case ir.KInt:
		switch t.Width {
		case 64:
			return "64-bit integer"
		case 16:
			return "16-bit integer"
		case 8:
			return "8-bit integer"
		}
	case ir.KFloat:
		switch {
		case t.BF16:
			return "bfloat16"
		case t.Width == 64:
			return "double"
		}
	case ir.KVector, ir.KMatrix, ir.KArray, ir.KPointer:
		return e.badKind(t.Elem, depth+1)
	case ir.KCoop:
		return "cooperative matrix"
	case ir.KStruct:
		for _, f := range t.Fields {
			if k := e.badKind(f.Type, depth+1); k != "" {
				return k
			}
		}
	}
	return ""
}

var badMessages = map[string]string{
	"64-bit integer":     "64-bit integers are not available in WGSL; use 32-bit integers",
	"16-bit integer":     "16-bit integers are not available in WGSL; use 32-bit integers (half-precision floats are f16 with the shader-f16 feature)",
	"8-bit integer":      "8-bit integers are not available in WGSL; use 32-bit integers",
	"bfloat16":           "bfloat16_t is not available in WGSL; use float",
	"double":             "double is not available in WGSL; use float",
	"level of detail":    "CalculateLevelOfDetail is not available in WGSL, which cannot query the level a sample would use; compute the level from derivatives of the coordinates",
	"texture atomic":     "atomic operations on a texture are not available in WGSL; use a storage buffer",
	"buffer length":      "GetDimensions on a buffer is not available in WGSL; pass the element count in a constant buffer",
	"cooperative matrix": "cooperative matrices are not available in WGSL; use groupshared memory and a tiled loop, or compile for SPIR-V or MSL",
}

// operandBad returns the first unavailable type an instruction touches.
func (e *emitter) instBad(in *ir.Inst) string {
	if k := e.badKind(in.Ty, 0); k != "" {
		return k
	}
	for _, a := range in.Args {
		if k := e.badKind(a.Type(), 0); k != "" {
			return k
		}
	}
	switch in.Op {
	case ir.OpCoopLoad, ir.OpCoopStore, ir.OpCoopMulAdd, ir.OpCoopLength:
		return "cooperative matrix"
	case ir.OpBufferLength:
		for _, g := range e.m.Globals {
			if g.Counter {
				return "" // the counter's refusal already says what to change
			}
		}
		return "buffer length"
	case ir.OpTexQueryLod:
		return "level of detail"
	case ir.OpTexAtomic, ir.OpTexAtomicCompEx:
		return "texture atomic"
	}
	return ""
}

// rootGlobal follows access chains back to the variable a pointer points into, or nil.
func rootGlobal(v ir.Value) *ir.Global {
	for i := 0; i < 1<<12; i++ {
		switch x := v.(type) {
		case *ir.Global:
			return x
		case *ir.Inst:
			if x.Op != ir.OpAccessChain || len(x.Args) == 0 {
				return nil
			}
			v = x.Args[0]
			continue
		}
		return nil
	}
	return nil
}

func mixAccess(a, b texAccess) texAccess {
	switch {
	case a == accessNone:
		return b
	case a == b:
		return a
	}
	return accessReadWrite
}

// analyse scans everything the entry point reaches: what WGSL cannot express (collected as
// diagnostics), which device features the module needs, and per variable how it is used.
func (e *emitter) analyse() {
	if n, ok := e.m.HasNote(ir.NoteIntMatrix); ok {
		e.refuse(n.Pos, "integer matrices are not available in WGSL, which has only float matrices; use an array of vectors")
	}
	if n, ok := e.m.HasNote(ir.NoteBoolMatrix); ok {
		e.refuse(n.Pos, "bool matrices are not available in WGSL; use an array of bool vectors")
	}
	seen := map[string]bool{}
	bad := func(kind string, p ir.Pos) {
		if seen[kind] {
			return
		}
		seen[kind] = true
		e.refuse(p, "%s", badMessages[kind])
	}
	var firstPrecise *ir.Inst
	vertex := e.en.Stage == ir.StageVertex
	for _, f := range e.funcs {
		for _, b := range f.Blocks {
			for _, in := range b.Insts {
				if f != e.en.Func {
					for _, a := range in.Args {
						if g, ok := a.(*ir.Global); ok {
							e.outside[g] = true
						}
					}
				}
				if k := e.instBad(in); k != "" {
					bad(k, in.Pos)
				}
				if in.Precise && in.Ty != nil && in.Ty.ScalarOf().Kind == ir.KFloat && firstPrecise == nil {
					firstPrecise = in
				}
				switch in.Op {
				case ir.OpWave:
					if vertex {
						e.refuse(in.Pos, "wave and quad functions are not available in vertex shaders in WebGPU; use them in a compute or pixel shader")
					} else {
						e.subgroups = true
					}
				case ir.OpIntrinsic:
					if k := ir.Intrinsic(in.Kind); k == ir.IntrDot4AddI8Packed || k == ir.IntrDot4AddU8Packed {
						e.dot4 = true
					}
				case ir.OpDerivative:
					e.derivDiag = true
				case ir.OpTexSample, ir.OpTexSampleBias:
					e.derivDiag = true
				case ir.OpAtomic, ir.OpAtomicCompEx, ir.OpAtomicLoad, ir.OpAtomicStore:
					if g := rootGlobal(in.Args[0]); g != nil {
						e.atomicG[g] = true
					}
				case ir.OpStore:
					if t := in.Args[1].Type(); t.ScalarOf().Kind == ir.KFloat && t.ScalarOf().Width == 16 && !t.ScalarOf().BF16 {
						if g := rootGlobal(in.Args[0]); g != nil && g.Space == ir.SpaceStorage {
							e.atomicG[g] = true
						}
					}
				case ir.OpTexLoad:
					if g, ok := in.Args[0].(*ir.Global); ok {
						e.texUse[g] = mixAccess(e.texUse[g], accessRead)
					}
				case ir.OpTexStore:
					if g, ok := in.Args[0].(*ir.Global); ok {
						e.texUse[g] = mixAccess(e.texUse[g], accessWrite)
					}
				case ir.OpTexSampleCmp, ir.OpTexSampleCmpLvl0, ir.OpTexGatherCmp:
					if in.Op == ir.OpTexSampleCmp {
						e.derivDiag = true
					}
					if g, ok := in.Args[0].(*ir.Global); ok {
						e.depthG[g] = true
					}
				}
				if (in.Op >= ir.OpTexSample && in.Op <= ir.OpTexQuerySamples || in.Op == ir.OpTexGatherCmp) && len(in.Args) > 0 {
					e.checkTexInst(in)
				}
				if in.Op == ir.OpCall && in.Callee == f {
					e.refuse(in.Pos, "recursion is not available in WGSL")
				}
			}
		}
	}
	for _, g := range e.m.Globals {
		if !e.used[g] {
			continue
		}
		if k := e.badKind(g.Pointee, 0); k != "" {
			bad(k, g.Pos)
		}
		e.checkGlobal(g)
	}
	for _, s := range e.specs {
		if s.ID > 65535 {
			e.refuse(ir.Pos{}, "specialization constant id %d is too large for WGSL, whose @id attribute stops at 65535; use a smaller constant_id", s.ID)
		}
	}
	if seen["cooperative matrix"] {
		// The element types of a cooperative matrix follow from the matrix being refused; one error says it.
		kept := e.diags[:0]
		for _, d := range e.diags {
			if d.Message != badMessages["bfloat16"] && d.Message != badMessages["8-bit integer"] {
				kept = append(kept, d)
			}
		}
		e.diags = kept
	}
	if firstPrecise != nil {
		e.warns = append(e.warns, core.Diagnostic{Severity: core.Warning, Code: core.WGSLPrecise, Span: spanOf(firstPrecise.Pos),
			Message: "WGSL has no precise qualifier: the arithmetic compiles, but an implementation may fuse a multiply and an add, so results can differ in the last bits from the other targets"})
	}
	// a storage buffer written by a vertex shader is not allowed in WGSL
	if vertex {
		for _, f := range e.funcs {
			for _, b := range f.Blocks {
				for _, in := range b.Insts {
					switch in.Op {
					case ir.OpStore, ir.OpAtomic, ir.OpAtomicCompEx, ir.OpAtomicStore:
						if g := rootGlobal(in.Args[0]); g != nil && g.Space == ir.SpaceStorage {
							e.refuse(in.Pos, "WGSL does not let a vertex shader write a storage buffer; write it from a compute or pixel shader")
						}
					}
				}
			}
		}
	}
}

func (e *emitter) checkTexInst(in *ir.Inst) {
	img := in.Args[0].Type().Elem
	if img.Kind != ir.KImage {
		return
	}
	switch in.Op {
	case ir.OpTexSample, ir.OpTexSampleBias, ir.OpTexSampleLevel, ir.OpTexSampleGrad, ir.OpTexSampleCmp, ir.OpTexSampleCmpLvl0, ir.OpTexGather, ir.OpTexGatherCmp:
		imm := in.Imm
		if (in.Op == ir.OpTexGather || in.Op == ir.OpTexGatherCmp) && len(imm) > 0 {
			imm = imm[1:]
		}
		if len(imm) > 0 && (img.Dim == ir.DimCube || img.Dim == ir.Dim1D) {
			e.refuse(in.Pos, "WGSL has no texel offsets for cube and 1D textures; remove the offset")
		}
	}
}

// checkGlobal refuses variables WGSL has no declaration for.
func (e *emitter) checkGlobal(g *ir.Global) {
	switch g.Space {
	case ir.SpaceUniform, ir.SpaceStorage, ir.SpaceUniformConstant:
		if g.Counter {
			const msg = "append and consume buffers keep a hidden counter that WGSL has no binding for; use an RWStructuredBuffer and an atomic counter in a second buffer"
			for _, x := range e.diags {
				if x.Message == msg {
					return // one report, at the first declaration
				}
			}
			e.refuse(g.Pos, "%s", msg)
			return
		}
		if g.Pointee.Kind == ir.KArray {
			if g.Pointee.N == 0 {
				e.refuse(g.Pos, "unbounded resource arrays are not available in WebGPU, which has no descriptor indexing; bind separate resources or use a texture array or a structured buffer")
			} else {
				e.refuse(g.Pos, "resource arrays are not available in WebGPU, which has no binding arrays; bind separate resources, or use a Texture2DArray or a structured buffer")
			}
			return
		}
	}
	switch g.Space {
	case ir.SpaceUniformConstant:
		t := g.Pointee
		if t.Kind == ir.KImage {
			if t.Dim == ir.Dim1D && t.Arrayed {
				e.refuse(g.Pos, "WebGPU has no 1D array textures; use a Texture2DArray with a height of 1")
				return
			}
			if t.Dim == ir.DimBuffer {
				e.refuse(g.Pos, "Buffer<T> and RWBuffer<T> are not available in WGSL; use StructuredBuffer or RWStructuredBuffer")
				return
			}
			if t.Storage {
				f := g.ImageFormat
				if f == "" {
					f = t.Format
				}
				if f == "" {
					e.refuse(g.Pos, "a storage texture needs a texel format in WGSL; add [[vk::image_format(\"rgba8\")]] (or another format) to the declaration")
					return
				}
				w, ok := storageFormat(f)
				if !ok {
					e.refuse(g.Pos, "WGSL has no storage texture format %q; use one of rgba8, rgba8snorm, rgba16f, rgba32f, r32f, rg32f or the integer formats", f)
					return
				}
				if e.texUse[g] == accessReadWrite && !readWriteFormat(w) {
					e.refuse(g.Pos, "WGSL reads and writes a storage texture only in r32float, r32uint or r32sint; use one of those or split it into a read and a write texture")
				}
			}
		}
	case ir.SpaceInput, ir.SpaceOutput:
		if g.Pointee.ScalarOf().Kind == ir.KBool && g.BuiltIn == ir.BuiltInNone {
			e.refuse(g.Pos, "bool stage inputs and outputs are not available in WGSL; use uint or int")
		}
		switch g.BuiltIn {
		case ir.BuiltInClipDistance, ir.BuiltInCullDistance:
			e.refuse(g.Pos, "clip and cull distances are an optional WebGPU feature that WGSL does not expose; clip in the pixel shader with discard")
		case ir.BuiltInPrimitiveID, ir.BuiltInLayer, ir.BuiltInViewportIndex, ir.BuiltInViewIndex, ir.BuiltInBaseVertex, ir.BuiltInBaseInstance,
			ir.BuiltInSamplePosition:
			e.refuse(g.Pos, "the %s built-in is not available in WGSL", g.BuiltIn)
		}
	}
}
