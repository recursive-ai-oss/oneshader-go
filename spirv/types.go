package spirv

import (
	"recursiveai.org/go/oneshader/ir"
)

var imageFormats = map[string]uint32{
	"rgba32f": 1, "rgba16f": 2, "r32f": 3, "rgba8": 4, "rgba8snorm": 5, "rg32f": 6, "rg16f": 7, "r11fg11fb10f": 8, "r11g11b10f": 8, "r16f": 9,
	"rgba16": 10, "rgb10a2": 11, "rg16": 12, "rg8": 13, "r16": 14, "r8": 15, "rgba16snorm": 16, "rg16snorm": 17, "rg8snorm": 18,
	"r16snorm": 19, "r8snorm": 20, "rgba32i": 21, "rgba16i": 22, "rgba8i": 23, "r32i": 24, "rg32i": 25, "rg16i": 26, "rg8i": 27,
	"r16i": 28, "r8i": 29, "rgba32ui": 30, "rgba16ui": 31, "rgba8ui": 32, "r32ui": 33, "rgb10a2ui": 34, "rg32ui": 35, "rg16ui": 36,
	"rg8ui": 37, "r16ui": 38, "r8ui": 39, "r64ui": 40, "r64i": 41,
}

// basicFormats are the storage image formats the Shader capability alone allows (SPIR-V 3.11).
var basicFormats = map[uint32]bool{1: true, 2: true, 3: true, 4: true, 5: true, 21: true, 22: true, 23: true, 24: true, 30: true, 31: true, 32: true, 33: true}

func (e *emitter) storageClass(s ir.Space) uint32 {
	switch s {
	case ir.SpaceFunction:
		return scFunction
	case ir.SpacePrivate:
		return scPrivate
	case ir.SpaceWorkgroup:
		return scWorkgroup
	case ir.SpaceUniform:
		return scUniform
	case ir.SpaceStorage:
		return scStorageBuffer
	case ir.SpaceUniformConstant:
		return scUniformConstant
	case ir.SpacePushConstant:
		return scPushConstant
	case ir.SpaceInput:
		return scInput
	}
	return scOutput
}

// typ returns the SPIR-V id of an IR type as used for values and for non-block memory.
func (e *emitter) typ(t *ir.Type) uint32 {
	if id, ok := e.tyID[t]; ok {
		return id
	}
	if e.err != nil {
		return 1
	}
	if t.Kind == ir.KSampler && t.Compare {
		// comparison and plain samplers are one SPIR-V type (duplicate non-aggregate types are illegal)
		id := e.typ(e.ts.Sampler(false))
		e.tyID[t] = id
		return id
	}
	id := e.mkType(t, false)
	e.tyID[t] = id
	return id
}

// blockType is the type of a descriptor-bound global: arrays stay arrays (without strides) and the
// struct under them becomes a Block. It is a separate SPIR-V type from typ of the same IR struct.
func (e *emitter) blockType(t *ir.Type) uint32 {
	if id, ok := e.blockTy[t]; ok {
		return id
	}
	var id uint32
	switch t.Kind {
	case ir.KArray:
		el := e.blockType(t.Elem)
		id = e.newID()
		if t.N == 0 {
			put(&e.types, opTypeRuntimeArray, id, el)
		} else {
			put(&e.types, opTypeArray, id, el, e.u32(uint32(t.N)))
		}
	case ir.KStruct:
		id = e.mkType(t, true)
	default:
		id = e.typ(t)
	}
	e.blockTy[t] = id
	return id
}

// blockMembers puts an access decoration on every member of a storage buffer's block, as HLSL compilers do, and
// reports whether it did. A block is decorated once.
func (e *emitter) blockMembers(g *ir.Global, dec uint32) bool {
	t := g.Pointee
	for t.Kind == ir.KArray {
		t = t.Elem
	}
	if t.Kind != ir.KStruct {
		return false
	}
	id := e.blockType(t)
	key := [2]uint32{id, dec}
	if e.memberDec == nil {
		e.memberDec = map[[2]uint32]bool{}
	}
	if !e.memberDec[key] {
		e.memberDec[key] = true
		for i := range t.Fields {
			put(&e.annot, opMemberDecorate, id, uint32(i), dec)
		}
	}
	return true
}

func (e *emitter) mkType(t *ir.Type, block bool) uint32 {
	ts := e.ts
	switch t.Kind {
	case ir.KVoid:
		id := e.newID()
		put(&e.types, opTypeVoid, id)
		return id
	case ir.KBool:
		id := e.newID()
		put(&e.types, opTypeBool, id)
		return id
	case ir.KInt:
		switch t.Width {
		case 8:
			e.cap(capInt8)
		case 16:
			e.cap(capInt16)
		case 64:
			e.cap(capInt64)
		}
		id := e.newID()
		s := uint32(0)
		if t.Signed {
			s = 1
		}
		put(&e.types, opTypeInt, id, uint32(t.Width), s)
		return id
	case ir.KFloat:
		id := e.newID()
		switch {
		case t.BF16:
			e.cap(capBFloat16Type)
			e.ext("SPV_KHR_bfloat16")
			put(&e.types, opTypeFloat, id, 16, 0) // FPEncoding BFloat16KHR
			return id
		case t.Width == 16:
			e.cap(capFloat16)
		case t.Width == 64:
			e.cap(capFloat64)
		}
		put(&e.types, opTypeFloat, id, uint32(t.Width))
		return id
	case ir.KVector:
		el := e.typ(t.Elem)
		id := e.newID()
		put(&e.types, opTypeVector, id, el, uint32(t.N))
		return id
	case ir.KMatrix:
		if m := e.mapMat(t); m != t {
			return e.typ(m)
		}
		col := e.typ(ts.Vector(t.Elem, t.Cols))
		id := e.newID()
		put(&e.types, opTypeMatrix, id, col, uint32(t.Rows))
		return id
	case ir.KArray:
		el := e.typ(t.Elem)
		id := e.newID()
		if t.N == 0 {
			put(&e.types, opTypeRuntimeArray, id, el)
		} else {
			put(&e.types, opTypeArray, id, el, e.u32(uint32(t.N)))
		}
		if t.Stride > 0 {
			e.decorate(id, decArrayStride, uint32(t.Stride))
		}
		return id
	case ir.KStruct:
		members := make([]uint32, len(t.Fields))
		for i, f := range t.Fields {
			members[i] = e.typ(f.Type)
		}
		id := e.newID()
		put(&e.types, opTypeStruct, append([]uint32{id}, members...)...)
		if block {
			e.decorate(id, decBlock)
		}
		e.name(id, t.Name)
		for i, f := range t.Fields {
			if e.opt.DebugNames && f.Name != "" {
				put(&e.debug, opMemberName, append([]uint32{id, uint32(i)}, strWords(f.Name)...)...)
			}
			if !t.Layout {
				continue
			}
			put(&e.annot, opMemberDecorate, id, uint32(i), decOffset, uint32(f.Offset))
			if f.Relaxed {
				put(&e.annot, opMemberDecorate, id, uint32(i), decRelaxed)
			}
			core := f.Type
			for core.Kind == ir.KArray {
				core = core.Elem
			}
			if core.Kind == ir.KMatrix && core.Rows > 1 && core.Cols > 1 {
				// HLSL is column-major by default and SPIR-V's matrix is the transpose, so the decorations swap.
				d := uint32(decRowMajor)
				if f.RowMajor {
					d = decColMajor
				}
				put(&e.annot, opMemberDecorate, id, uint32(i), d)
				put(&e.annot, opMemberDecorate, id, uint32(i), decMatrixStride, uint32(f.MatrixStride))
			}
		}
		return id
	case ir.KImage:
		return e.imageType(t)
	case ir.KSampler:
		id := e.newID()
		put(&e.types, opTypeSampler, id)
		return id
	case ir.KCoop:
		e.cap(capCooperativeMatrixKHR)
		e.ext("SPV_KHR_cooperative_matrix")
		if t.Elem.BF16 {
			e.cap(capBFloat16CooperativeMatrixKHR)
		}
		el := e.typ(t.Elem)
		scope := e.u32(3) // Subgroup
		rows, cols, use := e.u32(uint32(t.Rows)), e.u32(uint32(t.Cols)), e.u32(uint32(t.Use))
		id := e.newID()
		put(&e.types, opTypeCooperativeMatrixKHR, id, el, scope, rows, cols, use)
		return id
	}
	e.fail(ir.Pos{}, "type %s has no SPIR-V form here", t)
	return 1
}

func (e *emitter) imageType(t *ir.Type) uint32 {
	sampled := e.typ(t.Elem)
	var dim uint32
	switch t.Dim {
	case ir.Dim1D:
		dim = 0
		if t.Storage {
			e.cap(capImage1D)
		} else {
			e.cap(capSampled1D)
		}
	case ir.Dim2D:
		dim = 1
	case ir.Dim3D:
		dim = 2
	case ir.DimCube:
		dim = 3
		if t.Arrayed {
			e.cap(capImageCubeArray)
		}
	case ir.DimBuffer:
		dim = 5
		if t.Storage {
			e.cap(capImageBuffer)
		} else {
			e.cap(capSampledBuffer)
		}
	default:
		e.unsupported(ir.Pos{}, "subpass input images are not supported")
		return 1
	}
	b := func(x bool) uint32 {
		if x {
			return 1
		}
		return 0
	}
	sm := uint32(1)
	if t.Storage {
		sm = 2
		if t.MS {
			e.cap(capStorageImageMultisample)
		}
	}
	format := uint32(0)
	if t.Format != "" {
		f, ok := imageFormats[t.Format]
		if !ok {
			e.fail(ir.Pos{}, "unknown image format %q", t.Format)
			return 1
		}
		format = f
		if !basicFormats[f] {
			e.cap(capStorageImageExtFormats)
		}
	}
	id := e.newID()
	put(&e.types, opTypeImage, id, sampled, dim, b(t.Depth), b(t.Arrayed), b(t.MS), sm, format)
	return id
}

func (e *emitter) sampledImageType(img uint32) uint32 {
	if id, ok := e.simgTy[img]; ok {
		return id
	}
	id := e.newID()
	put(&e.types, opTypeSampledImage, id, img)
	e.simgTy[img] = id
	return id
}

// ptrType returns the pointer type for an IR pointer type; block says the pointee is the descriptor-bound
// form of its IR type.
func (e *emitter) ptrType(t *ir.Type, block bool) uint32 {
	k := ptrKey{t, block}
	if id, ok := e.ptrTy[k]; ok {
		return id
	}
	var pointee uint32
	if block {
		pointee = e.blockType(t.Elem)
	} else {
		pointee = e.typ(t.Elem)
	}
	id := e.newID()
	put(&e.types, opTypePointer, id, e.storageClass(t.Space), pointee)
	e.ptrTy[k] = id
	return id
}

func (e *emitter) fnType(ret uint32, params []uint32) uint32 {
	key := "f" + itoa(ret)
	for _, p := range params {
		key += "," + itoa(p)
	}
	if id, ok := e.fnTy[key]; ok {
		return id
	}
	id := e.newID()
	put(&e.types, opTypeFunction, append([]uint32{id, ret}, params...)...)
	e.fnTy[key] = id
	return id
}

func itoa(v uint32) string {
	if v == 0 {
		return "0"
	}
	var b [10]byte
	i := len(b)
	for v > 0 {
		i--
		b[i] = byte('0' + v%10)
		v /= 10
	}
	return string(b[i:])
}

func isBlockSpace(s ir.Space) bool {
	return s == ir.SpaceUniform || s == ir.SpaceStorage || s == ir.SpacePushConstant
}

// storageCaps adds the capabilities for 8- and 16-bit scalars held in memory of the given space.
func (e *emitter) storageCaps(t *ir.Type, s ir.Space, seen map[*ir.Type]bool, depth int) {
	if depth > ir.MaxTypeDepth || seen[t] {
		return
	}
	seen[t] = true
	switch t.Kind {
	case ir.KInt, ir.KFloat:
		var c uint32
		switch {
		case t.Width == 16:
			c = map[ir.Space]uint32{ir.SpaceUniform: capUniformAndStorage16, ir.SpaceStorage: capStorageBuffer16, ir.SpacePushConstant: capStoragePushConstant16,
				ir.SpaceInput: capStorageInputOutput16, ir.SpaceOutput: capStorageInputOutput16}[s]
			if c != 0 && s != ir.SpaceInput && s != ir.SpaceOutput {
				e.ext("SPV_KHR_16bit_storage")
			}
		case t.Width == 8:
			c = map[ir.Space]uint32{ir.SpaceUniform: capUniformAndStorage8, ir.SpaceStorage: capStorageBuffer8, ir.SpacePushConstant: capStoragePushConstant8}[s]
			if c != 0 && e.ver < uint32(V15) {
				e.ext("SPV_KHR_8bit_storage")
			}
		}
		if c != 0 {
			e.cap(c)
		}
	case ir.KVector, ir.KMatrix, ir.KArray:
		e.storageCaps(t.Elem, s, seen, depth+1)
	case ir.KStruct:
		for _, f := range t.Fields {
			e.storageCaps(f.Type, s, seen, depth+1)
		}
	}
}

var builtInCodes = map[ir.BuiltIn]uint32{
	ir.BuiltInPosition: 0, ir.BuiltInPointSize: 1, ir.BuiltInClipDistance: 3, ir.BuiltInCullDistance: 4, ir.BuiltInPrimitiveID: 7,
	ir.BuiltInLayer: 9, ir.BuiltInViewportIndex: 10, ir.BuiltInFragCoord: 15, ir.BuiltInFrontFacing: 17, ir.BuiltInSampleID: 18,
	ir.BuiltInSamplePosition: 19, ir.BuiltInSampleMask: 20, ir.BuiltInFragDepth: 22, ir.BuiltInNumWorkgroups: 24, ir.BuiltInWorkgroupID: 26,
	ir.BuiltInLocalInvocationID: 27, ir.BuiltInGlobalInvocationID: 28, ir.BuiltInLocalInvocationIndex: 29, ir.BuiltInSubgroupSize: 36,
	ir.BuiltInNumSubgroups: 38, ir.BuiltInSubgroupID: 40, ir.BuiltInSubgroupLocalInvocationID: 41, ir.BuiltInVertexIndex: 42,
	ir.BuiltInInstanceIndex: 43, ir.BuiltInBaseVertex: 4424, ir.BuiltInBaseInstance: 4425, ir.BuiltInViewIndex: 4440,
}

func (e *emitter) globalVar(g *ir.Global) {
	var pt uint32
	if isBlockSpace(g.Space) {
		pt = e.blockType(g.Pointee)
	} else {
		pt = e.typ(g.Pointee)
	}
	if e.err != nil {
		return
	}
	ptr := e.newID()
	put(&e.types, opTypePointer, ptr, e.storageClass(g.Space), pt)
	id := e.newID()
	if g.Init != nil {
		put(&e.types, opVariable, ptr, id, e.storageClass(g.Space), e.constant(g.Init))
	} else {
		put(&e.types, opVariable, ptr, id, e.storageClass(g.Space))
	}
	e.globalID[g] = id
	e.name(id, g.Name)
	if g.Set >= 0 {
		e.decorate(id, decDescriptorSet, uint32(g.Set))
		e.decorate(id, decBinding, uint32(g.Binding))
	}
	if g.Location >= 0 {
		e.decorate(id, decLocation, uint32(g.Location))
		if g.Component != 0 {
			e.decorate(id, decComponent, uint32(g.Component))
		}
	}
	if g.BuiltIn != ir.BuiltInNone {
		code, ok := builtInCodes[g.BuiltIn]
		if !ok {
			e.unsupported(ir.Pos{}, "built-in %s has no SPIR-V mapping", g.BuiltIn)
			return
		}
		e.decorate(id, decBuiltIn, code)
		switch g.BuiltIn {
		case ir.BuiltInClipDistance:
			e.cap(capClipDistance)
		case ir.BuiltInCullDistance:
			e.cap(capCullDistance)
		case ir.BuiltInSampleID, ir.BuiltInSamplePosition:
			e.cap(capSampleRateShading)
		case ir.BuiltInLayer:
			e.cap(capShaderLayer)
		case ir.BuiltInViewportIndex:
			e.cap(capShaderViewportIndex)
		case ir.BuiltInPrimitiveID:
			e.cap(capGeometry)
		case ir.BuiltInSubgroupSize, ir.BuiltInNumSubgroups, ir.BuiltInSubgroupID, ir.BuiltInSubgroupLocalInvocationID:
			e.cap(capGroupNonUniform)
		case ir.BuiltInViewIndex:
			e.cap(capMultiView)
			e.ext("SPV_KHR_multiview")
		case ir.BuiltInBaseVertex, ir.BuiltInBaseInstance:
			e.cap(capDrawParameters)
			e.ext("SPV_KHR_shader_draw_parameters")
		}
	}
	for _, d := range []struct {
		on  bool
		dec uint32
	}{{g.Flat, decFlat}, {g.NoPerspective, decNoPerspective}, {g.Centroid, decCentroid}, {g.Sample, decSample}, {g.Invariant, decInvariant},
		{g.NonWritable, decNonWritable}, {g.NonReadable, decNonReadable}} {
		if d.on {
			if g.Space == ir.SpaceStorage && e.blockMembers(g, d.dec) {
				continue
			}
			e.decorate(id, d.dec)
		}
	}
	if g.Sample {
		e.cap(capSampleRateShading)
	}
	if g.ImageFormat != "" {
		core := g.Pointee
		for core.Kind == ir.KArray {
			core = core.Elem
		}
		if core.Kind != ir.KImage || core.Format != g.ImageFormat {
			e.fail(ir.Pos{}, "global @%s: ImageFormat %q differs from its image type's format", g.Name, g.ImageFormat)
		}
	}
	e.storageCaps(g.Pointee, g.Space, map[*ir.Type]bool{}, 0)
	if g.Space == ir.SpaceUniformConstant || isBlockSpace(g.Space) {
		if g.Pointee.Kind == ir.KArray && g.Pointee.N == 0 {
			e.cap(capRuntimeDescriptorArray)
			e.ext("SPV_EXT_descriptor_indexing") // core since 1.5; named anyway, as older consumers expect it
		}
	}
}
