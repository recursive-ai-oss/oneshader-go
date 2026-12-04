package dxil

import (
	"sort"
	"strings"

	"recursiveai.org/go/oneshader/ir"
)

// pushConstSpace is the register space push constants occupy: they become a constant buffer b0 here, which
// the host binds as root constants.
const pushConstSpace = 0xFFFFFFE0

// Resource classes of DXIL metadata and createHandle.
const (
	rcSRV = iota
	rcUAV
	rcCBV
	rcSampler
)

// Resource kinds of DXIL metadata.
const (
	rkTexture1D      = 1
	rkTexture2D      = 2
	rkTexture2DMS    = 3
	rkTexture3D      = 4
	rkTextureCube    = 5
	rkTexture1DArray = 6
	rkTexture2DArray = 7
	rkTexture2DMSArr = 8
	rkTextureCubeArr = 9
	rkTypedBuffer    = 10
	rkRawBuffer      = 11
	rkStructured     = 12
	rkCBuffer        = 13
	rkSampler        = 14
)

type resInfo struct {
	g        *ir.Global
	class    int
	id       int
	space    uint32
	lower    uint32
	size     uint32 // range size; 0xFFFFFFFF unbounded
	kind     int
	bytes    int // cbuffer size
	comp     int // typed element component type
	count    int // typed element component count, 1 to 4
	cmp      bool
	array    bool
	pointee  *ir.Type // the type under any descriptor array
	name     string
	psvFlags uint32 // PSV resource flags: 1 = used by 64-bit atomics
}

// sigBind ties a stage variable to its signature element.
type sigBind struct {
	g      *ir.Global
	el     *sigElem
	leaves []*ir.Type
	obj    *memObj // shadow for outputs
	skip   bool    // PointSize and similar: accepted and dropped
	// Clip and cull distances share registers, so a variable is cut into kids, each a signature element of its own
	// holding the leaves from first on.
	kids   []*sigBind
	first  int
	parent *sigBind
}

// regKey is the register class and space two ranges must not share.
type regKey struct {
	class int
	space uint32
}

// regRange is the register range one global resource wants, and the one it gets.
type regRange struct {
	g     *ir.Global
	size  uint32
	space uint32
	lower uint32
}

func (r *regRange) upper() uint64 {
	if r.size == 0xFFFFFFFF {
		return 1 << 32
	}
	return uint64(r.lower) + uint64(r.size)
}

func (r *regRange) overlaps(o *regRange) bool {
	return uint64(r.lower) < o.upper() && uint64(o.lower) < r.upper()
}

// resClassOf gives the register class and range size of a resource global (0, false for other globals).
func resClassOf(g *ir.Global) (class int, size uint32, ok bool) {
	t := g.Pointee
	size = 1
	for t.Kind == ir.KArray {
		if t.N == 0 || size == 0xFFFFFFFF {
			size = 0xFFFFFFFF
		} else {
			size *= uint32(t.N)
		}
		t = t.Elem
	}
	switch g.Space {
	case ir.SpaceStorage:
		class = rcUAV
		if g.NonWritable {
			class = rcSRV
		}
	case ir.SpaceUniform:
		class = rcCBV
	case ir.SpaceUniformConstant:
		switch {
		case t.Kind == ir.KSampler:
			class = rcSampler
		case t.Kind == ir.KImage && t.Storage:
			class = rcUAV
		case t.Kind == ir.KImage:
			class = rcSRV
		default:
			return 0, 0, false
		}
	default:
		return 0, 0, false
	}
	return class, size, true
}

// assignRegisters gives every resource of the module a register range. Vulkan numbers bindings per set and
// lets descriptor arrays of different bindings share numbers; Direct3D needs the ranges of one class in one
// space not to overlap. A range that overlaps an earlier one moves up past it, and an unbounded range (or one
// that meets an unbounded range) moves to a space of its own. The assignment covers the whole module, in
// declaration order, so every entry point of a module sees the same registers.
func (x *fx) assignRegisters() {
	x.regs = map[*ir.Global]*regRange{}
	groups := map[regKey][]*regRange{}
	var order []*regRange
	maxSpace := uint32(0)
	for _, g := range x.m.Globals {
		_, size, ok := resClassOf(g)
		if !ok {
			continue
		}
		r := &regRange{g: g, size: size, space: uint32(max(g.Set, 0)), lower: uint32(max(g.Binding, 0))}
		order = append(order, r)
		x.regs[g] = r
		maxSpace = max(maxSpace, r.space)
	}
	fresh := maxSpace
	for _, r := range order {
		class, _, _ := resClassOf(r.g)
		key := regKey{class, r.space}
		for moved := true; moved; {
			moved = false
			for _, o := range groups[key] {
				if !r.overlaps(o) {
					continue
				}
				if r.size == 0xFFFFFFFF || o.size == 0xFFFFFFFF {
					fresh++
					r.space, r.lower = fresh, 0
					key = regKey{class, r.space}
				} else {
					r.lower = uint32(o.upper())
				}
				moved = true
				break
			}
		}
		groups[key] = append(groups[key], r)
	}
}

func (x *fx) setupGlobals(used []*ir.Global) {
	x.assignRegisters()
	x.sigIn = map[*ir.Global]*sigBind{}
	x.sigOut = map[*ir.Global]*sigBind{}
	var ins, outs []*sigBind
	for _, g := range used {
		switch g.Space {
		case ir.SpaceStorage, ir.SpaceUniform, ir.SpacePushConstant, ir.SpaceUniformConstant:
			x.addRes(g)
		case ir.SpaceWorkgroup:
			x.globalObj(g, 3)
		case ir.SpacePrivate:
			x.globalObj(g, 0)
		case ir.SpaceInput:
			sb := &sigBind{g: g, leaves: x.leaves(g.Pointee)}
			x.sigIn[g] = sb
			ins = append(ins, sb)
		case ir.SpaceOutput:
			sb := &sigBind{g: g, leaves: x.leaves(g.Pointee)}
			x.sigOut[g] = sb
			outs = append(outs, sb)
		default:
			x.unsupported("a global in the %s address space", g.Space)
		}
	}
	for _, rc := range [...]int{rcSRV, rcUAV, rcCBV, rcSampler} {
		n := 0
		for _, r := range x.res {
			if r.class == rc {
				r.id = n
				n++
			}
		}
	}
	if x.e.Stage == ir.StageCompute {
		for _, sb := range ins {
			x.computeBuiltin(sb)
		}
		for _, sb := range outs {
			x.unsupported("compute shaders have no stage outputs (%s)", sb.g.Name)
		}
		return
	}
	x.outList = outs
	x.buildSig(ins, false)
	x.buildSig(outs, true)
}

func (x *fx) computeBuiltin(sb *sigBind) {
	switch sb.g.BuiltIn {
	case ir.BuiltInGlobalInvocationID, ir.BuiltInLocalInvocationID, ir.BuiltInWorkgroupID, ir.BuiltInLocalInvocationIndex:
	case ir.BuiltInSubgroupSize, ir.BuiltInSubgroupLocalInvocationID:
		x.flags |= 1 << 19
	case ir.BuiltInNumWorkgroups:
		x.unsupported("the compute built-in %s (the workgroup count) has no DXIL instruction in shader model 6.6; pass the dispatch size in a constant buffer", sb.g.BuiltIn)
	default:
		x.unsupported("the compute built-in %s has no DXIL equivalent in shader model 6.6", sb.g.BuiltIn)
	}
}

// globalObj makes the memory of a groupshared or private global.
func (x *fx) globalObj(g *ir.Global, as int) {
	o := &memObj{ty: g.Pointee}
	cnt := x.counts(g.Pointee)
	var init []*ir.Const
	for c := 0; c < nCls; c++ {
		if cnt[c] == 0 {
			continue
		}
		t := x.clsTy(c)
		at := x.b.tt.array(t, cnt[c])
		name := g.Name
		if name == "" {
			name = "g"
		}
		lg := x.b.m.addGlobal(name+"."+[...]string{"i32", "f32", "i16", "f16", "i64", "f64"}[c], at, as)
		if as == 0 {
			lg.internal = true
			lg.init = x.b.m.null(at)
		}
		o.ptr[c], o.size[c] = lg, cnt[c]
	}
	if as == 0 && g.Init != nil {
		init = []*ir.Const{g.Init}
		vals := x.konst(init[0])
		var per [nCls][]*lconst
		for i, l := range x.leaves(g.Pointee) {
			c := x.classOf(l)
			per[c] = append(per[c], x.memConst(vals[i].(*lconst), c))
		}
		for c := 0; c < nCls; c++ {
			if o.ptr[c] != nil {
				lg := o.ptr[c].(*lglobal)
				lg.init = x.b.m.agg(lg.t, per[c])
			}
		}
	}
	x.objs[g] = o
}

// memConst converts a leaf constant to its memory form (bool becomes i32).
func (x *fx) memConst(c *lconst, cls int) *lconst {
	if c.t.k == tInt && c.t.w == 1 {
		return x.b.m.ci(x.b.tt.i32, c.bits)
	}
	return c
}

func (x *fx) addRes(g *ir.Global) {
	ri := &resInfo{g: g, name: g.Name, space: uint32(max(g.Set, 0)), lower: uint32(max(g.Binding, 0)), size: 1}
	if r := x.regs[g]; r != nil {
		ri.space, ri.lower = r.space, r.lower
	}
	t := g.Pointee
	for t.Kind == ir.KArray {
		ri.array = true
		if t.N == 0 || ri.size == 0xFFFFFFFF {
			ri.size = 0xFFFFFFFF
		} else {
			ri.size *= uint32(t.N)
		}
		t = t.Elem
	}
	ri.pointee = t
	switch g.Space {
	case ir.SpaceStorage:
		if g.NonWritable {
			ri.class = rcSRV
		} else {
			ri.class = rcUAV
		}
		ri.kind = rkRawBuffer
		x.flags |= 1 << 4
	case ir.SpaceUniform, ir.SpacePushConstant:
		ri.class, ri.kind = rcCBV, rkCBuffer
		ri.bytes = (t.Size + 15) &^ 15
		if t.Kind != ir.KStruct || ri.bytes == 0 {
			x.unsupported("constant buffer %s is not a laid-out struct", g.Name)
		}
		if g.Space == ir.SpacePushConstant {
			ri.space, ri.lower = pushConstSpace, 0
		}
	case ir.SpaceUniformConstant:
		switch t.Kind {
		case ir.KSampler:
			ri.class, ri.kind, ri.cmp = rcSampler, rkSampler, t.Compare
		case ir.KImage:
			ri.class = rcSRV
			if t.Storage {
				ri.class = rcUAV
			}
			ri.kind = x.imageKind(t)
			if ri.count = g.TexelComponents; ri.count < 1 || ri.count > 4 {
				ri.count = 4 // not recorded (a module read from an older binary form): the widest element
			}
			switch {
			case t.Elem.Kind == ir.KFloat && t.Elem.Width == 16:
				ri.comp = 8
			case t.Elem.Kind == ir.KFloat:
				ri.comp = 9
			case t.Elem.Kind == ir.KInt && t.Elem.Signed:
				ri.comp = 4
			default:
				ri.comp = 5
			}
			if t.Storage && ri.comp == 9 && t.Format != "" {
				// Normalised storage formats (rgba8, rgba16snorm, ...) name the component type in the resource record.
				if f := t.Format; strings.HasSuffix(f, "snorm") {
					ri.comp = 13
				} else if f[len(f)-1] >= '0' && f[len(f)-1] <= '9' {
					ri.comp = 14
				}
			}
		default:
			x.unsupported("resource %s of type %s", g.Name, t)
		}
	}
	if ri.class == rcUAV {
		x.flags |= 0
	}
	x.res = append(x.res, ri)
	x.resOf[g] = ri
}

func (x *fx) imageKind(t *ir.Type) int {
	switch t.Dim {
	case ir.Dim1D:
		if t.Arrayed {
			return rkTexture1DArray
		}
		return rkTexture1D
	case ir.Dim2D:
		switch {
		case t.MS && t.Arrayed:
			return rkTexture2DMSArr
		case t.MS:
			return rkTexture2DMS
		case t.Arrayed:
			return rkTexture2DArray
		}
		return rkTexture2D
	case ir.Dim3D:
		return rkTexture3D
	case ir.DimCube:
		if t.Arrayed {
			return rkTextureCubeArr
		}
		return rkTextureCube
	case ir.DimBuffer:
		return rkTypedBuffer
	}
	x.unsupported("image dimension %s", t.Dim)
	return rkTexture2D
}

// ---- signatures ----

func compOf(t *ir.Type) int {
	switch {
	case t.Kind == ir.KFloat && t.Width == 16:
		return 8
	case t.Kind == ir.KFloat && t.Width == 64:
		return 10
	case t.Kind == ir.KFloat:
		return 9
	case t.Kind == ir.KInt && t.Signed:
		return 4
	case t.Kind == ir.KBool:
		return 5
	}
	return 5
}

// builtinSem describes a stage built-in: DXIL name, semantic kind, D3D system value, and whether it is
// laid out in the packed registers.
type semInfo struct {
	name   string
	kind   int
	sysVal int
	packed bool
	cols   int
}

func (x *fx) sem(g *ir.Global, out bool) (semInfo, bool) {
	ps := x.e.Stage == ir.StageFragment
	switch g.BuiltIn {
	case ir.BuiltInPosition:
		return semInfo{"SV_Position", 3, 1, true, 4}, true
	case ir.BuiltInFragCoord:
		return semInfo{"SV_Position", 3, 1, true, 4}, true
	case ir.BuiltInVertexIndex:
		return semInfo{"SV_VertexID", 1, 6, true, 1}, true
	case ir.BuiltInInstanceIndex:
		return semInfo{"SV_InstanceID", 2, 8, true, 1}, true
	case ir.BuiltInFrontFacing:
		return semInfo{"SV_IsFrontFace", 13, 9, true, 1}, true
	case ir.BuiltInFragDepth:
		switch x.e.Depth {
		case ir.DepthGreater:
			return semInfo{"SV_DepthGreaterEqual", 19, 67, false, 1}, true
		case ir.DepthLess:
			return semInfo{"SV_DepthLessEqual", 18, 68, false, 1}, true
		}
		return semInfo{"SV_Depth", 17, 65, false, 1}, true
	case ir.BuiltInSampleID:
		return semInfo{"SV_SampleIndex", 12, 10, true, 1}, true
	case ir.BuiltInPrimitiveID:
		return semInfo{"SV_PrimitiveID", 10, 7, true, 1}, true
	case ir.BuiltInSampleMask:
		return semInfo{"SV_Coverage", 14, 66, false, 1}, true
	case ir.BuiltInNone:
		_ = ps
	}
	x.unsupported("the built-in %s on %s %s has no DXIL signature element", g.BuiltIn, x.e.Stage, map[bool]string{false: "input", true: "output"}[out])
	return semInfo{}, false
}

func (x *fx) buildSig(bs []*sigBind, out bool) {
	ps := x.e.Stage == ir.StageFragment
	var live []*sigBind
	var dist []*sigBind
	for _, sb := range bs {
		g := sb.g
		if g.BuiltIn == ir.BuiltInClipDistance || g.BuiltIn == ir.BuiltInCullDistance {
			dist = append(dist, sb)
			if out {
				x.shadow(sb)
			}
			continue
		}
		var si semInfo
		// DXIL has no point-size system value: DXC keeps the member as a user element under its own semantic.
		user := g.BuiltIn == ir.BuiltInNone || g.BuiltIn == ir.BuiltInPointSize
		if user {
			name := "TEXCOORD"
			if g.Semantic != "" {
				name = g.Semantic
			}
			if out && ps {
				name = "SV_Target"
			}
			si = semInfo{name: name, packed: true}
			switch {
			case out && ps:
				si.kind, si.sysVal = 16, 64
			}
		} else {
			var ok bool
			if si, ok = x.sem(g, out); !ok {
				sb.skip = true
				if out {
					x.shadow(sb)
				}
				continue
			}
		}
		el := &sigElem{name: si.name, kind: si.kind, sysVal: si.sysVal, rows: 1, cols: 1, mask: 1, startRow: 0}
		t := g.Pointee
		switch t.Kind {
		case ir.KVector:
			el.cols = t.N
		case ir.KMatrix:
			el.rows, el.cols = t.Rows, t.Cols
		case ir.KArray:
			el.rows = t.N
			if e := t.Elem; e.Kind == ir.KVector {
				el.cols = e.N
			}
		case ir.KStruct:
			x.unsupported("%s is a struct stage variable", g.Name)
		}
		if si.cols > 0 && !user {
			el.cols = si.cols
		}
		if el.cols > 4 || el.rows < 1 {
			x.unsupported("%s does not fit a signature element", g.Name)
			continue
		}
		el.mask = 1<<uint(el.cols) - 1
		el.comp = compOf(sb.leaves[0])
		if user || si.name == "SV_Target" {
			el.index = max(g.Location, 0)
			if user && g.Semantic != "" && !(out && ps) {
				el.index = g.SemanticIndex
			}
		}
		switch {
		case !si.packed:
			el.startRow, el.startCol = -1, -1
		}
		el.interp = x.interp(g, el, out, ps, user)
		sb.el = el
		live = append(live, sb)
		if out {
			x.shadow(sb)
		}
	}
	live = append(live, x.distanceParts(dist)...)
	if ps && !out && x.o.PixelPosition {
		have := false
		for _, sb := range live {
			have = have || (sb.el != nil && sb.el.kind == 3)
		}
		if !have {
			// An element the shader never reads: it only holds row 0, where the vertex shader writes SV_Position.
			el := &sigElem{name: "SV_Position", kind: 3, sysVal: 1, rows: 1, cols: 4, mask: 15, comp: 9, interp: 4}
			live = append(live, &sigBind{g: &ir.Global{BuiltIn: ir.BuiltInFragCoord}, el: el})
		}
	}
	sort.SliceStable(live, func(a, b int) bool {
		ka, kb := sortKey(live[a], ps && !out), sortKey(live[b], ps && !out)
		return ka < kb
	})
	row := 0
	distBase := -1
	var els []*sigElem
	for i, sb := range live {
		el := sb.el
		el.id = i
		if sb.parent != nil {
			if distBase < 0 { // the distance elements sit together in the registers
				distBase = row
				row += (x.distTotal + 3) / 4
			}
			el.startRow += distBase
		} else if el.startRow == 0 && (el.kind == 0 || el.kind == 16 || el.kind == 3 || el.packedKind()) {
			el.startRow = row
			row += el.rows
		}
		els = append(els, el)
	}
	if out {
		x.si.outputs = els
	} else {
		x.si.inputs = els
	}
}

func (e *sigElem) packedKind() bool { return e.startRow >= 0 && e.kind != 0 }

func sortKey(sb *sigBind, psIn bool) int {
	if sb.parent != nil {
		// Clip and cull distances take the registers after every user element: a pixel shader has no input for them, so its
		// interpolants must sit where the vertex shader's do (the runtime rejects a stage pair whose registers differ).
		return 500
	}
	if sb.el != nil && sb.el.kind >= 17 && sb.el.kind <= 20 {
		return 1000 // depth and stencil-reference outputs follow the colour targets, as DXC lists them
	}
	if psIn && sb.g.BuiltIn != ir.BuiltInNone && sb.g.BuiltIn != ir.BuiltInPosition && sb.g.BuiltIn != ir.BuiltInFragCoord {
		// Pixel-shader inputs the vertex stage does not write (front face, sample and primitive index) come after the
		// interpolants, which must sit in the registers the vertex shader's outputs use.
		return 600 + int(sb.g.BuiltIn)
	}
	if sb.g.BuiltIn == ir.BuiltInPointSize {
		// DXIL has no point-size value, so DXC lists it as a user element, and a point size is declared after the
		// interpolants in practice. Its row goes after them: the pixel shader has no input for it, and the runtime
		// links the stages by the interpolants' rows, so a row taken before them would shift every one by a row.
		return 400
	}
	if sb.g.BuiltIn != ir.BuiltInNone {
		return -1000 + int(sb.g.BuiltIn)
	}
	return sb.g.Location
}

func (x *fx) interp(g *ir.Global, el *sigElem, out, ps, user bool) int {
	if el.kind != 0 && el.kind != 3 && el.kind != 16 {
		if ps && !out && el.kind != 0 && (el.kind == 13 || el.kind == 12 || el.kind == 10) {
			return 1
		}
		return 0
	}
	if el.kind == 16 {
		return 0
	}
	if el.kind == 3 {
		if ps && !out && (x.e.Depth == ir.DepthGreater || x.e.Depth == ir.DepthLess) {
			return 5
		}
		return 4
	}
	if !out && !ps {
		return 0 // vertex inputs
	}
	if el.comp == 4 || el.comp == 5 || g.Flat {
		if ps && !out {
			return 1
		}
		if !ps {
			return 1
		}
	}
	switch {
	case g.Sample && g.NoPerspective:
		return 7
	case g.Sample:
		return 6
	case g.Centroid && g.NoPerspective:
		return 5
	case g.Centroid:
		return 3
	case g.NoPerspective:
		return 4
	}
	return 2
}

// shadow makes the variable an output is written through; the epilogue copies it to the signature.
func (x *fx) shadow(sb *sigBind) {
	sb.obj = &memObj{ty: sb.g.Pointee}
	x.objs[sb.g] = sb.obj
}

// maxDistances is the most clip plus cull distance components a stage may write (two registers).
const maxDistances = 8

// distanceParts cuts the clip and cull distance variables into elements: the components of both, clip first, fill
// registers four at a time, and an element is the run of one kind inside one register, as DXC lays out
// float4 SV_ClipDistance0, SV_ClipDistance1 and the like. startRow is relative to the group.
func (x *fx) distanceParts(dist []*sigBind) []*sigBind {
	if len(dist) == 0 {
		return nil
	}
	sort.SliceStable(dist, func(a, b int) bool { return dist[a].g.BuiltIn < dist[b].g.BuiltIn })
	total := 0
	for _, sb := range dist {
		total += len(sb.leaves)
	}
	if total > maxDistances {
		x.unsupported("%d clip and cull distance components (a stage has at most %d)", total, maxDistances)
		return nil
	}
	x.distTotal = total
	var out []*sigBind
	pos := 0
	idx := map[int]int{} // next semantic index of each kind
	for _, sb := range dist {
		name, kind, sys := "SV_ClipDistance", 6, 2
		if sb.g.BuiltIn == ir.BuiltInCullDistance {
			name, kind, sys = "SV_CullDistance", 7, 3
		}
		for first := 0; first < len(sb.leaves); {
			n := min(4-(pos+first)%4, len(sb.leaves)-first)
			col := (pos + first) % 4
			el := &sigElem{name: name, kind: kind, sysVal: sys, rows: 1, cols: n, comp: compOf(sb.leaves[0]), mask: (1<<uint(n) - 1) << uint(col),
				startRow: (pos + first) / 4, startCol: col, index: idx[kind]}
			idx[kind]++
			el.interp = 2 // linear
			kid := &sigBind{g: sb.g, el: el, leaves: sb.leaves[first : first+n], first: first, parent: sb}
			sb.kids = append(sb.kids, kid)
			out = append(out, kid)
			first += n
		}
		pos += len(sb.leaves)
	}
	return out
}
