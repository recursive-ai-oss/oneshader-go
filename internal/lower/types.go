package lower

import (
	"strings"

	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

// scalar maps an HLSL scalar kind to its IR type.
func (l *lowerer) scalar(k layout.ScalarKind) *ir.Type {
	ts := l.ts
	h := l.opts.Enable16BitTypes
	switch k {
	case layout.Bool:
		return ts.Bool
	case layout.Int, layout.LiteralInt:
		return ts.I32
	case layout.UInt:
		return ts.U32
	case layout.Int16:
		return ts.I16
	case layout.UInt16:
		return ts.U16
	case layout.Int64:
		return ts.I64
	case layout.UInt64:
		return ts.U64
	case layout.Half, layout.Min16Float, layout.Min10Float:
		if h {
			return ts.F16
		}
		return ts.F32
	case layout.Min16Int:
		if h {
			return ts.I16
		}
		return ts.I32
	case layout.Min16UInt:
		if h {
			return ts.U16
		}
		return ts.U32
	case layout.Double:
		return ts.F64
	case layout.BFloat16:
		return ts.BF16
	}
	return ts.F32
}

// irType is the plain IR type of an HLSL type.
func (l *lowerer) irType(t layout.Type) *ir.Type {
	if r, ok := l.tcache[t]; ok {
		return r
	}
	r := l.irType1(t)
	l.tcache[t] = r
	return r
}

func (l *lowerer) irType1(t layout.Type) *ir.Type {
	ts := l.ts
	t = degenerate(t)
	if t.Kind() == layout.KindVoid {
		return ts.Void
	}
	switch x := t.(type) {
	case *layout.ScalarType:
		return l.scalar(x.ScalarKind())
	case *layout.VectorType:
		return ts.Vector(l.scalar(x.Elem.ScalarKind()), x.Count)
	case *layout.MatrixType:
		return l.matrixIR(l.scalar(x.Elem.ScalarKind()), x.Rows, x.Cols)
	case *layout.ArrayType:
		return ts.Array(l.irType(x.Elem), x.Length, 0)
	case *layout.EnumType:
		return l.scalar(x.Underlying.ScalarKind())
	case *layout.CooperativeMatrixType:
		return ts.Coop(l.scalar(x.Elem.ScalarKind()), x.Rows, x.Cols, ir.CoopUse(x.Use))
	case *layout.Struct:
		if s, ok := l.scache[x]; ok {
			return s
		}
		// Register a placeholder-free definition: members first (structs cannot contain themselves).
		slots := x.Slots()
		ms := make([]ir.Member, len(slots))
		for i, sl := range slots {
			f := x.Fields[sl.Field]
			ms[i] = ir.Member{Name: f.Name, Type: l.irType(f.Type), Offset: -1}
		}
		s := ts.Struct(x.Name, ms, false, 0)
		l.scache[x] = s
		return s
	case *layout.ResourceType:
		return l.resourceType(x)
	case *layout.SamplerType:
		return ts.Sampler(x.Comparison)
	}
	return ts.Invalid
}

// imageDesc maps a texture resource kind to the IR image type.
// imageFormatOf is the format a storage image or typed buffer is declared with. One without a declared
// format that is the target of an Interlocked call gets the 32-bit integer format its element implies, as
// Vulkan allows texel atomics only on r32i, r32ui and r32f images.
func (l *lowerer) imageFormatOf(v *sema.Var) string {
	if v.ImageFormat != "" {
		return v.ImageFormat
	}
	if l.atomicImgs == nil {
		l.atomicImgs = map[*sema.Var]bool{}
		for _, f := range l.info.Funcs {
			if f.Body == nil {
				continue
			}
			for call, c := range f.Body.Calls {
				if c == nil || !strings.HasPrefix(c.Intrinsic, "Interlocked") || len(call.Args) == 0 {
					continue
				}
				e := call.Args[0]
				for {
					ie, ok := e.(*syntax.IndexExpr)
					if !ok {
						break
					}
					e = ie.X
				}
				if ne, ok := e.(*syntax.NameExpr); ok {
					if r, ok := f.Body.Refs[ne].(*sema.Var); ok {
						l.atomicImgs[r] = true
					}
				}
			}
		}
	}
	if !l.atomicImgs[v] {
		return ""
	}
	t := v.Type
	for {
		a, ok := t.(*layout.ArrayType)
		if !ok {
			break
		}
		t = a.Elem
	}
	if r, ok := t.(*layout.ResourceType); ok && r.Element != nil {
		if st, ok := r.Element.(*layout.ScalarType); ok {
			switch st.ScalarKind() {
			case layout.Int:
				return "r32i"
			case layout.UInt:
				return "r32ui"
			}
		}
	}
	return ""
}

func (l *lowerer) resourceType(r *layout.ResourceType) *ir.Type { return l.resourceTypeFmt(r, "") }

func (l *lowerer) resourceTypeFmt(r *layout.ResourceType, format string) *ir.Type {
	var d ir.ImageDesc
	d.Format = format
	elem := r.Element
	sampled := l.ts.F32
	if elem != nil {
		if _, e, _, _ := scalarShape(elem); e != nil {
			sampled = l.scalar(e.ScalarKind())
			if sampled.Kind == ir.KBool {
				sampled = l.ts.U32
			}
		}
	}
	d.Sampled = sampled
	switch r.Resource {
	case layout.Texture1D:
		d.Dim = ir.Dim1D
	case layout.Texture1DArray:
		d.Dim, d.Arrayed = ir.Dim1D, true
	case layout.Texture2D:
		d.Dim = ir.Dim2D
	case layout.Texture2DArray:
		d.Dim, d.Arrayed = ir.Dim2D, true
	case layout.Texture2DMS:
		d.Dim, d.MS = ir.Dim2D, true
	case layout.Texture2DMSArray:
		d.Dim, d.MS, d.Arrayed = ir.Dim2D, true, true
	case layout.Texture3D:
		d.Dim = ir.Dim3D
	case layout.TextureCube:
		d.Dim = ir.DimCube
	case layout.TextureCubeArray:
		d.Dim, d.Arrayed = ir.DimCube, true
	case layout.RWTexture1D:
		d.Dim, d.Storage = ir.Dim1D, true
	case layout.RWTexture1DArray:
		d.Dim, d.Storage, d.Arrayed = ir.Dim1D, true, true
	case layout.RWTexture2D:
		d.Dim, d.Storage = ir.Dim2D, true
	case layout.RWTexture2DArray:
		d.Dim, d.Storage, d.Arrayed = ir.Dim2D, true, true
	case layout.RWTexture3D:
		d.Dim, d.Storage = ir.Dim3D, true
	case layout.BufferResource:
		d.Dim = ir.DimBuffer
	case layout.RWBuffer:
		d.Dim, d.Storage = ir.DimBuffer, true
	default:
		return l.ts.Invalid
	}
	return l.ts.Image(d)
}

// scalarShape returns the element scalar of a scalar, vector or matrix type.
func scalarShape(t layout.Type) (kind int, elem *layout.ScalarType, n int, ok bool) {
	switch x := degenerate(t).(type) {
	case *layout.ScalarType:
		return 1, x, 1, true
	case *layout.VectorType:
		return 2, x.Elem, x.Count, true
	case *layout.MatrixType:
		return 3, x.Elem, x.Rows * x.Cols, true
	}
	return 0, nil, 0, false
}

func (l *lowerer) layoutOpts() layout.Options {
	return layout.Options{Enable16BitTypes: l.opts.Enable16BitTypes, DefaultMatrixPacking: l.opts.MatrixPacking}
}

// laidOut builds the IR type of t with the byte layout lay (from layout.Compute).
func (l *lowerer) laidOut(lay *layout.Layout) *ir.Type {
	ts := l.ts
	switch x := lay.Type.(type) {
	case *layout.ArrayType:
		return ts.Array(l.laidOut(lay.Element), lay.Length, lay.Stride)
	case *layout.Struct:
		ms := make([]ir.Member, len(lay.Members))
		for i, m := range lay.Members {
			mt := l.laidOut(m.Layout)
			mem := ir.Member{Name: m.Name, Type: mt, Offset: m.Offset}
			if mat := matrixOf(m.Layout); mat != nil {
				mem.MatrixStride = mat.MatrixStride
				mem.RowMajor = mat.Packing == layout.RowMajor
			}
			if mem.MatrixStride == 0 && containsMatrix(mem.Type) {
				mem.MatrixStride = 4 * m.Layout.Size
			}
			if isMin16Type(m.Layout.Type) && mem.Type.ScalarOf() != nil && mem.Type.ScalarOf().Width == 32 {
				mem.Relaxed = true
			}
			ms[i] = mem
		}
		return ts.Struct(x.Name, ms, true, lay.Size)
	}
	// Buffers store bool as a 32-bit integer: Vulkan forbids bool in externally visible memory.
	switch x := lay.Type.(type) {
	case *layout.MatrixType:
		// An integer matrix is an array of row vectors; in a buffer (row_major only, checked by the front end) the
		// rows are placed MatrixStride bytes apart.
		if !x.Elem.IsFloat() && x.Elem.ScalarKind() != layout.Bool && lay.MatrixStride > 0 && !isDegenerateMatrix(x) {
			return ts.Array(ts.Vector(l.irType(x.Elem), x.Cols), x.Rows, lay.MatrixStride)
		}
	case *layout.ScalarType:
		if x.ScalarKind() == layout.Bool {
			return ts.U32
		}
	case *layout.VectorType:
		if x.Elem.ScalarKind() == layout.Bool {
			if x.Count == 1 {
				return ts.U32
			}
			return ts.Vector(ts.U32, x.Count)
		}
	}
	return l.irType(lay.Type)
}

func containsMatrix(t *ir.Type) bool {
	for n := 0; t != nil && n < 64; n++ {
		if t.Kind == ir.KMatrix {
			return true
		}
		if t.Kind != ir.KArray {
			return false
		}
		t = t.Elem
	}
	return false
}

// matrixOf finds the matrix layout inside a member's layout (through arrays).
func matrixOf(lay *layout.Layout) *layout.Layout {
	for n := 0; lay != nil && n < 64; n++ {
		if _, ok := lay.Type.(*layout.MatrixType); ok {
			if lay.MatrixStride == 0 {
				return nil
			}
			return lay
		}
		lay = lay.Element
	}
	return nil
}

// bufferStruct wraps an element layout as the block struct of a storage buffer: one runtime array.
func (l *lowerer) bufferStruct(name string, elem *layout.Layout) *ir.Type {
	stride := elem.Size
	if elem.Align > 1 {
		stride = (stride + elem.Align - 1) / elem.Align * elem.Align
	}
	at := l.ts.Array(l.laidOut(elem), 0, stride)
	mem := ir.Member{Name: "data", Type: at, Offset: 0}
	if mat := matrixOf(elem); mat != nil {
		mem.MatrixStride, mem.RowMajor = mat.MatrixStride, mat.Packing == layout.RowMajor
	} else if containsMatrix(at) {
		mem.MatrixStride = 4 * elem.Size
	}
	return l.ts.Struct(name, []ir.Member{mem}, true, 0)
}

// declareGlobals creates the IR globals for resources, constant buffers, push constants, groupshared and
// static variables, in declaration order.
func (l *lowerer) declareGlobals() {
	done := map[*sema.CBuffer]bool{}
	declareCB := func(cb *sema.CBuffer) {
		if done[cb] || cb.Layout == nil {
			return
		}
		done[cb] = true
		t := l.laidOut(cb.Layout)
		space, rules := ir.SpaceUniform, layout.RulesConstant
		if cb.IsTBuffer {
			space, rules = ir.SpaceStorage, layout.RulesStorage
		}
		g := l.m.AddGlobal(cb.Name, space, t)
		g.NonWritable = cb.IsTBuffer
		set, bind := bindingOf(cb.VkBinding, cb.Register)
		g.Set, g.Binding = set, bind
		if cb.Decl != nil {
			g.Pos = pos(cb.Decl.Span())
		}
		for i, mv := range cb.Members {
			l.cbGlobal[mv] = cbRef{g, i}
		}
		l.res.Resources = append(l.res.Resources, &Resource{CBuffer: cb, Name: cb.Name, Global: g, Layout: cb.Struct, Rules: rules})
	}
	// Constant buffers and resources go in declaration order: a cbuffer sits where its first member is declared.
	for _, v := range l.info.Globals {
		switch v.Kind {
		case sema.VarCBufferItem:
			if v.CBuffer != nil {
				declareCB(v.CBuffer)
			}
		case sema.VarSpecConst:
			l.declareSpec(v)
		case sema.VarResource:
			l.declareResource(v)
		case sema.VarGlobal:
			l.declareVarGlobal(v)
		}
	}
	for _, cb := range l.info.CBuffers {
		declareCB(cb)
	}
}

func bindingOf(vk *sema.VkBinding, reg *syntax.RegisterAnnotation) (set, binding int) {
	switch {
	case vk != nil:
		return vk.Set, vk.Binding
	case reg != nil:
		return reg.Space, reg.Index
	}
	return 0, 0
}

func (l *lowerer) declareSpec(v *sema.Var) {
	t := l.irType(v.Type)
	var bits uint64
	if v.Const != nil {
		bits = constBits(t, v.Const)
	}
	if f, ok := l.opts.SpecOverrides[v.Name]; ok {
		l.specVals[v] = l.scalarConst(t, int64(f), f)
		return
	}
	l.specs[v] = l.m.AddSpec(uint32(v.SpecID), v.Name, t, bits)
}

func (l *lowerer) declareVarGlobal(v *sema.Var) {
	t := l.irType(v.Type)
	switch {
	case v.Mods&syntax.ModGroupShared != 0:
		l.globals[v] = l.m.AddGlobal(v.Name, ir.SpaceWorkgroup, t)
	case v.PushConstant:
		l.declarePush(v)
	default:
		g := l.m.AddGlobal(v.Name, ir.SpacePrivate, t)
		if v.Const != nil {
			g.Init = l.constOf(t, v.Const)
		}
		l.globals[v] = g
	}
}

func (l *lowerer) declarePush(v *sema.Var) {
	t := v.Type
	if r, ok := t.(*layout.ResourceType); ok && r.Resource == layout.ConstantBuffer {
		t = r.Element
	}
	lay, err := layout.Compute(t, layout.RulesStorage, l.layoutOpts())
	if err != nil {
		l.fail(v.Span, "push constant '%s' has no layout: %v", v.Name, err)
		return
	}
	g := l.m.AddGlobal(v.Name, ir.SpacePushConstant, l.laidOut(lay))
	l.globals[v] = g
	res := &Resource{Var: v, Name: v.Name, Global: g, Layout: t, Rules: layout.RulesStorage}
	l.res.Push = res
}

// handleParamType is the pointer type a resource or sampler travels as when passed to a function, or nil
// for every other type. It names the same block types the globals use, so any buffer of one element type
// can be passed.
func (l *lowerer) handleParamType(t layout.Type) *ir.Type {
	switch x := t.(type) {
	case *layout.SamplerType:
		return l.ts.Pointer(ir.SpaceUniformConstant, l.ts.Sampler(x.Comparison))
	case *layout.ResourceType:
		switch x.Resource {
		case layout.ConstantBuffer:
			return nil
		case layout.StructuredBuffer, layout.RWStructuredBuffer, layout.AppendStructuredBuffer, layout.ConsumeStructuredBuffer:
			lay, err := layout.Compute(x.Element, layout.RulesStorage, l.layoutOpts())
			if err != nil {
				return nil
			}
			return l.ts.Pointer(ir.SpaceStorage, l.bufferStruct(bufferBlockName(x), lay))
		case layout.ByteAddressBuffer, layout.RWByteAddressBuffer:
			return l.ts.Pointer(ir.SpaceStorage, l.byteAddressStruct(x.Resource.String()))
		}
		return l.ts.Pointer(ir.SpaceUniformConstant, l.resourceTypeFmt(x, ""))
	}
	return nil
}

// bufferBlockName names a structured buffer's block after its kind and element, so buffers of one kind and
// element share a type.
func bufferBlockName(x *layout.ResourceType) string {
	return "type." + x.Resource.String() + "." + x.Element.String()
}

// passedToFunction reports whether any function takes a buffer of x's kind and element as a parameter. Only
// then do buffers of that kind share one block type (named by kind and element); otherwise each block keeps
// its buffer's name.
func (l *lowerer) passedToFunction(x *layout.ResourceType) bool {
	if l.passed == nil {
		l.passed = map[string]bool{}
		for _, f := range l.info.Funcs {
			for _, p := range f.Params {
				if rt, ok := p.Type.(*layout.ResourceType); ok {
					if rt.Element != nil {
						l.passed[bufferBlockName(rt)] = true
					} else {
						l.passed["type."+rt.Resource.String()] = true
					}
				}
			}
		}
	}
	if x.Element != nil {
		return l.passed[bufferBlockName(x)]
	}
	return l.passed["type."+x.Resource.String()]
}

func (l *lowerer) blockNameFor(name string, x *layout.ResourceType) string {
	if l.passedToFunction(x) {
		return bufferBlockName(x)
	}
	return name + "_buffer"
}

func (l *lowerer) byteAddressStructFor(name string, x *layout.ResourceType) *ir.Type {
	if l.passedToFunction(x) {
		return l.byteAddressStruct(x.Resource.String())
	}
	return l.ts.Struct(name+"_buffer", []ir.Member{{Name: "data", Type: l.ts.Array(l.ts.U32, 0, 4), Offset: 0}}, true, 0)
}

func (l *lowerer) byteAddressStruct(kind string) *ir.Type {
	return l.ts.Struct("type."+kind, []ir.Member{{Name: "data", Type: l.ts.Array(l.ts.U32, 0, 4), Offset: 0}}, true, 0)
}

func (l *lowerer) declareResource(v *sema.Var) {
	if v.PushConstant {
		l.declarePush(v)
		return
	}
	t := v.Type
	arr := 0
	var arrDims []int
	for {
		a, ok := t.(*layout.ArrayType)
		if !ok {
			break
		}
		arrDims = append(arrDims, a.Length)
		t = a.Elem
	}
	_ = arr
	var g *ir.Global
	res := &Resource{Var: v, Name: v.Name, Layout: t}
	switch x := t.(type) {
	case *layout.SamplerType:
		g = l.m.AddGlobal(v.Name, ir.SpaceUniformConstant, l.wrapArrays(l.ts.Sampler(x.Comparison), arrDims))
	case *layout.ResourceType:
		switch x.Resource {
		case layout.ConstantBuffer:
			lay, err := layout.Compute(x.Element, layout.RulesConstant, l.layoutOpts())
			if err != nil {
				l.fail(v.Span, "constant buffer '%s' has no layout: %v", v.Name, err)
				return
			}
			g = l.m.AddGlobal(v.Name, ir.SpaceUniform, l.wrapArrays(l.laidOut(lay), arrDims))
			res.Layout, res.Rules = x.Element, layout.RulesConstant
		case layout.StructuredBuffer, layout.RWStructuredBuffer, layout.AppendStructuredBuffer, layout.ConsumeStructuredBuffer:
			lay, err := layout.Compute(x.Element, layout.RulesStorage, l.layoutOpts())
			if err != nil {
				l.fail(v.Span, "buffer '%s' has no layout: %v", v.Name, err)
				return
			}
			g = l.m.AddGlobal(v.Name, ir.SpaceStorage, l.wrapArrays(l.bufferStruct(l.blockNameFor(v.Name, x), lay), arrDims))
			res.Layout, res.Rules = x.Element, layout.RulesStorage
			g.NonWritable = x.Resource == layout.StructuredBuffer
			if x.Resource == layout.AppendStructuredBuffer || x.Resource == layout.ConsumeStructuredBuffer {
				ct := l.ts.Struct(v.Name+"_counter", []ir.Member{{Name: "n", Type: l.ts.U32, Offset: 0}}, true, 4)
				res.Counter = l.m.AddGlobal(v.Name+"_counter", ir.SpaceStorage, ct)
				res.Counter.Counter = true
				res.Counter.Pos = pos(v.Span)
				if v.CounterBinding != nil {
					res.Counter.Set, res.Counter.Binding = v.CounterBinding.Set, v.CounterBinding.Binding
				}
			}
		case layout.ByteAddressBuffer, layout.RWByteAddressBuffer:
			bt := l.byteAddressStructFor(v.Name, x)
			g = l.m.AddGlobal(v.Name, ir.SpaceStorage, l.wrapArrays(bt, arrDims))
			g.NonWritable = x.Resource == layout.ByteAddressBuffer
			res.Layout = nil
		default:
			g = l.m.AddGlobal(v.Name, ir.SpaceUniformConstant, l.wrapArrays(l.resourceTypeFmt(x, l.imageFormatOf(v)), arrDims))
			if x.Element != nil {
				if _, _, n, ok := scalarShape(x.Element); ok && n >= 1 && n <= 4 {
					g.TexelComponents = n
				}
			}
		}
	default:
		l.fail(v.Span, "resource '%s' has an unsupported type", v.Name)
		return
	}
	set, bind := bindingOf(v.VkBinding, v.Register)
	g.Set, g.Binding = set, bind
	g.Pos = pos(v.Span)
	if v.ImageFormat != "" {
		g.ImageFormat = v.ImageFormat
	}
	res.Global = g
	l.globals[v] = g
	l.res.Resources = append(l.res.Resources, res)
}

func (l *lowerer) wrapArrays(t *ir.Type, dims []int) *ir.Type {
	for i := len(dims) - 1; i >= 0; i-- {
		t = l.ts.Array(t, dims[i], 0)
	}
	return t
}

func constBits(t *ir.Type, c *sema.ConstValue) uint64 {
	switch {
	case t.Kind == ir.KBool:
		if c.Kind == layout.Bool && c.Int != 0 || c.Kind != layout.Bool && c.Float != 0 {
			return 1
		}
		return 0
	case t.Kind == ir.KFloat:
		f := c.Float
		if c.Kind != layout.Float && c.Kind != layout.Double && c.Kind != layout.Half {
			f = float64(c.Int)
		}
		return floatBits(t, f)
	}
	if c.Kind == layout.Float || c.Kind == layout.Double {
		return uint64(int64(c.Float))
	}
	return uint64(c.Int)
}

// degenerate maps the shapes SPIR-V has no type for to the ones it has: a one-component vector and a 1x1
// matrix are scalars, a one-row or one-column matrix is a vector of its elements (as in the byte layout).
func degenerate(t layout.Type) layout.Type {
	switch x := t.(type) {
	case *layout.VectorType:
		if x.Count == 1 {
			return x.Elem
		}
	case *layout.MatrixType:
		switch n := x.Rows * x.Cols; {
		case n == 1:
			return x.Elem
		case x.Rows == 1 || x.Cols == 1:
			return layout.Vector(x.Elem, n)
		}
	}
	return t
}

// isDegenerateMatrix reports a one-row or one-column matrix (or 1x1), which lowers to a vector or scalar.
func isDegenerateMatrix(t layout.Type) bool {
	m, ok := t.(*layout.MatrixType)
	return ok && (m.Rows == 1 || m.Cols == 1)
}

// matrixIR is the IR type of an HLSL matrix. IR matrices hold floats, as SPIR-V's do; an integer or bool
// matrix is an array of row vectors, which has the same layout and the same row access.
func (l *lowerer) matrixIR(elem *ir.Type, rows, cols int) *ir.Type {
	if elem.Kind == ir.KFloat {
		return l.ts.Matrix(elem, rows, cols)
	}
	kind := ir.NoteIntMatrix
	if elem.Kind == ir.KBool {
		kind = ir.NoteBoolMatrix
	}
	if _, ok := l.m.HasNote(kind); !ok {
		l.m.Notes = append(l.m.Notes, ir.Note{Kind: kind})
	}
	return l.ts.Array(l.ts.Vector(elem, cols), rows, 0)
}
