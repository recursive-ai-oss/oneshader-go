package oneshader

import (
	"recursiveai.org/go/oneshader/internal/lower"
	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/shader"
	"recursiveai.org/go/oneshader/wgsl"
)

// deriveReflection describes the lowered shader's interface for the SPIR-V target.
func deriveReflection(src string, c *config, lr *lower.Result) *Reflection {
	r := &Reflection{SourceName: src, Targets: append([]Target(nil), c.targets...)}
	lo := layout.Options{Enable16BitTypes: c.enable16, DefaultMatrixPacking: lr.Packing}
	uses := make([]map[ir.Value]bool, len(lr.Entries))
	for i, e := range lr.Entries {
		uses[i] = usedValues(e.IR.Func)
	}
	stagesOf := func(g *ir.Global) StageSet {
		var s StageSet
		for i, e := range lr.Entries {
			if uses[i][g] {
				s |= 1 << stageOf(e.IR.Stage)
			}
		}
		return s
	}
	// One slot per selected target, in selection order. SPIR-V and WGSL share the Vulkan numbers for
	// resources; the MSL slot is filled by the MSL back end.
	slot := func(g *ir.Global) []Slot {
		var out []Slot
		for _, t := range c.targets {
			s := Slot{Target: t}
			if t == TargetSPIRV || t == TargetWGSL {
				s.Set, s.Binding = uint32(g.Set), uint32(g.Binding)
			}
			out = append(out, s)
		}
		return out
	}
	for _, res := range lr.Resources {
		out := Resource{Name: res.Name, Count: 1, Stages: stagesOf(res.Global), Slots: slot(res.Global)}
		if res.Counter != nil {
			out.CounterSlots = slot(res.Counter)
		}
		if res.CBuffer != nil {
			out.Kind = KindConstantBuffer
			if res.CBuffer.IsTBuffer {
				out.Kind = KindReadOnlyStorageBuffer
			}
			out.Layout = reflectType(res.CBuffer.Layout, c.enable16)
			out.Layout.Name = res.Name
		} else {
			t := res.Var.Type
			for {
				a, ok := t.(*layout.ArrayType)
				if !ok {
					break
				}
				out.Count *= uint32(a.Length)
				t = a.Elem
			}
			out.HLSLType = t.String()
			out.ImageFormat = res.Var.ImageFormat
			switch x := t.(type) {
			case *layout.SamplerType:
				out.Kind = KindSampler
			case *layout.ResourceType:
				out.Kind = kindOfResource(x.Resource)
				if res.Layout != nil && (res.Rules == layout.RulesStorage || res.Rules == layout.RulesConstant) {
					if lay, err := layout.Compute(res.Layout, res.Rules, lo); err == nil {
						out.Layout = reflectType(lay, c.enable16)
						// An element of a storage buffer is spaced by its alignment: a float3 element is 16 bytes.
						if res.Rules == layout.RulesStorage && out.Layout.Alignment > 0 {
							if m := out.Layout.Size % out.Layout.Alignment; m != 0 {
								out.Layout.Size += out.Layout.Alignment - m
							}
						}
					}
				}
			}
		}
		r.Resources = append(r.Resources, out)
	}
	for _, h := range lr.Heaps {
		out := Resource{Name: h.Name, Count: 0, Slots: []Slot{{Target: TargetSPIRV, Set: uint32(h.Set), Binding: uint32(h.Binding)}}, Heap: HeapResource}
		if h.Samplers {
			out.Heap = HeapSampler
		}
		for _, t := range h.Types {
			k := KindSampler
			if rt, ok := t.(*layout.ResourceType); ok {
				k = kindOfResource(rt.Resource)
			}
			out.HeapKinds = appendResKind(out.HeapKinds, k)
		}
		if len(out.HeapKinds) > 0 {
			out.Kind = out.HeapKinds[0]
		}
		for _, g := range h.Globals {
			out.Stages |= stagesOf(g)
		}
		r.Resources = append(r.Resources, out)
	}
	if lr.Push != nil {
		pc := PushConstant{Name: lr.Push.Name, Stages: stagesOf(lr.Push.Global)}
		for _, t := range c.targets {
			if t != TargetWGSL {
				continue // SPIR-V reads push constants from the pipeline layout; MSL's slot is added by its back end
			}
			sl := Slot{Target: t}
			if t == TargetWGSL {
				set, binding, _ := wgsl.PushSlot(lr.Module)
				sl.Set, sl.Binding = uint32(set), uint32(binding)
			}
			pc.Slots = append(pc.Slots, sl)
		}
		if lay, err := layout.Compute(lr.Push.Layout, layout.RulesStorage, lo); err == nil {
			pc.Layout = reflectType(lay, c.enable16)
		}
		r.PushConstants = append(r.PushConstants, pc)
	}
	for _, s := range lr.Module.Specs {
		sc := SpecConstant{Name: s.Name, ID: s.ID, Scalar: scalarKindOf(s.Ty), DefaultBits: uint32(s.Default)}
		for _, t := range c.targets {
			// SPIR-V constant id and WGSL override id are the same number.
			sl := SpecSlot{Target: t, Name: s.Name}
			if t == TargetSPIRV || t == TargetWGSL {
				sl.Index = s.ID
			}
			sc.Slots = append(sc.Slots, sl)
		}
		r.SpecConstants = append(r.SpecConstants, sc)
	}
	for i, e := range lr.Entries {
		ep := EntryPoint{Name: e.IR.Name, Stage: stageOf(e.IR.Stage)}
		if e.IR.Stage == ir.StageCompute {
			ep.WorkgroupSize = [3]uint32{uint32(e.IR.WorkgroupSize[0]), uint32(e.IR.WorkgroupSize[1]), uint32(e.IR.WorkgroupSize[2])}
		}
		var off uint32
		for k, g := range e.Inputs {
			for _, v := range stageVars(g, e.InSems[k], c.enable16) {
				if ep.Stage == StageVertex && v.BuiltIn == BuiltInNone {
					v.Offset = off
					off += formatSize(v)
				}
				ep.Inputs = append(ep.Inputs, v)
			}
		}
		if ep.Stage == StageVertex {
			ep.VertexStride = off
		}
		for k, g := range e.Outputs {
			ep.Outputs = append(ep.Outputs, stageVars(g, e.OutSems[k], c.enable16)...)
		}
		for _, res := range lr.Resources {
			if uses[i][res.Global] {
				ep.UsedResources = append(ep.UsedResources, res.Name)
			}
		}
		kinds := 0
		for _, h := range lr.Heaps {
			used := false
			for _, g := range h.Globals {
				used = used || uses[i][g]
			}
			if !used {
				continue
			}
			ep.UsedResources = append(ep.UsedResources, h.Name)
			if h.Samplers {
				ep.DescriptorHeaps |= HeapSampler
			} else {
				ep.DescriptorHeaps |= HeapResource
				kinds = len(heapKindsOf(h))
			}
		}
		ep.RequiredFeatures, ep.SubgroupOperations = scanFeatures(e.IR, uses[i], kinds)
		if lr.Push != nil && uses[i][lr.Push.Global] {
			ep.PushConstant = lr.Push.Name
		}
		for _, s := range lr.Module.Specs {
			if uses[i][s] {
				ep.UsedSpecConstants = append(ep.UsedSpecConstants, s.Name)
			}
		}
		r.EntryPoints = append(r.EntryPoints, ep)
	}
	return r
}

func stageOf(s ir.Stage) Stage {
	if s > ir.StageCompute {
		return StageCompute
	}
	return Stage(s) // equal numbering, pinned by TestStageNumbering
}

func kindOfResource(k layout.ResourceKind) ResourceKind {
	switch k {
	case layout.ConstantBuffer:
		return KindConstantBuffer
	case layout.BufferResource:
		return KindUniformTexelBuffer
	case layout.RWBuffer:
		return KindStorageTexelBuffer
	case layout.StructuredBuffer, layout.ByteAddressBuffer:
		return KindReadOnlyStorageBuffer
	case layout.RWStructuredBuffer, layout.AppendStructuredBuffer, layout.ConsumeStructuredBuffer, layout.RWByteAddressBuffer:
		return KindStorageBuffer
	}
	if k.IsReadWrite() {
		return KindStorageTexture
	}
	return KindSampledTexture
}

func scalarKindOf(t *ir.Type) layout.ScalarKind {
	switch {
	case t.Kind == ir.KBool:
		return layout.Bool
	case t.Kind == ir.KFloat && t.Width == 64:
		return layout.Double
	case t.Kind == ir.KFloat:
		return layout.Float
	case t.Kind == ir.KInt && t.Signed:
		return layout.Int
	}
	return layout.UInt
}

// usedValues returns every global and specialization constant the function or what it calls refers to.
func usedValues(f *ir.Func) map[ir.Value]bool {
	seen := map[*ir.Func]bool{}
	out := map[ir.Value]bool{}
	var walk func(f *ir.Func)
	walk = func(f *ir.Func) {
		if seen[f] {
			return
		}
		seen[f] = true
		for _, b := range f.Blocks {
			for _, in := range b.Insts {
				for _, a := range in.Args {
					switch a.(type) {
					case *ir.Global, *ir.SpecConst:
						out[a] = true
					}
				}
				if in.Callee != nil {
					walk(in.Callee)
				}
			}
		}
	}
	walk(f)
	return out
}

var builtInMap = map[ir.BuiltIn]BuiltIn{
	ir.BuiltInPosition: BuiltInPosition, ir.BuiltInFragCoord: BuiltInFragCoord, ir.BuiltInVertexIndex: BuiltInVertexIndex,
	ir.BuiltInInstanceIndex: BuiltInInstanceIndex, ir.BuiltInFrontFacing: BuiltInFrontFacing, ir.BuiltInFragDepth: BuiltInFragDepth,
	ir.BuiltInSampleID: BuiltInSampleIndex, ir.BuiltInSampleMask: BuiltInSampleMask, ir.BuiltInPrimitiveID: BuiltInPrimitiveIndex,
	ir.BuiltInLayer: BuiltInLayer, ir.BuiltInViewportIndex: BuiltInViewportIndex, ir.BuiltInClipDistance: BuiltInClipDistance,
	ir.BuiltInCullDistance: BuiltInCullDistance, ir.BuiltInGlobalInvocationID: BuiltInGlobalInvocationID,
	ir.BuiltInLocalInvocationID: BuiltInLocalInvocationID, ir.BuiltInWorkgroupID: BuiltInWorkgroupID,
	ir.BuiltInLocalInvocationIndex: BuiltInLocalInvocationIndex, ir.BuiltInSubgroupLocalInvocationID: BuiltInSubgroupLocalInvocationID,
	ir.BuiltInSubgroupSize: BuiltInSubgroupSize,
}

// stageVars returns the variables one stage global reflects as: one per location, so an array or a matrix takes
// consecutive locations and consecutive semantic indices (a float4 C[2] at COLOR0 is COLOR0 and COLOR1).
func stageVars(g *ir.Global, si lower.SemInfo, enable16 bool) []StageVariable {
	v := stageVar(g, si, enable16)
	n := 1
	t := si.Type
	for {
		a, ok := t.(*layout.ArrayType)
		if !ok {
			break
		}
		n *= a.Length
		t = a.Elem
	}
	if m, ok := t.(*layout.MatrixType); ok {
		n *= m.Rows
	}
	if n <= 1 || v.Location < 0 {
		return []StageVariable{v}
	}
	out := make([]StageVariable, n)
	for i := range out {
		out[i] = v
		out[i].Location += i
		out[i].SemanticIndex += uint32(i)
	}
	return out
}

func stageVar(g *ir.Global, si lower.SemInfo, enable16 bool) StageVariable {
	v := StageVariable{Name: stageVarName(si.Name), Semantic: canonicalSemantic(si.Semantic), SemanticIndex: uint32(si.Index), Location: -1, Format: shader.VertexFormat(si.Format)}
	if g.BuiltIn != ir.BuiltInNone {
		v.BuiltIn = builtInMap[g.BuiltIn]
	} else {
		v.Location = g.Location
	}
	if g.Flat {
		v.Interpolation = layout.InterpFlat
	} else if g.NoPerspective {
		v.Interpolation = layout.InterpNoPerspective
	} else if g.Centroid {
		v.Interpolation = layout.InterpCentroid
	} else if g.Sample {
		v.Interpolation = layout.InterpSample
	}
	v.Components = 1
	switch x := si.Type.(type) {
	case *layout.ScalarType:
		v.Scalar = x.ScalarKind()
	case *layout.VectorType:
		v.Scalar, v.Components = x.Elem.ScalarKind(), uint32(x.Count)
	case *layout.MatrixType:
		v.Scalar, v.Components = x.Elem.ScalarKind(), uint32(x.Cols)
	}
	if v.Format == "" && v.BuiltIn == BuiltInNone {
		pre, width := "float", "32"
		switch v.Scalar {
		case layout.Int, layout.Int16, layout.Min16Int:
			pre = "sint"
		case layout.UInt, layout.UInt16, layout.Min16UInt:
			pre = "uint"
		}
		switch v.Scalar {
		case layout.Int16, layout.UInt16:
			width = "16"
		case layout.Half, layout.Min16Float, layout.Min16Int, layout.Min16UInt:
			if enable16 {
				width = "16"
			}
		}
		f := pre + width
		if v.Components > 1 {
			f += "x" + string(rune('0'+v.Components))
		}
		v.Format = shader.VertexFormat(f)
	}
	return v
}

// formatSize is the byte size of a vertex format name such as "float32x3" or "unorm8x4".
func formatSize(v StageVariable) uint32 {
	f := string(v.Format)
	i := 0
	for i < len(f) && (f[i] < '0' || f[i] > '9') {
		i++
	}
	w := uint32(0)
	for i < len(f) && f[i] >= '0' && f[i] <= '9' {
		w = w*10 + uint32(f[i]-'0')
		i++
	}
	n := uint32(1)
	if i < len(f) && f[i] == 'x' {
		n = uint32(f[i+1] - '0')
	}
	if f == "unorm10-10-10-2" {
		return 4
	}
	if w == 0 {
		return 4 * v.Components
	}
	return w / 8 * n
}

// reflectType converts a buffer layout to its reflected form.
func reflectType(l *layout.Layout, enable16 bool) *ReflectedType {
	t := &ReflectedType{Size: uint32(l.Size), Alignment: uint32(l.Align)}
	switch x := l.Type.(type) {
	case *layout.ScalarType:
		t.Kind, t.Scalar = TypeScalar, reflectScalar(x.ScalarKind(), enable16)
	case *layout.VectorType:
		t.Kind, t.Scalar, t.Components = TypeVector, reflectScalar(x.Elem.ScalarKind(), enable16), uint32(x.Count)
	case *layout.MatrixType:
		if x.Rows == 1 || x.Cols == 1 {
			// A matrix with one row or one column is a vector in memory, whatever its packing.
			t.Kind, t.Scalar, t.Components = TypeVector, reflectScalar(x.Elem.ScalarKind(), enable16), uint32(x.Rows*x.Cols)
			break
		}
		t.Kind, t.Scalar, t.Rows, t.Cols = TypeMatrix, reflectScalar(x.Elem.ScalarKind(), enable16), uint32(x.Rows), uint32(x.Cols)
		t.MatrixStride, t.Packing = uint32(l.MatrixStride), l.Packing
		if n := x.Elem.StorageBytes(enable16); n != 4 {
			t.ElementBytes = uint32(n)
		}
	case *layout.ArrayType:
		t.Kind, t.ArrayLength, t.ArrayStride = TypeArray, uint32(l.Length), uint32(l.Stride)
		t.Element = reflectType(l.Element, enable16)
	case *layout.Struct:
		t.Kind, t.Name = TypeStruct, x.Name
		for _, m := range l.Members {
			t.Members = append(t.Members, ReflectedMember{Name: m.Name, Offset: uint32(m.Offset), Type: reflectType(m.Layout, enable16)})
		}
	}
	return t
}

var _ = sema.StageVertex

func appendResKind(ks []ResourceKind, k ResourceKind) []ResourceKind {
	for _, x := range ks {
		if x == k {
			return ks
		}
	}
	return append(ks, k)
}

func heapKindsOf(h *lower.Heap) []ResourceKind {
	var ks []ResourceKind
	for _, t := range h.Types {
		k := KindSampler
		if rt, ok := t.(*layout.ResourceType); ok {
			k = kindOfResource(rt.Resource)
		}
		ks = appendResKind(ks, k)
	}
	return ks
}

// systemValues spells the SV_ semantics the way HLSL documents them, keyed by the ASCII-folded name.
var systemValues = map[string]string{}

func init() {
	for _, n := range []string{"SV_Position", "SV_Target", "SV_Depth", "SV_DepthGreaterEqual", "SV_DepthLessEqual", "SV_Coverage", "SV_VertexID",
		"SV_InstanceID", "SV_IsFrontFace", "SV_PrimitiveID", "SV_SampleIndex", "SV_RenderTargetArrayIndex", "SV_ViewportArrayIndex",
		"SV_ClipDistance", "SV_CullDistance", "SV_DispatchThreadID", "SV_GroupID", "SV_GroupIndex", "SV_GroupThreadID", "SV_StencilRef",
		"SV_InnerCoverage", "SV_ShadingRate", "SV_ViewID", "SV_Barycentrics"} {
		systemValues[asciiLower(n)] = n
	}
}

func asciiLower(s string) string {
	b := []byte(s)
	for i, c := range b {
		if c >= 'A' && c <= 'Z' {
			b[i] = c + 32
		}
	}
	return string(b)
}

// canonicalSemantic returns the documented spelling of a system-value semantic (SV_Position for sv_position or
// SV_POSITION); other semantics keep the source spelling. A trailing index is kept.
func canonicalSemantic(s string) string {
	end := len(s)
	for end > 0 && s[end-1] >= '0' && s[end-1] <= '9' {
		end--
	}
	if n, ok := systemValues[asciiLower(s[:end])]; ok {
		return n + s[end:]
	}
	return s
}

// stageVarName is the name a stage variable is reflected under: the parameter or struct member, without the
// entry-point and parameter prefix lowering gives its global ("VSMain.i.UV" is "UV").
func stageVarName(n string) string {
	for i := len(n) - 1; i >= 0; i-- {
		if n[i] == '.' {
			return n[i+1:]
		}
	}
	return n
}

// reflectScalar is the scalar a buffer holds: without 16-bit types enabled, half and the min-precision types
// are stored as 32-bit values and reflect as float, int and uint.
func reflectScalar(k layout.ScalarKind, enable16 bool) layout.ScalarKind {
	if enable16 {
		return k
	}
	switch k {
	case layout.Half, layout.Min16Float, layout.Min10Float:
		return layout.Float
	case layout.Min16Int:
		return layout.Int
	case layout.Min16UInt:
		return layout.UInt
	}
	return k
}
