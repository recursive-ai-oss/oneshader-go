package oneshader

import (
	"slices"

	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/pipeline"
	"recursiveai.org/go/oneshader/shader"
)

func shaderStage(s Stage) shader.Stage {
	switch s {
	case StageVertex:
		return shader.Vertex
	case StagePixel:
		return shader.Pixel
	}
	return shader.Compute
}

func shaderKind(k ResourceKind) shader.ResourceKind { return shader.ResourceKind(k) }

// EntryLayout returns the pipeline-layout description of an entry point: the resources it uses with their
// slots, texture dimensions and Metal indices, its push-constant block with the type of every member, its
// vertex input, workgroup size, required features and specialization constants. It fails with
// pipeline.UnknownEntryPoint when the shader has no such entry point and pipeline.IncompleteReflection when
// a used resource has no SPIR-V or WGSL slot.
func (r *Reflection) EntryLayout(entry string) (*pipeline.EntryLayout, error) {
	var ep *EntryPoint
	for i := range r.EntryPoints {
		if r.EntryPoints[i].Name == entry {
			ep = &r.EntryPoints[i]
			break
		}
	}
	if ep == nil {
		return nil, &pipeline.Error{Kind: pipeline.UnknownEntryPoint, Message: "oneshader: the shader has no entry point '" + entry + "'; the reflection lists " + entryNames(r)}
	}
	e := &pipeline.EntryLayout{Name: ep.Name, Stage: shaderStage(ep.Stage), Workgroup: ep.WorkgroupSize,
		Subgroups: shader.SubgroupOps(ep.SubgroupOperations), Features: shader.Features(ep.RequiredFeatures)}
	stage := shader.StageSet(1) << e.Stage
	for _, name := range ep.UsedResources {
		i := slices.IndexFunc(r.Resources, func(x Resource) bool { return x.Name == name })
		if i < 0 {
			return nil, &pipeline.Error{Kind: pipeline.IncompleteReflection, Message: "oneshader: entry point '" + entry + "' uses '" + name + "', which the reflection does not list"}
		}
		res := r.Resources[i]
		pr := pipeline.Resource{Name: res.Name, Kind: shaderKind(res.Kind), Count: res.Count, Unbounded: res.Count == 0,
			Heap: shader.Heap(res.Heap), Stages: stage, StorageFormat: res.ImageFormat, MetalIndex: pipeline.NoIndex}
		for _, k := range res.HeapKinds {
			pr.HeapKinds = append(pr.HeapKinds, shaderKind(k))
		}
		found := false
		for _, s := range res.Slots {
			switch s.Target {
			case TargetSPIRV:
				pr.Set, pr.Binding, found = s.Set, s.Binding, true
			case TargetWGSL:
				if !found {
					pr.Set, pr.Binding, found = s.Set, s.Binding, true
				}
			}
		}
		for _, s := range res.Slots {
			if s.Target == TargetMSL {
				pr.MetalIndex = s.Binding
			}
		}
		if !found && len(res.Slots) > 0 {
			// Compiled for MSL alone: the layout's slot is the one the only target gives.
			pr.Set, pr.Binding, found = res.Slots[0].Set, res.Slots[0].Binding, true
		}
		if !found {
			return nil, &pipeline.Error{Kind: pipeline.IncompleteReflection, Message: "oneshader: resource '" + res.Name + "' has no Vulkan slot; compile with the SPIR-V target"}
		}
		pr.Dimension, pr.Texel, pr.Comparison = classifyHLSLType(res.HLSLType, res.Kind)
		e.Resources = append(e.Resources, pr)
	}
	if ep.PushConstant != "" {
		for _, p := range r.PushConstants {
			if p.Name != ep.PushConstant {
				continue
			}
			b := &pipeline.PushBlock{Name: p.Name, Stages: stage, MetalIndex: pipeline.NoIndex}
			if p.Layout != nil {
				b.Size = p.Layout.Size
				b.Members = pushLeaves(nil, p.Layout, 0, 0)
			}
			for _, s := range p.Slots {
				switch s.Target {
				case TargetMSL:
					b.MetalIndex = s.Binding
				case TargetWGSL:
					b.HasWGSL, b.WGSLGroup, b.WGSLBinding = true, s.Set, s.Binding
				}
			}
			e.Push = b
		}
	}
	if ep.Stage == StageVertex {
		v := &pipeline.VertexLayout{Stride: ep.VertexStride}
		for _, in := range ep.Inputs {
			if in.Location >= 0 && in.BuiltIn == BuiltInNone && in.Format != "" {
				v.Attributes = append(v.Attributes, pipeline.VertexAttribute{Location: uint32(in.Location), Format: shader.VertexFormat(in.Format), Offset: in.Offset})
			}
		}
		e.Vertex = v
	}
	e.Spec = r.specLayouts(ep.UsedSpecConstants)
	return e, nil
}

func entryNames(r *Reflection) string {
	s := ""
	for i, e := range r.EntryPoints {
		if i > 0 {
			s += ", "
		}
		s += e.Name
	}
	if s == "" {
		return "no entry points"
	}
	return s
}

// pushLeaves flattens a block's type into byte ranges with a type key; depth and count are bounded.
func pushLeaves(out []pipeline.PushMember, t *ReflectedType, base uint32, depth int) []pipeline.PushMember {
	if t == nil || depth > 16 || len(out) > 4096 {
		return out
	}
	switch t.Kind {
	case TypeStruct:
		for _, m := range t.Members {
			out = pushLeaves(out, m.Type, base+m.Offset, depth+1)
		}
	case TypeArray:
		n := t.ArrayLength
		if n == 0 {
			return out
		}
		for i := uint32(0); i < min(n, 4096); i++ {
			out = pushLeaves(out, t.Element, base+i*t.ArrayStride, depth+1)
		}
	default:
		key := t.Scalar.String()
		switch t.Kind {
		case TypeVector:
			key += "x" + string(rune('0'+t.Components))
		case TypeMatrix:
			key += "x" + string(rune('0'+t.Rows)) + "x" + string(rune('0'+t.Cols)) + "/" + t.Packing.String()
		}
		out = append(out, pipeline.PushMember{Offset: base, Size: t.Size, Type: key})
	}
	return out
}

// classifyHLSLType reads a texture's dimension and texel kind and a sampler's comparison flag from the
// declared HLSL type ("Texture2DArray<float4>", "RWTexture3D<uint>", "SamplerComparisonState").
func classifyHLSLType(t string, k ResourceKind) (pipeline.Dimension, pipeline.TexelKind, bool) {
	base, elem := t, ""
	for i := 0; i < len(t); i++ {
		if t[i] == '<' {
			base, elem = t[:i], t[i+1:]
			break
		}
	}
	if k == KindSampler {
		return pipeline.DimNone, pipeline.TexelNone, base == "SamplerComparisonState"
	}
	if len(base) > 2 && base[:2] == "RW" {
		base = base[2:]
	}
	if len(base) > 16 && base[:16] == "RasterizerOrdere" {
		base = base[len("RasterizerOrdered"):]
	}
	d := pipeline.DimNone
	switch base {
	case "Texture1D":
		d = pipeline.Dim1D
	case "Texture1DArray":
		d = pipeline.Dim1DArray
	case "Texture2D":
		d = pipeline.Dim2D
	case "Texture2DArray":
		d = pipeline.Dim2DArray
	case "Texture2DMS":
		d = pipeline.Dim2DMultisampled
	case "Texture2DMSArray":
		d = pipeline.Dim2DMultisampledArray
	case "Texture3D":
		d = pipeline.Dim3D
	case "TextureCube":
		d = pipeline.DimCube
	case "TextureCubeArray":
		d = pipeline.DimCubeArray
	}
	tk := pipeline.TexelNone
	if d != pipeline.DimNone || k == KindUniformTexelBuffer || k == KindStorageTexelBuffer {
		tk = pipeline.TexelFloat
		switch {
		case hasPrefix(elem, "uint"):
			tk = pipeline.TexelUint
		case hasPrefix(elem, "int"):
			tk = pipeline.TexelSint
		}
	}
	return d, tk, false
}

func hasPrefix(s, p string) bool { return len(s) >= len(p) && s[:len(p)] == p }

// SpecLayouts returns every specialization constant of the shader by increasing id, as a pipeline layout sees them.
func (r *Reflection) SpecLayouts() []pipeline.SpecConstant {
	names := make([]string, len(r.SpecConstants))
	for i, c := range r.SpecConstants {
		names[i] = c.Name
	}
	return r.specLayouts(names)
}

func (r *Reflection) specLayouts(names []string) []pipeline.SpecConstant {
	var out []pipeline.SpecConstant
	for _, name := range names {
		for _, c := range r.SpecConstants {
			if c.Name != name {
				continue
			}
			// Metal's function-constant index is the constant's id unless the MSL slot says otherwise.
			sc := pipeline.SpecConstant{Name: c.Name, ID: c.ID, Default: c.DefaultBits, MetalIndex: c.ID}
			switch c.Scalar {
			case layout.Bool:
				sc.Type = pipeline.SpecBool
			case layout.Int:
				sc.Type = pipeline.SpecInt
			case layout.UInt:
				sc.Type = pipeline.SpecUint
			default:
				sc.Type = pipeline.SpecFloat
			}
			for _, s := range c.Slots {
				if s.Target == TargetMSL {
					sc.MetalIndex = s.Index
				}
			}
			out = append(out, sc)
		}
	}
	slices.SortStableFunc(out, func(a, b pipeline.SpecConstant) int {
		switch {
		case a.ID < b.ID:
			return -1
		case a.ID > b.ID:
			return 1
		}
		return 0
	})
	return out
}
