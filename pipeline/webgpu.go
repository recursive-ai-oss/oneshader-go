package pipeline

import (
	"slices"

	"recursiveai.org/go/oneshader/shader"
)

// BufferType is a GPUBufferBindingType, spelled as WebGPU spells it.
type BufferType string

// Buffer binding types.
const (
	BufferUniform         BufferType = "uniform"
	BufferStorage         BufferType = "storage"
	BufferReadOnlyStorage BufferType = "read-only-storage"
)

// SamplerType is a GPUSamplerBindingType.
type SamplerType string

// Sampler binding types.
const (
	SamplerFiltering    SamplerType = "filtering"
	SamplerNonFiltering SamplerType = "non-filtering"
	SamplerComparison   SamplerType = "comparison"
)

// StorageAccess is a GPUStorageTextureAccess.
type StorageAccess string

// Storage texture access modes.
const (
	AccessWriteOnly StorageAccess = "write-only"
	AccessReadOnly  StorageAccess = "read-only"
	AccessReadWrite StorageAccess = "read-write"
)

// SampleType is a GPUTextureSampleType.
type SampleType string

// Texture sample types.
const (
	SampleFloat             SampleType = "float"
	SampleUnfilterableFloat SampleType = "unfilterable-float"
	SampleDepth             SampleType = "depth"
	SampleSint              SampleType = "sint"
	SampleUint              SampleType = "uint"
)

// ViewDimension is a GPUTextureViewDimension.
type ViewDimension string

// Texture view dimensions.
const (
	View1D        ViewDimension = "1d"
	View2D        ViewDimension = "2d"
	View2DArray   ViewDimension = "2d-array"
	ViewCube      ViewDimension = "cube"
	ViewCubeArray ViewDimension = "cube-array"
	View3D        ViewDimension = "3d"
)

// WebGPU shader stage bits (GPUShaderStage, WebGPU Shader stages).
const (
	WebGPUVertex   uint32 = 1
	WebGPUFragment uint32 = 2
	WebGPUCompute  uint32 = 4
)

func webgpuStages(s shader.StageSet) uint32 {
	var v uint32
	if s.Has(shader.Vertex) {
		v |= WebGPUVertex
	}
	if s.Has(shader.Pixel) {
		v |= WebGPUFragment
	}
	if s.Has(shader.Compute) {
		v |= WebGPUCompute
	}
	return v
}

// BindEntryKind says which member of a bind group layout entry applies.
type BindEntryKind uint8

// Bind group layout entry kinds.
const (
	EntryBuffer BindEntryKind = iota
	EntryTexture
	EntrySampler
	EntryStorageTexture
)

// String returns "Buffer", "Texture", "Sampler" or "StorageTexture".
func (k BindEntryKind) String() string {
	return [...]string{"Buffer", "Texture", "Sampler", "StorageTexture"}[min(k, EntryStorageTexture)]
}

// BindGroupEntry is a GPUBindGroupLayoutEntry. Only the members of its Kind are set.
type BindGroupEntry struct {
	Name       string
	Binding    uint32
	Visibility uint32
	Kind       BindEntryKind
	// Buffer
	BufferType       BufferType
	HasDynamicOffset bool
	// IsPushConstant marks the uniform buffer that stands in for the push-constant block.
	IsPushConstant bool
	// Texture
	SampleType    SampleType
	ViewDimension ViewDimension
	Multisampled  bool
	// Sampler
	SamplerType SamplerType
	// StorageTexture (ViewDimension too)
	Access        StorageAccess
	StorageFormat string
}

// BindGroupLayout is one group's entries by increasing binding.
type BindGroupLayout struct {
	Group   uint32
	Entries []BindGroupEntry
}

// WebGPUPush describes the uniform buffer standing in for a push-constant block.
type WebGPUPush struct {
	Name           string
	Group, Binding uint32
	Size           uint32
	// BufferSize is Size rounded up to 16 bytes, the size to create the buffer with.
	BufferSize uint32
	Visibility uint32
}

// WebGPULayout is what bind group layouts are created from.
type WebGPULayout struct {
	Groups        []BindGroupLayout
	PushConstants []WebGPUPush
}

// WebGPUOptions shapes Layout.WebGPU. The shader does not record whether a texture is a depth texture sampled
// with a comparison sampler, or how a storage texture is accessed, so the host names them; defaults are float
// textures, filtering samplers and write-only storage textures.
type WebGPUOptions struct {
	// Adjust: WidenSets widens groups.
	Adjust
	DepthTextures          []string
	UnfilterableTextures   []string
	NonFilteringSamplers   []string
	ReadOnlyStorageBuffers []string
	StorageAccess          map[string]StorageAccess
	// TextureDimensions picks the view dimension of a slot whose entry points disagreed (UnionOptions.IgnoreTextureDimension).
	TextureDimensions map[Slot]Dimension
}

var webgpuFormats = map[string]string{
	"rgba32f": "rgba32float", "rgba16f": "rgba16float", "r32f": "r32float", "rgba8": "rgba8unorm", "rgba8snorm": "rgba8snorm",
	"rg32f": "rg32float", "rgba32i": "rgba32sint", "rgba16i": "rgba16sint", "rgba8i": "rgba8sint", "r32i": "r32sint",
	"rg32i": "rg32sint", "rgba32ui": "rgba32uint", "rgba16ui": "rgba16uint", "rgba8ui": "rgba8uint", "r32ui": "r32uint",
	"rg32ui":      "rg32uint",
	"rgba32float": "rgba32float", "rgba16float": "rgba16float", "r32float": "r32float", "rgba8unorm": "rgba8unorm",
	"rg32float": "rg32float", "rgba32sint": "rgba32sint", "rgba16sint": "rgba16sint", "rgba8sint": "rgba8sint",
	"r32sint": "r32sint", "rg32sint": "rg32sint", "rgba32uint": "rgba32uint", "rgba16uint": "rgba16uint", "rgba8uint": "rgba8uint",
	"r32uint": "r32uint", "rg32uint": "rg32uint",
}

func viewDimension(d Dimension) (v ViewDimension, ms bool, ok bool) {
	switch d {
	case Dim1D:
		return View1D, false, true
	case Dim2D:
		return View2D, false, true
	case Dim2DMultisampled:
		return View2D, true, true
	case Dim2DArray:
		return View2DArray, false, true
	case Dim3D:
		return View3D, false, true
	case DimCube:
		return ViewCube, false, true
	case DimCubeArray:
		return ViewCubeArray, false, true
	}
	return "", false, false
}

// WebGPU converts the layout to bind group layout entries, with the push-constant block as a uniform buffer
// at the group and binding the compiler reserved. What WebGPU cannot express (resource arrays and heaps, typed
// buffers, 1D array textures, multisampled arrays, storage textures without [[vk::image_format]]) is an
// Unsupported error that says what to change; a push-constant block needs the WGSL target (MissingTarget).
func (l *Layout) WebGPU(opt WebGPUOptions) (*WebGPULayout, error) {
	out := &WebGPULayout{}
	maxGroup := -1
	for _, g := range l.Groups {
		maxGroup = max(maxGroup, int(g.Set))
	}
	for _, p := range l.Push {
		if !p.HasWGSL {
			return nil, errf(MissingTarget, "pipeline: push-constant block '%s' has no WGSL slot; compile the shader with the WGSL target", p.Name)
		}
		maxGroup = max(maxGroup, int(p.WGSLGroup))
	}
	out.Groups = make([]BindGroupLayout, maxGroup+1)
	for i := range out.Groups {
		out.Groups[i] = BindGroupLayout{Group: uint32(i), Entries: []BindGroupEntry{}}
	}
	for _, g := range l.Groups {
		bg := &out.Groups[g.Set]
		for _, r := range g.Resources {
			e := BindGroupEntry{Name: r.Name, Binding: r.Binding, Visibility: webgpuStages(opt.stages(r))}
			if r.Unbounded || r.Count != 1 {
				return nil, errf(Unsupported, "pipeline: '%s' is a resource array; WebGPU has no binding arrays, declare single resources", r.Name)
			}
			switch r.Kind {
			case shader.ConstantBuffer:
				e.Kind, e.BufferType = EntryBuffer, BufferUniform
				e.HasDynamicOffset = opt.dynamic(r)
			case shader.ReadOnlyStorageBuffer, shader.StorageBuffer:
				e.Kind, e.BufferType = EntryBuffer, BufferStorage
				if r.Kind == shader.ReadOnlyStorageBuffer || slices.Contains(opt.ReadOnlyStorageBuffers, r.Name) {
					e.BufferType = BufferReadOnlyStorage
				} else if r.MergedAccess {
					return nil, errf(Unsupported, "pipeline: '%s' is read-only in some entry points and read-write in others; list it in WebGPUOptions.ReadOnlyStorageBuffers to declare it read-only-storage", r.Name)
				}
				e.HasDynamicOffset = opt.dynamic(r)
			case shader.UniformTexelBuffer, shader.StorageTexelBuffer:
				return nil, errf(Unsupported, "pipeline: '%s' is a typed buffer; WebGPU has none, use a StructuredBuffer or a texture", r.Name)
			case shader.Sampler:
				e.Kind, e.SamplerType = EntrySampler, SamplerFiltering
				if r.Comparison {
					e.SamplerType = SamplerComparison
				} else if slices.Contains(opt.NonFilteringSamplers, r.Name) {
					e.SamplerType = SamplerNonFiltering
				}
			case shader.SampledTexture, shader.StorageTexture:
				dim := r.Dimension
				if len(r.Dimensions) > 1 {
					d, ok := opt.TextureDimensions[Slot{r.Set, r.Binding}]
					if !ok {
						return nil, errf(Unsupported, "pipeline: '%s' is read as several texture dimensions; pick one in WebGPUOptions.TextureDimensions", r.Name)
					}
					dim = d
				}
				vd, ms, ok := viewDimension(dim)
				if !ok {
					return nil, errf(Unsupported, "pipeline: '%s' is a %s texture, which WebGPU cannot bind", r.Name, dim)
				}
				e.ViewDimension, e.Multisampled = vd, ms
				if r.Kind == shader.StorageTexture {
					f, ok := webgpuFormats[r.StorageFormat]
					if !ok {
						return nil, errf(Unsupported, "pipeline: storage texture '%s' has no usable format; WebGPU needs one, add [[vk::image_format(\"rgba8\")]] (or another format WGSL has) to its declaration", r.Name)
					}
					e.Kind, e.StorageFormat, e.Access = EntryStorageTexture, f, AccessWriteOnly
					if a, ok := opt.StorageAccess[r.Name]; ok {
						e.Access = a
					}
					e.Multisampled = false
					break
				}
				e.Kind = EntryTexture
				switch {
				case r.Texel == TexelSint:
					e.SampleType = SampleSint
				case r.Texel == TexelUint:
					e.SampleType = SampleUint
				case r.Texel == TexelDepth || slices.Contains(opt.DepthTextures, r.Name):
					e.SampleType = SampleDepth
				case slices.Contains(opt.UnfilterableTextures, r.Name):
					e.SampleType = SampleUnfilterableFloat
				default:
					e.SampleType = SampleFloat
				}
			}
			bg.Entries = append(bg.Entries, e)
		}
	}
	for _, p := range l.Push {
		vis := webgpuStages(p.Stages | opt.WidenPush)
		bg := &out.Groups[p.WGSLGroup]
		bg.Entries = append(bg.Entries, BindGroupEntry{Name: p.Name, Binding: p.WGSLBinding, Visibility: vis, Kind: EntryBuffer,
			BufferType: BufferUniform, IsPushConstant: true})
		out.PushConstants = append(out.PushConstants, WebGPUPush{Name: p.Name, Group: p.WGSLGroup, Binding: p.WGSLBinding,
			Size: p.Size, BufferSize: (p.Size + 15) &^ 15, Visibility: vis})
	}
	for i := range out.Groups {
		slices.SortStableFunc(out.Groups[i].Entries, func(a, b BindGroupEntry) int { return cmp32(a.Binding, b.Binding) })
	}
	return out, nil
}
