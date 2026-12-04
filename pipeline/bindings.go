package pipeline

import "recursiveai.org/go/oneshader/shader"

// BindingType is the API-neutral type of a binding.
type BindingType uint8

// Binding types.
const (
	BindUniformBuffer BindingType = iota
	BindReadOnlyStorageBuffer
	BindStorageBuffer
	BindSampledTexture
	BindStorageTexture
	BindSampler
	BindUniformTexelBuffer
	BindStorageTexelBuffer
)

var bindingNames = [...]string{"UniformBuffer", "ReadOnlyStorageBuffer", "StorageBuffer", "SampledTexture", "StorageTexture",
	"Sampler", "UniformTexelBuffer", "StorageTexelBuffer"}

// String returns the type's name.
func (t BindingType) String() string {
	if int(t) < len(bindingNames) {
		return bindingNames[t]
	}
	return "BindingType(invalid)"
}

// BindingDescription describes one binding without any API's vocabulary.
type BindingDescription struct {
	Set, Binding uint32
	Name         string
	Type         BindingType
	// Count is the array size; 0 for an unbounded array or a descriptor heap.
	Count  uint32
	Stages shader.StageSet
	// IsDynamic reports a buffer used with a dynamic offset.
	IsDynamic bool
	// Dimension is a texture's dimension, with every dimension seen at the slot in Dimensions.
	Dimension  Dimension
	Dimensions []Dimension
	// SampleKind is Float, Sint or Uint from the HLSL type, or Depth for the names in BindingOptions.DepthTextures.
	SampleKind   TexelKind
	IsComparison bool
	// StorageFormat is the [[vk::image_format]] of a storage texture.
	StorageFormat string
	// MetalIndex is the Metal argument index in the resource's stage; NoIndex without MSL.
	MetalIndex uint32
	// IsUnbounded, Heap and HeapKinds describe bindless resources. PartiallyBound is true for every unbounded
	// binding and HasVariableCount for the highest binding of its set.
	IsUnbounded      bool
	PartiallyBound   bool
	HasVariableCount bool
	Heap             shader.Heap
	HeapKinds        []shader.ResourceKind
}

// BindingOptions shapes Layout.Bindings.
type BindingOptions struct {
	Adjust
	// DepthTextures names textures whose SampleKind is Depth.
	DepthTextures []string
}

// Bindings describes the layout's bindings by set and binding.
func (l *Layout) Bindings(opt BindingOptions) []BindingDescription {
	var out []BindingDescription
	for _, g := range l.Groups {
		var top uint32
		for _, r := range g.Resources {
			top = max(top, r.Binding)
		}
		for _, r := range g.Resources {
			d := BindingDescription{Set: r.Set, Binding: r.Binding, Name: r.Name, Count: r.Count, Stages: opt.stages(r),
				IsDynamic: opt.dynamic(r), Dimension: r.Dimension, Dimensions: r.Dimensions, SampleKind: r.Texel,
				IsComparison: r.Comparison, StorageFormat: r.StorageFormat, MetalIndex: r.MetalIndex,
				IsUnbounded: r.Unbounded, Heap: r.Heap, HeapKinds: r.HeapKinds}
			switch r.Kind {
			case shader.ConstantBuffer:
				d.Type = BindUniformBuffer
			case shader.ReadOnlyStorageBuffer:
				d.Type = BindReadOnlyStorageBuffer
			case shader.StorageBuffer:
				d.Type = BindStorageBuffer
			case shader.SampledTexture:
				d.Type = BindSampledTexture
			case shader.StorageTexture:
				d.Type = BindStorageTexture
			case shader.Sampler:
				d.Type = BindSampler
			case shader.UniformTexelBuffer:
				d.Type = BindUniformTexelBuffer
			case shader.StorageTexelBuffer:
				d.Type = BindStorageTexelBuffer
			}
			if r.Kind == shader.SampledTexture && contains(opt.DepthTextures, r.Name) {
				d.SampleKind = TexelDepth
			}
			if r.Unbounded {
				d.PartiallyBound = true
				d.HasVariableCount = r.Binding == top
			}
			out = append(out, d)
		}
	}
	return out
}

func contains(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}
