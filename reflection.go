package oneshader

import "recursiveai.org/go/oneshader/layout"

// Stage is a pipeline stage of an entry point.
type Stage uint8

// Pipeline stages, in the numbering reflection uses.
const (
	StageVertex Stage = iota
	StagePixel
	StageCompute
)

// String returns "Vertex", "Pixel" or "Compute".
func (s Stage) String() string {
	switch s {
	case StageVertex:
		return "Vertex"
	case StagePixel:
		return "Pixel"
	case StageCompute:
		return "Compute"
	}
	return "Stage(invalid)"
}

// StageSet is a set of stages, as the bits of Stage.
type StageSet uint8

// Stage sets.
const (
	StagesVertex  StageSet = 1 << StageVertex
	StagesPixel   StageSet = 1 << StagePixel
	StagesCompute StageSet = 1 << StageCompute
)

// Has reports whether the set holds s.
func (ss StageSet) Has(s Stage) bool { return ss&(1<<s) != 0 }

// ResourceKind is the binding class of a resource, which is how a host creates its bind-group layout entry.
type ResourceKind uint8

// Resource kinds.
const (
	KindConstantBuffer ResourceKind = iota
	KindSampledTexture
	KindStorageTexture
	KindSampler
	KindReadOnlyStorageBuffer
	KindStorageBuffer
	KindUniformTexelBuffer
	KindStorageTexelBuffer
)

var resourceKindNames = [...]string{"ConstantBuffer", "SampledTexture", "StorageTexture", "Sampler",
	"ReadOnlyStorageBuffer", "StorageBuffer", "UniformTexelBuffer", "StorageTexelBuffer"}

// String returns the kind's name.
func (k ResourceKind) String() string {
	if int(k) < len(resourceKindNames) {
		return resourceKindNames[k]
	}
	return "ResourceKind(invalid)"
}

// DescriptorHeaps says which descriptor heaps ResourceDescriptorHeap and SamplerDescriptorHeap an entry reads.
type DescriptorHeaps uint8

// Descriptor heaps.
const (
	HeapNone     DescriptorHeaps = 0
	HeapResource DescriptorHeaps = 1
	HeapSampler  DescriptorHeaps = 2
)

// DeviceFeatures lists device capabilities a compiled entry point needs.
type DeviceFeatures uint32

// Device features; the values are the bits reflection writes.
const (
	FeatureFloat16 DeviceFeatures = 1 << iota
	FeatureInt16
	FeatureFloat64
	FeatureInt64
	FeatureStorageBuffer16
	FeatureUniformBuffer16
	FeaturePushConstant16
	FeatureInputOutput16
	FeatureInt64Atomics
	FeatureRuntimeDescriptorArray
	FeatureNonUniformIndexing
	FeatureMutableDescriptorType
	FeatureCooperativeMatrix
	FeatureVulkanMemoryModel
	FeatureBFloat16
	FeatureBFloat16CooperativeMatrix
	FeatureIntegerDotProduct
	FeatureFullSubgroups
)

// SubgroupOps lists the classes of subgroup operations an entry point uses.
type SubgroupOps uint8

// Subgroup operation classes.
const (
	SubgroupBasic SubgroupOps = 1 << iota
	SubgroupVote
	SubgroupArithmetic
	SubgroupBallot
	SubgroupShuffle
	_
	_
	SubgroupQuad
)

// BuiltIn names a stage built-in variable.
type BuiltIn uint8

// Built-ins, in the numbering reflection uses.
const (
	BuiltInNone BuiltIn = iota
	BuiltInPosition
	BuiltInFragCoord
	BuiltInVertexIndex
	BuiltInInstanceIndex
	BuiltInFrontFacing
	BuiltInFragDepth
	BuiltInSampleIndex
	BuiltInSampleMask
	BuiltInPrimitiveIndex
	BuiltInLayer
	BuiltInViewportIndex
	BuiltInClipDistance
	BuiltInCullDistance
	BuiltInGlobalInvocationID
	BuiltInLocalInvocationID
	BuiltInWorkgroupID
	BuiltInLocalInvocationIndex
	BuiltInSubgroupLocalInvocationID
	BuiltInSubgroupSize
)

// Interpolation is how a stage variable is interpolated.
type Interpolation = layout.Interpolation

// Slot is where a target binds a resource, push-constant block or specialization constant. For SPIR-V Set and
// Binding are the Vulkan descriptor set and binding; each other target documents its own use of the two numbers
// (MSL: Set 0 and Binding the argument index; WGSL: group and binding).
type Slot struct {
	Target  Target
	Set     uint32
	Binding uint32
}

// TypeKind is the shape of a ReflectedType.
type TypeKind uint8

// Type kinds.
const (
	TypeScalar TypeKind = iota
	TypeVector
	TypeMatrix
	TypeArray
	TypeStruct
)

// ReflectedMember is a struct member at a byte offset.
type ReflectedMember struct {
	Name   string
	Offset uint32
	Type   *ReflectedType
}

// ReflectedType is a buffer type with its byte layout, equal on every target.
type ReflectedType struct {
	Kind         TypeKind
	Scalar       layout.ScalarKind // Scalar, Vector, Matrix: the element type
	Rows, Cols   uint32            // Vector: Rows is the component count; Matrix: HLSL rows and columns
	Name         string            // Struct
	Size         uint32
	Alignment    uint32
	ArrayLength  uint32 // Array; 0 for a runtime-sized array
	ArrayStride  uint32
	MatrixStride uint32
	Packing      layout.MatrixPacking
	Element      *ReflectedType // Array
	Members      []ReflectedMember
}

// Resource is a texture, sampler or buffer binding.
type Resource struct {
	Name     string
	Kind     ResourceKind
	HLSLType string // the declared HLSL type, e.g. "Texture2D<float4>"
	Count    uint32 // array size; 0 for an unbounded array
	Stages   StageSet
	// Slots has one slot per selected target. The Dxil slot holds the register space (Set) and register (Binding) of
	// the resource in the DXIL container. A descriptor heap that DXIL splits by element type has one Dxil slot per
	// range, each in its own register space.
	Slots []Slot
	// CounterSlots are where the hidden counter of an Append/ConsumeStructuredBuffer binds.
	CounterSlots []Slot
	ImageFormat  string
	Heap         DescriptorHeaps
	HeapKinds    []ResourceKind // for a heap: the kinds it was indexed as
	Layout       *ReflectedType // buffer element or constant-buffer block; nil for textures and samplers
}

// PushConstant is the push-constant block of the shader.
type PushConstant struct {
	Name   string
	Stages StageSet
	Slots  []Slot
	Layout *ReflectedType
}

// SpecSlot is where a target takes a specialization constant.
type SpecSlot struct {
	Target Target
	Index  uint32
	Name   string
}

// SpecConstant is a specialization constant ([[vk::constant_id]]).
type SpecConstant struct {
	Name        string
	ID          uint32
	Scalar      layout.ScalarKind
	DefaultBits uint32
	Slots       []SpecSlot
}

// StageVariable is an entry point's input or output.
type StageVariable struct {
	Name          string
	Semantic      string
	SemanticIndex uint32
	Location      int // -1 when the variable has none (a built-in)
	BuiltIn       BuiltIn
	Scalar        layout.ScalarKind
	Components    uint32
	Format        string // a vertex input's vertex format name ("float32x3"), "" otherwise
	Offset        uint32 // a vertex input's byte offset in its vertex
	Interpolation Interpolation
}

// EntryPoint is one shader entry point.
type EntryPoint struct {
	Name               string
	Stage              Stage
	WorkgroupSize      [3]uint32
	VertexStride       uint32
	Inputs, Outputs    []StageVariable
	UsedResources      []string // names of the resources it reads or writes, in declaration order
	PushConstant       string   // name of the push-constant block it uses, "" when none
	UsedSpecConstants  []string
	RequiredFeatures   DeviceFeatures
	SubgroupOperations SubgroupOps
	DescriptorHeaps    DescriptorHeaps
}

// Reflection describes a compiled shader's interface. Every list is in source order; Targets is in the order the
// compile selected them.
type Reflection struct {
	SourceName    string
	Targets       []Target
	Resources     []Resource
	PushConstants []PushConstant
	SpecConstants []SpecConstant
	EntryPoints   []EntryPoint
}

// UsesSubgroups reports whether the entry point uses any subgroup (wave) operation.
func (e *EntryPoint) UsesSubgroups() bool { return e.SubgroupOperations != 0 }

// UsesSubgroups reports whether any entry point uses a subgroup (wave) operation.
func (r *Reflection) UsesSubgroups() bool {
	for i := range r.EntryPoints {
		if r.EntryPoints[i].UsesSubgroups() {
			return true
		}
	}
	return false
}

// ReflectedTypeFromLayout describes l, a layout computed with layout.Compute, the way reflection describes a
// buffer's element type: kind, size, alignment, member offsets, array and matrix strides. enable16 must match
// the layout.Options the layout was computed with; it says whether half-precision types are 16 bits wide.
func ReflectedTypeFromLayout(l *layout.Layout, enable16 bool) *ReflectedType {
	return reflectType(l, enable16)
}
