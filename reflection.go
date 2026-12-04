package oneshader

import (
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/shader"
)

// Stage is a pipeline stage of an entry point; see [shader.Stage]. The zero Stage is StageVertex, a valid
// stage: leave no Stage field unset by accident.
type Stage = shader.Stage

// Pipeline stages, in the numbering reflection uses.
const (
	StageVertex  = shader.Vertex
	StagePixel   = shader.Pixel
	StageCompute = shader.Compute
)

// StageSet is a set of stages; see [shader.StageSet].
type StageSet = shader.StageSet

// Stage sets.
const (
	StagesVertex  = shader.StagesVertex
	StagesPixel   = shader.StagesPixel
	StagesCompute = shader.StagesCompute
)

// ResourceKind is the binding class of a resource, which is how a host creates its bind-group layout entry;
// see [shader.ResourceKind].
type ResourceKind = shader.ResourceKind

// Resource kinds.
const (
	KindConstantBuffer        = shader.ConstantBuffer
	KindSampledTexture        = shader.SampledTexture
	KindStorageTexture        = shader.StorageTexture
	KindSampler               = shader.Sampler
	KindReadOnlyStorageBuffer = shader.ReadOnlyStorageBuffer
	KindStorageBuffer         = shader.StorageBuffer
	KindUniformTexelBuffer    = shader.UniformTexelBuffer
	KindStorageTexelBuffer    = shader.StorageTexelBuffer
)

// Heap says which descriptor heaps ResourceDescriptorHeap and SamplerDescriptorHeap an entry reads, or which
// one a bindless resource comes from; see [shader.Heap].
type Heap = shader.Heap

// Descriptor heaps.
const (
	HeapNone     = shader.HeapNone
	HeapResource = shader.HeapResource
	HeapSampler  = shader.HeapSampler
)

// Features lists device capabilities a compiled entry point needs; see [shader.Features].
type Features = shader.Features

// Device features; the values are the bits reflection writes.
const (
	FeatureFloat16                   = shader.FeatureFloat16
	FeatureInt16                     = shader.FeatureInt16
	FeatureFloat64                   = shader.FeatureFloat64
	FeatureInt64                     = shader.FeatureInt64
	FeatureStorageBuffer16           = shader.FeatureStorageBuffer16
	FeatureUniformBuffer16           = shader.FeatureUniformBuffer16
	FeaturePushConstant16            = shader.FeaturePushConstant16
	FeatureInputOutput16             = shader.FeatureInputOutput16
	FeatureInt64Atomics              = shader.FeatureInt64Atomics
	FeatureRuntimeDescriptorArray    = shader.FeatureRuntimeDescriptorArray
	FeatureNonUniformIndexing        = shader.FeatureNonUniformIndexing
	FeatureMutableDescriptorType     = shader.FeatureMutableDescriptorType
	FeatureCooperativeMatrix         = shader.FeatureCooperativeMatrix
	FeatureVulkanMemoryModel         = shader.FeatureVulkanMemoryModel
	FeatureBFloat16                  = shader.FeatureBFloat16
	FeatureBFloat16CooperativeMatrix = shader.FeatureBFloat16CooperativeMatrix
	FeatureIntegerDotProduct         = shader.FeatureIntegerDotProduct
	FeatureFullSubgroups             = shader.FeatureFullSubgroups
)

// SubgroupOps lists the classes of subgroup operations an entry point uses; see [shader.SubgroupOps].
type SubgroupOps = shader.SubgroupOps

// Subgroup operation classes.
const (
	SubgroupBasic      = shader.SubgroupBasic
	SubgroupVote       = shader.SubgroupVote
	SubgroupArithmetic = shader.SubgroupArithmetic
	SubgroupBallot     = shader.SubgroupBallot
	SubgroupShuffle    = shader.SubgroupShuffle
	SubgroupQuad       = shader.SubgroupQuad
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
	// Target is the target the slot is for.
	Target Target
	// Set is the descriptor set, or WGSL group.
	Set uint32
	// Binding is the binding number or index.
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
	// Name is the member name.
	Name string
	// Offset is the byte offset from the start of the struct.
	Offset uint32
	// Type is the member's type.
	Type *ReflectedType
}

// ReflectedType is a buffer type with its byte layout, equal on every target.
type ReflectedType struct {
	// Kind is the shape of the type.
	Kind       TypeKind
	Scalar     layout.ScalarKind // Scalar, Vector, Matrix: the element type
	Components uint32            // Vector: the component count
	Rows, Cols uint32            // Matrix: HLSL rows and columns
	Name       string            // Struct
	// Size is the size in bytes.
	Size uint32
	// Alignment is the alignment in bytes.
	Alignment   uint32
	ArrayLength uint32 // Array; 0 for a runtime-sized array
	// ArrayStride: Array: the byte distance between elements.
	ArrayStride uint32
	// MatrixStride: Matrix: the byte distance between rows or columns, as Packing says.
	MatrixStride uint32
	// ElementBytes: Matrix: the bytes one element takes when that is not 4 (2 for 16-bit types, 8 for 64-bit
	// types); 0 means 4.
	ElementBytes uint32
	// Packing: Matrix: how the matrix is stored.
	Packing layout.MatrixPacking
	Element *ReflectedType // Array
	// Members: Struct: the members in declaration order.
	Members []ReflectedMember
}

// Resource is a texture, sampler or buffer binding.
type Resource struct {
	// Name is the resource name.
	Name string
	// Kind is the resource kind.
	Kind     ResourceKind
	HLSLType string // the declared HLSL type, e.g. "Texture2D<float4>"
	Count    uint32 // array size; 0 for an unbounded array
	// Stages is the stages that use the resource.
	Stages StageSet
	// Slots has one slot per selected target. The Dxil slot holds the register space (Set) and register (Binding) of
	// the resource in the DXIL container. A descriptor heap that DXIL splits by element type has one Dxil slot per
	// range, each in its own register space.
	Slots []Slot
	// CounterSlots are where the hidden counter of an Append/ConsumeStructuredBuffer binds.
	CounterSlots []Slot
	// ImageFormat is the declared storage-image format, "" when none.
	ImageFormat string
	// Heap is which descriptor heap the resource is indexed from, if any.
	Heap      Heap
	HeapKinds []ResourceKind // for a heap: the kinds it was indexed as
	Layout    *ReflectedType // buffer element or constant-buffer block; nil for textures and samplers
}

// Slot returns the first of the resource's slots for target t. A descriptor heap that DXIL splits by element
// type has several Dxil slots; range over Slots to see them all. ok is false when the compile did not
// select t.
func (r *Resource) Slot(t Target) (s Slot, ok bool) { return findSlot(r.Slots, t) }

func findSlot(slots []Slot, t Target) (Slot, bool) {
	for _, s := range slots {
		if s.Target == t {
			return s, true
		}
	}
	return Slot{}, false
}

// PushConstant is the push-constant block of the shader.
type PushConstant struct {
	// Name is the block name.
	Name string
	// Stages is the stages that use the block.
	Stages StageSet
	// Slots says where each selected target binds the block.
	Slots []Slot
	// Layout is the block's byte layout.
	Layout *ReflectedType
}

// SpecSlot is where a target takes a specialization constant.
type SpecSlot struct {
	// Target is the target the slot is for.
	Target Target
	// Index is the constant id or index the target uses.
	Index uint32
	// Name is the name the target gives the constant.
	Name string
}

// SpecConstant is a specialization constant ([[vk::constant_id]]).
type SpecConstant struct {
	// Name is the constant name.
	Name string
	// ID is the [[vk::constant_id]] value.
	ID uint32
	// Scalar is the scalar type.
	Scalar layout.ScalarKind
	// DefaultBits is the default value as 32 bits.
	DefaultBits uint32
	// Slots says where each selected target takes the constant.
	Slots []SpecSlot
}

// StageVariable is an entry point's input or output.
type StageVariable struct {
	// Name is the variable name.
	Name string
	// Semantic is the semantic without its index, upper case.
	Semantic string
	// SemanticIndex is the number at the end of the semantic, 0 when none.
	SemanticIndex uint32
	Location      int // -1 when the variable has none (a built-in)
	// BuiltIn is the built-in the variable is, if any.
	BuiltIn BuiltIn
	// Scalar is the component type.
	Scalar layout.ScalarKind
	// Components is the component count.
	Components    uint32
	Format        shader.VertexFormat // a vertex input's vertex format name ("float32x3"), "" otherwise
	Offset        uint32              // a vertex input's byte offset in its vertex
	Interpolation Interpolation
}

// EntryPoint is one shader entry point.
type EntryPoint struct {
	// Name is the function name.
	Name string
	// Stage is the pipeline stage.
	Stage Stage
	// WorkgroupSize is the compute workgroup size; zero for other stages.
	WorkgroupSize [3]uint32
	// VertexStride is the byte size of one vertex for a vertex entry.
	VertexStride uint32
	// Outputs is the stage outputs in declaration order.
	Inputs, Outputs []StageVariable
	UsedResources   []string // names of the resources it reads or writes, in declaration order
	PushConstant    string   // name of the push-constant block it uses, "" when none
	// UsedSpecConstants lists the names of the specialization constants it reads.
	UsedSpecConstants []string
	// RequiredFeatures is the device features it needs.
	RequiredFeatures Features
	// SubgroupOperations is the subgroup operations it uses.
	SubgroupOperations SubgroupOps
	// DescriptorHeaps is the descriptor heaps it indexes.
	DescriptorHeaps Heap
}

// Reflection describes a compiled shader's interface. Every list is in source order; Targets is in the order the
// compile selected them.
type Reflection struct {
	// SourceName is the name the compile was given.
	SourceName string
	// Targets is the targets the compile selected.
	Targets []Target
	// Resources lists every texture, sampler and buffer binding.
	Resources []Resource
	// PushConstants is the push-constant blocks.
	PushConstants []PushConstant
	// SpecConstants is the specialization constants.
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
// buffer's element type: kind, size, alignment, member offsets, array and matrix strides. Whether
// half-precision types are 16 bits wide is the layout's own Enable16BitTypes.
func ReflectedTypeFromLayout(l *layout.Layout) *ReflectedType {
	return reflectType(l, l.Enable16BitTypes)
}
