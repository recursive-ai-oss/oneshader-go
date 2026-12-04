// Package shader is the single home of the types the compiler's reflection, the generated code and the
// pipeline layer share: stages, targets, resource kinds, device features, binding slots, vertex attributes
// and the Entry that carries one entry point's compiled blobs. The root package aliases them. A renderer or compute layer accepts the Shader interface, so it does not import the compiler.
//
// The package imports only the standard library and is safe to link into programs that never compile
// shaders.
package shader

import "strconv"

// Stage is the pipeline stage of an entry point.
type Stage uint8

// Pipeline stages.
const (
	Vertex Stage = iota
	Pixel
	Compute
)

// String returns "Vertex", "Pixel" or "Compute".
func (s Stage) String() string {
	switch s {
	case Vertex:
		return "Vertex"
	case Pixel:
		return "Pixel"
	case Compute:
		return "Compute"
	}
	return "Stage(invalid)"
}

// StageSet is a set of stages.
type StageSet uint8

// Stage sets; combine with |.
const (
	StagesVertex  StageSet = 1 << Vertex
	StagesPixel   StageSet = 1 << Pixel
	StagesCompute StageSet = 1 << Compute
)

// Has reports whether the set holds s.
func (ss StageSet) Has(s Stage) bool { return ss&(1<<s) != 0 }

// ResourceKind is the binding class of a resource, which is how a host creates its bind-group layout
// entry.
type ResourceKind uint8

// Resource kinds.
const (
	ConstantBuffer ResourceKind = iota
	SampledTexture
	StorageTexture
	Sampler
	ReadOnlyStorageBuffer
	StorageBuffer
	UniformTexelBuffer
	StorageTexelBuffer
)

var kindNames = [...]string{"ConstantBuffer", "SampledTexture", "StorageTexture", "Sampler",
	"ReadOnlyStorageBuffer", "StorageBuffer", "UniformTexelBuffer", "StorageTexelBuffer"}

// String returns the kind's name.
func (k ResourceKind) String() string {
	if int(k) < len(kindNames) {
		return kindNames[k]
	}
	return "ResourceKind(invalid)"
}

// Target is a code-generation target. Its values index the per-target arrays of this package; a value
// outside 0 to NumTargets-1 is not a target.
type Target uint8

// Targets, in the order Entry stores their blobs.
const (
	SPIRV Target = iota
	MSL
	WGSL
	IR
	DXIL
)

// NumTargets is the number of targets; Entry.Blobs and the Slots of a resource have one place for each.
const NumTargets = 5

var targetNames = [NumTargets]string{"spirv", "msl", "wgsl", "ir", "dxil"}

// Valid reports whether t is one of the targets.
func (t Target) Valid() bool { return t < NumTargets }

// String returns "spirv", "msl", "wgsl", "ir" or "dxil", the spelling ParseTarget reads and the command's
// -targets flag takes.
func (t Target) String() string {
	if t < NumTargets {
		return targetNames[t]
	}
	return "Target(" + strconv.Itoa(int(t)) + ")"
}

// ParseTarget returns the target spelled name: "spirv", "msl", "wgsl", "ir" or "dxil", in lower case. It
// reports false for any other text.
func ParseTarget(name string) (Target, bool) {
	for i, n := range targetNames {
		if n == name {
			return Target(i), true
		}
	}
	return 0, false
}

// Heap says which descriptor heap a bindless resource is read from. On an entry point it is the set of
// heaps the entry reads, the bits of HeapResource and HeapSampler combined.
type Heap uint8

// Descriptor heaps.
const (
	HeapNone     Heap = 0
	HeapResource Heap = 1
	HeapSampler  Heap = 2
)

// Slot is where one target binds a resource or push-constant block. Valid is false when the target was not
// built. The numbers mean what the target's binding model says:
//
//   - SPIRV and IR: Set and Binding are the Vulkan descriptor set and binding.
//   - WGSL: Set is the bind group and Binding the @binding.
//   - MSL: Set is 0 and Binding is the [[buffer(n)]], [[texture(n)]] or [[sampler(n)]] argument index.
//   - DXIL: Set is the register space and Binding the register number a Direct3D 12 root signature
//     addresses.
type Slot struct {
	// Valid reports whether the target has a slot for the resource.
	Valid bool
	// Set is the descriptor set, or WGSL group.
	Set, Binding uint32
}

// Resource is one binding of a shader: a texture, sampler or buffer, or an array of them.
type Resource struct {
	// Name is the resource name.
	Name string
	// Kind is the resource kind.
	Kind ResourceKind
	// Count is the array size: 1 for a single resource, 0 for an unbounded array.
	Count uint32
	// Unbounded reports a bindless array or a descriptor heap.
	Unbounded bool
	// Heap is which descriptor heap the resource is indexed from, if any.
	Heap Heap
	// Stages are the stages that read or write the resource.
	Stages StageSet
	// Slots has the slot of each built target, indexed by Target; Slot reads it with a range check.
	Slots [NumTargets]Slot
	// CounterSlots places the hidden counter of an Append or Consume structured buffer, a second buffer,
	// the same way; no slot is valid for other resources.
	CounterSlots [NumTargets]Slot
	// DXILMore lists, for a descriptor heap or bindless array that DXIL splits by element type, the
	// ranges after the first one, which is Slots[DXIL].
	DXILMore []DXILSlot
}

// Slot returns the slot of target t and whether t was built.
func (r *Resource) Slot(t Target) (Slot, bool) { return slotAt(&r.Slots, t) }

// CounterSlot returns the slot of the counter buffer on target t and whether there is one.
func (r *Resource) CounterSlot(t Target) (Slot, bool) { return slotAt(&r.CounterSlots, t) }

// HasCounter reports an Append or Consume structured buffer, whose counter is a second buffer.
func (r *Resource) HasCounter() bool {
	for _, s := range r.CounterSlots {
		if s.Valid {
			return true
		}
	}
	return false
}

func slotAt(a *[NumTargets]Slot, t Target) (Slot, bool) {
	if t >= NumTargets || !a[t].Valid {
		return Slot{}, false
	}
	return a[t], true
}

// DXILSlot is a register space and register number in a DXIL container.
type DXILSlot struct{ Space, Register uint32 }

// PushBlock says how a push-constant block is delivered.
type PushBlock struct {
	// Name is the push-constant block name.
	Name string
	// Size in bytes; Stages are the stages that read it.
	Size uint32
	// Stages is the stages that use the block.
	Stages StageSet
	// Slots has the slot of each built target that places the block, indexed by Target: MSL the buffer
	// index for setBytes (Set 0), WGSL the uniform binding, DXIL the constant buffer view; SPIRV and IR
	// have none, since Vulkan addresses push constants by offset.
	Slots [NumTargets]Slot
}

// Slot returns the slot of target t and whether t places the block.
func (p *PushBlock) Slot(t Target) (Slot, bool) { return slotAt(&p.Slots, t) }

// VertexFormat names a vertex attribute format, in WebGPU's spelling ("float32x3", "unorm8x4").
type VertexFormat string

// VertexAttribute is one input of a vertex entry point.
type VertexAttribute struct {
	// Location is the shader input location.
	Location uint32
	// Format is the vertex format the shader reads.
	Format VertexFormat
	// Offset is the byte offset within a vertex.
	Offset uint32
}

// Features lists device capabilities an entry point needs.
type Features uint32

// Device features; the values are the bits reflection writes.
const (
	FeatureFloat16 Features = 1 << iota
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

// Entry is one compiled entry point. Generated code declares one per entry point as a package-level
// variable; its methods make it a Shader.
type Entry struct {
	// Name is the entry point's name in the HLSL source.
	Name string
	// Stage is the entry point's pipeline stage.
	Stage Stage
	// Blobs are indexed by Target; a nil blob means the target was not built.
	Blobs [NumTargets][]byte
	// MSLFunction and WGSLFunction are the names of the entry function in the MSL and WGSL modules.
	MSLFunction, WGSLFunction string
	// MSLVertexBufferIndex is the Metal buffer index vertex attributes start from.
	MSLVertexBufferIndex uint32
	// Workgroup is the compute workgroup size; zero for other stages.
	Workgroup [3]uint32
	// VertexStride is the byte size of one vertex for a vertex entry.
	VertexStride uint32
	// Attributes is the vertex inputs of a vertex entry, by location.
	Attributes []VertexAttribute
	// Used lists the indices of the resources the entry point uses.
	Used []Resource
	// Push reports whether the entry point uses the push-constant block.
	Push *PushBlock
	// Features is the device features the entry point needs.
	Features Features
	// Subgroups is the subgroup operations the entry point uses.
	Subgroups SubgroupOps
	// SpecConstantIDs are the specialization constant ids the entry point reads.
	SpecConstantIDs []uint32
}

// Shader is what a compute or rendering layer takes to build a pipeline stage: the entry point's name and
// stage, the code for a target, and the interface to check against the pipeline.
type Shader interface {
	// EntryName is the entry point's name in the HLSL source.
	EntryName() string
	// ShaderStage is the stage the entry point runs in.
	ShaderStage() Stage
	// Code returns the compiled module for the target, or nil when the target was not built.
	Code(Target) []byte
	// FunctionName is the entry function's name inside the target's module (the HLSL name for SPIR-V).
	FunctionName(Target) string
	// WorkgroupSize is the compute workgroup size, zero for other stages.
	WorkgroupSize() [3]uint32
	// Resources are the resources the entry point uses, with their slots.
	Resources() []Resource
	// PushConstants is the push-constant block the entry point reads, or nil.
	PushConstants() *PushBlock
	// VertexLayout returns the vertex stride and attributes; the stride is 0 for other stages.
	VertexLayout() (stride uint32, attributes []VertexAttribute)
	// RequiredFeatures are the device features the module needs.
	RequiredFeatures() Features
	// SubgroupOperations are the subgroup operation classes the module uses.
	SubgroupOperations() SubgroupOps
}

var _ Shader = (*Entry)(nil)

// EntryName implements Shader.
func (e *Entry) EntryName() string { return e.Name }

// ShaderStage implements Shader.
func (e *Entry) ShaderStage() Stage { return e.Stage }

// Code implements Shader.
func (e *Entry) Code(t Target) []byte {
	if t >= NumTargets {
		return nil
	}
	return e.Blobs[t]
}

// FunctionName implements Shader.
func (e *Entry) FunctionName(t Target) string {
	switch t {
	case MSL:
		return e.MSLFunction
	case WGSL:
		return e.WGSLFunction
	}
	return e.Name
}

// WorkgroupSize implements Shader.
func (e *Entry) WorkgroupSize() [3]uint32 { return e.Workgroup }

// Resources implements Shader.
func (e *Entry) Resources() []Resource { return e.Used }

// PushConstants implements Shader.
func (e *Entry) PushConstants() *PushBlock { return e.Push }

// VertexLayout implements Shader.
func (e *Entry) VertexLayout() (uint32, []VertexAttribute) { return e.VertexStride, e.Attributes }

// RequiredFeatures implements Shader.
func (e *Entry) RequiredFeatures() Features { return e.Features }

// SubgroupOperations implements Shader.
func (e *Entry) SubgroupOperations() SubgroupOps { return e.Subgroups }
