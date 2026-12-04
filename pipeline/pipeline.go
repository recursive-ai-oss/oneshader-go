// Package pipeline turns the entry points of a compiled shader into what a renderer creates: descriptor set
// layouts and push-constant ranges for Vulkan, per-stage argument indices for Metal, bind group layouts for
// WebGPU, and vertex input for all three. It is plain data with no graphics API behind it.
//
// An EntryLayout describes one entry point. Layout merges the entry points that run together in one pipeline,
// or (NewUnion) any number of entry points that share one layout, and converts the result with Vulkan, Metal,
// WebGPU and Bindings. Conflicts come back as *Error values, never as panics.
//
// The numbers the layouts carry for a graphics API (descriptor types, stage and binding flags, vertex format
// numbers) are the API's own, copied from its registry or header; a test pins every one of them. The string
// enums of the WebGPU layouts (BufferType, SampleType, SamplerType, StorageAccess, ViewDimension) are
// WebGPU's own spellings, so a layout goes into a bind group layout descriptor unchanged.
//
// Entry layouts come from a compiler's reflection (oneshader.Reflection.EntryLayout) or from the code that
// the oneshader command generates, so a program that only loads compiled shaders never imports the compiler.
// The package imports only the standard library and package shader.
package pipeline

import (
	"fmt"

	"recursiveai.org/go/oneshader/shader"
)

// NoIndex is the Metal index of a resource when the shader was not compiled for Metal.
const NoIndex = ^uint32(0)

// ErrorKind says what went wrong in an Error. A kind is also an error, so errors.Is(err, pipeline.ResourceConflict) works.
type ErrorKind uint8

// Error kinds.
const (
	// NoEntryPoints: a layout was asked for with no entry points.
	NoEntryPoints ErrorKind = iota + 1
	// UnknownEntryPoint: the reflection has no entry point of that name.
	UnknownEntryPoint
	// DuplicateStage: two entry points of one stage in a layout that holds one per stage (use NewUnion for several).
	DuplicateStage
	// ResourceConflict: two entry points disagree about a binding slot, or two resources take one Metal index.
	ResourceConflict
	// PushConstantConflict: push-constant blocks that cannot share a range.
	PushConstantConflict
	// MissingTarget: the conversion needs a target the shader was not compiled for.
	MissingTarget
	// Unsupported: the target API cannot express the shader's resource.
	Unsupported
	// InvalidVertexInput: a vertex override or stream split does not fit the shader's input.
	InvalidVertexInput
	// IncompleteReflection: the reflection lacks something an entry layout needs.
	IncompleteReflection
)

var kindNames = [...]string{"", "NoEntryPoints", "UnknownEntryPoint", "DuplicateStage", "ResourceConflict",
	"PushConstantConflict", "MissingTarget", "Unsupported", "InvalidVertexInput", "IncompleteReflection"}

// String returns the kind's name.
func (k ErrorKind) String() string {
	if int(k) < len(kindNames) {
		return kindNames[k]
	}
	return fmt.Sprintf("ErrorKind(%d)", uint8(k))
}

// Error makes a kind usable as a sentinel for errors.Is.
func (k ErrorKind) Error() string { return "pipeline: " + k.String() }

// Error is a layout failure with a message that says what to change. Match one with errors.As, and a kind with errors.Is.
type Error struct {
	Kind    ErrorKind
	Message string
}

// Error returns the message.
func (e *Error) Error() string { return e.Message }

// Unwrap returns the kind, so errors.Is matches the sentinel kinds.
func (e *Error) Unwrap() error { return e.Kind }

func errf(k ErrorKind, format string, a ...any) *Error {
	return &Error{Kind: k, Message: fmt.Sprintf(format, a...)}
}

// Slot is a Vulkan descriptor slot, which WebGPU shares (group = Set). The compiler's reflection has a Slot
// that names its target (oneshader.Slot), and package shader one per target for generated code
// (shader.Slot); this one is the Vulkan slot alone, which is what a layout is keyed by.
type Slot struct{ Set, Binding uint32 }

// Dimension is the dimension of a texture resource.
type Dimension uint8

// Texture dimensions.
const (
	DimNone Dimension = iota
	Dim1D
	Dim1DArray
	Dim2D
	Dim2DArray
	Dim2DMultisampled
	Dim2DMultisampledArray
	Dim3D
	DimCube
	DimCubeArray
)

var dimNames = [...]string{"None", "D1", "D1Array", "D2", "D2Array", "D2Multisampled", "D2MultisampledArray", "D3", "Cube", "CubeArray"}

// String returns the name the kit and C# use: "D2", "Cube", "D2MultisampledArray".
func (d Dimension) String() string {
	if int(d) < len(dimNames) {
		return dimNames[d]
	}
	return fmt.Sprintf("Dimension(%d)", uint8(d))
}

// TexelKind is the kind of value a texture or texel buffer returns.
type TexelKind uint8

// Texel kinds. Depth is never inferred from HLSL; options name the depth textures.
const (
	TexelNone TexelKind = iota
	TexelFloat
	TexelSint
	TexelUint
	TexelDepth
)

// String returns "Float", "Sint", "Uint" or "Depth".
func (t TexelKind) String() string {
	switch t {
	case TexelFloat:
		return "Float"
	case TexelSint:
		return "Sint"
	case TexelUint:
		return "Uint"
	case TexelDepth:
		return "Depth"
	}
	return "None"
}

// Resource is one binding of an entry point or of a merged layout. It is the resource as a layout needs it:
// flattened to the Vulkan slot, with the texture dimension and texel kind that bind group layouts ask for.
// Package shader has a Resource too (what generated code lists, with a slot for every target) and the
// compiler's reflection another (with the HLSL type and the buffer's byte layout); EntryLayout builds this
// one from either.
type Resource struct {
	Name string
	Kind shader.ResourceKind
	// Set and Binding are the Vulkan slot.
	Set, Binding uint32
	// Count is the array size; 0 with Unbounded for a bindless array or a descriptor heap.
	Count     uint32
	Unbounded bool
	Heap      shader.Heap
	HeapKinds []shader.ResourceKind
	// Stages are the stages that use the resource. In an EntryLayout they are the entry point's own stage.
	Stages shader.StageSet
	// Dimension is a texture's dimension. When a union ignored a disagreement, Dimension is the first one seen
	// and Dimensions lists them all.
	Dimension  Dimension
	Dimensions []Dimension
	// Texel is the value kind of a texture or texel buffer; Comparison marks a comparison sampler.
	Texel      TexelKind
	Comparison bool
	// StorageFormat is the [[vk::image_format]] of a storage texture, "" when none was given.
	StorageFormat string
	// DynamicOffset asks for a dynamic-offset descriptor on a constant or storage buffer.
	DynamicOffset bool
	// MergedAccess reports a storage buffer that a union made read-write out of read-only and read-write uses.
	MergedAccess bool
	// MetalIndex is the [[buffer(n)]], [[texture(n)]] or [[sampler(n)]] index; NoIndex without MSL.
	MetalIndex uint32
}

// PushMember is one leaf of a push-constant block's type: where it is, how big, and its type spelled so that
// two leaves with equal Type strings are the same type.
type PushMember struct {
	Offset, Size uint32
	Type         string
}

// PushBlock is a push-constant block of an entry point, as the layouts need it: its size and the leaves of
// its type, so that blocks of several entry points can be checked for sharing one range. Package shader has
// a PushBlock for generated code that says where each target delivers the block, and the compiler's
// reflection has the full layout.
type PushBlock struct {
	Name   string
	Size   uint32
	Stages shader.StageSet
	// MetalIndex is the buffer index for setBytes; NoIndex without MSL.
	MetalIndex uint32
	// WGSLGroup and WGSLBinding are where the WebGPU uniform buffer is bound; HasWGSL is false without WGSL.
	HasWGSL                bool
	WGSLGroup, WGSLBinding uint32
	// Members describe the block's type, which lets a union merge blocks of different structs. A layout made
	// by hand has none, and then only blocks of equal name and size can share a range.
	Members []PushMember
}

// SpecType is the type of a specialization constant.
type SpecType uint8

// Specialization constant types.
const (
	SpecBool SpecType = iota
	SpecInt
	SpecUint
	SpecFloat
)

// String returns "Bool", "Int", "Uint" or "Float".
func (t SpecType) String() string {
	switch t {
	case SpecBool:
		return "Bool"
	case SpecInt:
		return "Int"
	case SpecUint:
		return "Uint"
	}
	return "Float"
}

// SpecConstant is a specialization constant an entry point reads, with what a pipeline needs to give it a
// value. The compiler's reflection lists the same constants with their slot on every target.
type SpecConstant struct {
	Name string
	ID   uint32
	Type SpecType
	// Default is the value as 32 bits (a bool is 0 or 1).
	Default uint32
	// MetalIndex is the function-constant index; NoIndex without MSL.
	MetalIndex uint32
}

// EntryLayout is the interface of one entry point.
type EntryLayout struct {
	Name      string
	Stage     shader.Stage
	Resources []Resource
	// Push is the push-constant block the entry point reads, or nil.
	Push *PushBlock
	// Vertex is the input of a vertex entry point, nil for other stages.
	Vertex    *VertexLayout
	Workgroup [3]uint32
	Subgroups shader.SubgroupOps
	Features  shader.Features
	Spec      []SpecConstant
}

// Group is the resources of one descriptor set (WebGPU: bind group).
type Group struct {
	Set       uint32
	Resources []Resource
}

// Layout is the merge of the entry points of one pipeline, or of several that share a layout.
type Layout struct {
	// Entries are the merged entry points in the order given.
	Entries []*EntryLayout
	// Groups are the sets in use, by increasing Set; resources by increasing binding.
	Groups []Group
	// Push are the push-constant ranges, usually one.
	Push      []PushBlock
	Features  shader.Features
	Subgroups shader.SubgroupOps
}

// EntryFor returns the first entry point of the stage, or nil.
func (l *Layout) EntryFor(s shader.Stage) *EntryLayout {
	for _, e := range l.Entries {
		if e.Stage == s {
			return e
		}
	}
	return nil
}

// UnionOptions allows differences that one Vulkan descriptor covers. Both are off by default.
type UnionOptions struct {
	// IgnoreTextureDimension lets a 2D and a cube texture share a slot (WebGPU needs one picked).
	IgnoreTextureDimension bool
	// MergeStorageAccess merges read-only and read-write storage buffers of a slot into a read-write one.
	MergeStorageAccess bool
}

func stageName(s shader.Stage) string { return s.String() }
