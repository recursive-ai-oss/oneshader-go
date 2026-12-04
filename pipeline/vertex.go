package pipeline

import (
	"slices"

	"recursiveai.org/go/oneshader/shader"
)

// VertexAttribute is one vertex input.
type VertexAttribute struct {
	Location uint32
	Format   shader.VertexFormat
	Offset   uint32
}

// VertexLayout is the input of a vertex entry point: attributes packed into one vertex of Stride bytes.
type VertexLayout struct {
	Stride     uint32
	Attributes []VertexAttribute
}

// VertexOverrides adapts a layout to a vertex buffer the engine already stores. A zero field keeps the
// shader's value.
type VertexOverrides struct {
	// Stride replaces the vertex stride when non-zero.
	Stride uint32
	// Attributes are keyed by location.
	Attributes map[uint32]AttributeOverride
}

// AttributeOverride replaces an attribute's format and offset. A format of the same class as the shader's
// input is allowed (float, unorm, snorm and half formats for float inputs, uint formats for uint, sint for
// sint) and may have another component count: Vulkan, Metal and WebGPU all drop or fill components.
type AttributeOverride struct {
	Format shader.VertexFormat
	// Offset replaces the byte offset when non-nil.
	Offset *uint32
}

func (v *VertexLayout) clone() *VertexLayout {
	return &VertexLayout{Stride: v.Stride, Attributes: slices.Clone(v.Attributes)}
}

func checkAttribute(a VertexAttribute, orig shader.VertexFormat, stride uint32, what string) error {
	size, ok := shader.FormatSize(a.Format)
	if !ok {
		return errf(InvalidVertexInput, "pipeline: location %d: unknown vertex format %q", a.Location, string(a.Format))
	}
	if formatClass(a.Format) != formatClass(orig) {
		return errf(InvalidVertexInput, "pipeline: location %d is a %s input; format %s has another class (floats take float, unorm, snorm and half formats, uint inputs uint formats, int inputs sint formats)",
			a.Location, orig, a.Format)
	}
	if al := min(4, size); a.Offset%al != 0 {
		return errf(InvalidVertexInput, "pipeline: location %d: offset %d is not a multiple of %d, the alignment of %s", a.Location, a.Offset, al, a.Format)
	}
	if uint64(a.Offset)+uint64(size) > uint64(stride) {
		return errf(InvalidVertexInput, "pipeline: location %d: %s at offset %d ends at byte %d, past the %s of %d; raise the stride or move the attribute",
			a.Location, a.Format, a.Offset, uint64(a.Offset)+uint64(size), what, stride)
	}
	return nil
}

// WithOverrides returns the layout with the overrides applied, or InvalidVertexInput when an attribute
// would lie outside the stride, break its alignment (a multiple of min(4, format size)), change class, or
// name a location the shader does not read.
func (v *VertexLayout) WithOverrides(o VertexOverrides) (*VertexLayout, error) {
	out := v.clone()
	if o.Stride != 0 {
		out.Stride = o.Stride
	}
	for loc := range o.Attributes {
		if !slices.ContainsFunc(out.Attributes, func(a VertexAttribute) bool { return a.Location == loc }) {
			return nil, errf(InvalidVertexInput, "pipeline: the vertex shader reads no input at location %d", loc)
		}
	}
	for i, a := range out.Attributes {
		orig := a.Format
		if ov, ok := o.Attributes[a.Location]; ok {
			if ov.Format != "" {
				a.Format = ov.Format
			}
			if ov.Offset != nil {
				a.Offset = *ov.Offset
			}
		}
		if err := checkAttribute(a, orig, out.Stride, "stride"); err != nil {
			return nil, err
		}
		out.Attributes[i] = a
	}
	return out, nil
}

// WithVertexOverrides returns a copy of the entry layout whose vertex input has the overrides applied; use it
// in New or NewUnion.
func (e *EntryLayout) WithVertexOverrides(o VertexOverrides) (*EntryLayout, error) {
	if e.Vertex == nil {
		return nil, errf(InvalidVertexInput, "pipeline: entry point '%s' has no vertex input", e.Name)
	}
	v, err := e.Vertex.WithOverrides(o)
	if err != nil {
		return nil, err
	}
	c := *e
	c.Vertex = v
	return &c, nil
}

// VulkanVertexBinding is a VkVertexInputBindingDescription; InputRate 0 is per vertex, 1 per instance.
type VulkanVertexBinding struct{ Binding, Stride, InputRate uint32 }

// VulkanVertexAttribute is a VkVertexInputAttributeDescription.
type VulkanVertexAttribute struct{ Location, Binding, Format, Offset uint32 }

// VulkanVertexInput is the contents of a VkPipelineVertexInputStateCreateInfo.
type VulkanVertexInput struct {
	Bindings   []VulkanVertexBinding
	Attributes []VulkanVertexAttribute
}

// MetalVertexAttribute is an MTLVertexAttributeDescriptor.
type MetalVertexAttribute struct{ AttributeIndex, BufferIndex, Format, Offset uint32 }

// MTLVertexStepFunction values.
const (
	MetalStepPerVertex   uint32 = 1
	MetalStepPerInstance uint32 = 2
)

// MetalVertexLayout is an MTLVertexBufferLayoutDescriptor with its attributes.
type MetalVertexLayout struct {
	BufferIndex  uint32
	Stride       uint32
	StepFunction uint32
	Attributes   []MetalVertexAttribute
}

// WebGPUVertexAttribute is a GPUVertexAttribute.
type WebGPUVertexAttribute struct {
	ShaderLocation uint32
	Format         shader.VertexFormat
	Offset         uint32
}

// WebGPUVertexBuffer is a GPUVertexBufferLayout.
type WebGPUVertexBuffer struct {
	ArrayStride uint32
	StepMode    string
	Attributes  []WebGPUVertexAttribute
}

func rate(s StepMode) uint32 {
	if s == StepInstance {
		return 1
	}
	return 0
}

func metalStep(s StepMode) uint32 {
	if s == StepInstance {
		return MetalStepPerInstance
	}
	return MetalStepPerVertex
}

// Vulkan returns the vertex input at one binding.
func (v *VertexLayout) Vulkan(step StepMode, binding uint32) VulkanVertexInput {
	out := VulkanVertexInput{Bindings: []VulkanVertexBinding{{binding, v.Stride, rate(step)}}}
	for _, a := range v.Attributes {
		out.Attributes = append(out.Attributes, VulkanVertexAttribute{a.Location, binding, VulkanFormat(a.Format), a.Offset})
	}
	return out
}

// Metal returns the vertex descriptor data for one buffer; bufferIndex is usually DefaultMetalVertexBufferIndex
// (or the generated MSLVertexBufferIndex). Attribute indices are the shader's locations.
func (v *VertexLayout) Metal(bufferIndex uint32, step StepMode) MetalVertexLayout {
	out := MetalVertexLayout{BufferIndex: bufferIndex, Stride: v.Stride, StepFunction: metalStep(step)}
	for _, a := range v.Attributes {
		out.Attributes = append(out.Attributes, MetalVertexAttribute{a.Location, bufferIndex, MetalFormat(a.Format), a.Offset})
	}
	return out
}

// WebGPU returns the vertex buffer layout.
func (v *VertexLayout) WebGPU(step StepMode) WebGPUVertexBuffer {
	out := WebGPUVertexBuffer{ArrayStride: v.Stride, StepMode: step.String()}
	for _, a := range v.Attributes {
		out.Attributes = append(out.Attributes, WebGPUVertexAttribute{a.Location, a.Format, a.Offset})
	}
	return out
}

// VertexStream is one vertex buffer of a split: it covers the locations from FirstLocation up to the next stream's.
type VertexStream struct {
	FirstLocation uint32
	Stride        uint32
	Step          StepMode
}

// StreamBuffer is one stream with the attributes it holds, offsets relative to the stream. A stream the shader
// reads nothing from is kept, empty, so slot numbers are the same for every entry point sharing the streams.
type StreamBuffer struct {
	VertexStream
	Attributes []VertexAttribute
}

// StreamLayout is a vertex input spread over several buffers.
type StreamLayout struct{ Streams []StreamBuffer }

// Split spreads the vertex input over several buffers. Unless overrides gives an offset (relative to the
// stream), an attribute keeps its place in the layout minus the offset of its stream's first attribute.
// Overrides.Stride is ignored: each stream has its own. Overlapping attributes, a stride too small and a
// location in no stream are InvalidVertexInput.
func (v *VertexLayout) Split(streams []VertexStream, o VertexOverrides) (*StreamLayout, error) {
	if len(streams) == 0 || len(streams) > 64 {
		return nil, errf(InvalidVertexInput, "pipeline: a split needs between 1 and 64 streams, got %d", len(streams))
	}
	for i := 1; i < len(streams); i++ {
		if streams[i].FirstLocation <= streams[i-1].FirstLocation {
			return nil, errf(InvalidVertexInput, "pipeline: stream %d starts at location %d, not after stream %d's %d", i, streams[i].FirstLocation, i-1, streams[i-1].FirstLocation)
		}
	}
	for loc := range o.Attributes {
		if !slices.ContainsFunc(v.Attributes, func(a VertexAttribute) bool { return a.Location == loc }) {
			return nil, errf(InvalidVertexInput, "pipeline: the vertex shader reads no input at location %d", loc)
		}
	}
	out := &StreamLayout{Streams: make([]StreamBuffer, len(streams))}
	base := make([]uint32, len(streams))
	seen := make([]bool, len(streams))
	for i, s := range streams {
		out.Streams[i] = StreamBuffer{VertexStream: s, Attributes: []VertexAttribute{}}
	}
	attrs := slices.Clone(v.Attributes)
	slices.SortFunc(attrs, func(a, b VertexAttribute) int { return cmp32(a.Location, b.Location) })
	streamOf := func(loc uint32) int {
		i := -1
		for k, s := range streams {
			if s.FirstLocation <= loc {
				i = k
			}
		}
		return i
	}
	for _, a := range attrs {
		si := streamOf(a.Location)
		if si < 0 {
			return nil, errf(InvalidVertexInput, "pipeline: location %d is in no stream; the first stream starts at location %d", a.Location, streams[0].FirstLocation)
		}
		if !seen[si] {
			seen[si], base[si] = true, a.Offset
		}
	}
	for _, a := range attrs {
		si := streamOf(a.Location)
		orig := a.Format
		a.Offset -= min(a.Offset, base[si])
		if ov, ok := o.Attributes[a.Location]; ok {
			if ov.Format != "" {
				a.Format = ov.Format
			}
			if ov.Offset != nil {
				a.Offset = *ov.Offset
			}
		}
		if err := checkAttribute(a, orig, streams[si].Stride, "stride of its stream"); err != nil {
			return nil, err
		}
		sz, _ := shader.FormatSize(a.Format)
		for _, b := range out.Streams[si].Attributes {
			bs, _ := shader.FormatSize(b.Format)
			if a.Offset < b.Offset+bs && b.Offset < a.Offset+sz {
				return nil, errf(InvalidVertexInput, "pipeline: locations %d and %d overlap in stream %d (bytes %d..%d and %d..%d)",
					b.Location, a.Location, si, b.Offset, b.Offset+bs, a.Offset, a.Offset+sz)
			}
		}
		out.Streams[si].Attributes = append(out.Streams[si].Attributes, a)
	}
	return out, nil
}

// Vulkan returns the vertex input with stream i at binding firstBinding+i.
func (s *StreamLayout) Vulkan(firstBinding uint32) VulkanVertexInput {
	var out VulkanVertexInput
	for i, st := range s.Streams {
		b := firstBinding + uint32(i)
		out.Bindings = append(out.Bindings, VulkanVertexBinding{b, st.Stride, rate(st.Step)})
		for _, a := range st.Attributes {
			out.Attributes = append(out.Attributes, VulkanVertexAttribute{a.Location, b, VulkanFormat(a.Format), a.Offset})
		}
	}
	return out
}

// Metal returns one layout per stream, counting down from baseBufferIndex (stream 0 at the base, stream 1 at
// base-1, ...), since the compiler puts its own resources at the low indices. It fails when the indices would
// go below zero. DefaultMetalVertexBufferIndex is the usual base.
func (s *StreamLayout) Metal(baseBufferIndex uint32) ([]MetalVertexLayout, error) {
	if uint64(len(s.Streams)) > uint64(baseBufferIndex)+1 {
		return nil, errf(InvalidVertexInput, "pipeline: %d streams do not fit below Metal buffer index %d", len(s.Streams), baseBufferIndex)
	}
	out := make([]MetalVertexLayout, len(s.Streams))
	for i, st := range s.Streams {
		idx := baseBufferIndex - uint32(i)
		out[i] = MetalVertexLayout{BufferIndex: idx, Stride: st.Stride, StepFunction: metalStep(st.Step), Attributes: []MetalVertexAttribute{}}
		for _, a := range st.Attributes {
			out[i].Attributes = append(out[i].Attributes, MetalVertexAttribute{a.Location, idx, MetalFormat(a.Format), a.Offset})
		}
	}
	return out, nil
}

// WebGPU returns one vertex buffer layout per stream.
func (s *StreamLayout) WebGPU() []WebGPUVertexBuffer {
	out := make([]WebGPUVertexBuffer, len(s.Streams))
	for i, st := range s.Streams {
		out[i] = WebGPUVertexBuffer{ArrayStride: st.Stride, StepMode: st.Step.String(), Attributes: []WebGPUVertexAttribute{}}
		for _, a := range st.Attributes {
			out[i].Attributes = append(out[i].Attributes, WebGPUVertexAttribute{a.Location, a.Format, a.Offset})
		}
	}
	return out
}
