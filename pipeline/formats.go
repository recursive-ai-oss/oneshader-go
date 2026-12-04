package pipeline

import (
	"recursiveai.org/go/oneshader/shader"
)

// DefaultMetalVertexBufferIndex is the Metal buffer index vertex attributes use unless the host picks another:
// the compiler puts its own resources at the low indices and Metal's last buffer slot is 30.
const DefaultMetalVertexBufferIndex uint32 = 30

// StepMode says whether a vertex buffer advances per vertex or per instance.
type StepMode uint8

// Step modes.
const (
	StepVertex StepMode = iota
	StepInstance
)

// String returns "vertex" or "instance", WebGPU's spelling.
func (s StepMode) String() string {
	if s == StepInstance {
		return "instance"
	}
	return "vertex"
}

// vertexFormat is one row of the format table: WebGPU's name, the size in bytes, and the VkFormat and
// MTLVertexFormat numbers (vk.xml; Apple's Metal headers).
type vertexFormat struct {
	name          string
	size          uint32
	vulkan, metal uint32
}

var vertexFormats = [...]vertexFormat{
	{"float32", 4, 100, 28},
	{"float32x2", 8, 103, 29},
	{"float32x3", 12, 106, 30},
	{"float32x4", 16, 109, 31},
	{"sint32", 4, 99, 32},
	{"sint32x2", 8, 102, 33},
	{"sint32x3", 12, 105, 34},
	{"sint32x4", 16, 108, 35},
	{"uint32", 4, 98, 36},
	{"uint32x2", 8, 101, 37},
	{"uint32x3", 12, 104, 38},
	{"uint32x4", 16, 107, 39},
	{"float16x2", 4, 83, 25},
	{"float16x4", 8, 97, 27},
	{"unorm8x4", 4, 37, 9},
	{"snorm8x4", 4, 38, 12},
	{"uint8x4", 4, 41, 3},
	{"sint8x4", 4, 42, 6},
	{"unorm16x2", 4, 77, 19},
	{"unorm16x4", 8, 91, 21},
	{"snorm16x2", 4, 78, 22},
	{"snorm16x4", 8, 92, 24},
	{"uint16x2", 4, 81, 13},
	{"uint16x4", 8, 95, 15},
	{"sint16x2", 4, 82, 16},
	{"sint16x4", 8, 96, 18},
}

func lookupFormat(f shader.VertexFormat) (vertexFormat, bool) {
	for _, x := range vertexFormats {
		if x.name == string(f) {
			return x, true
		}
	}
	return vertexFormat{}, false
}

// FormatSize returns the size in bytes of a vertex format and false for an unknown one.
func FormatSize(f shader.VertexFormat) (uint32, bool) {
	x, ok := lookupFormat(f)
	return x.size, ok
}

// VulkanFormat returns the VkFormat number of a vertex format, 0 (VK_FORMAT_UNDEFINED) for an unknown one.
func VulkanFormat(f shader.VertexFormat) uint32 { x, _ := lookupFormat(f); return x.vulkan }

// MetalFormat returns the MTLVertexFormat number of a vertex format, 0 (invalid) for an unknown one.
func MetalFormat(f shader.VertexFormat) uint32 { x, _ := lookupFormat(f); return x.metal }

// VertexFormats lists every vertex format name, in a fixed order.
func VertexFormats() []shader.VertexFormat {
	out := make([]shader.VertexFormat, len(vertexFormats))
	for i, x := range vertexFormats {
		out[i] = shader.VertexFormat(x.name)
	}
	return out
}

// class: 0 float-like, 1 unsigned integer, 2 signed integer, as a shader input sees the value.
func formatClass(f shader.VertexFormat) int {
	switch {
	case len(f) >= 4 && f[:4] == "uint":
		return 1
	case len(f) >= 4 && f[:4] == "sint":
		return 2
	}
	return 0
}
