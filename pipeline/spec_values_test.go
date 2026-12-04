package pipeline

import (
	"testing"

	"recursiveai.org/go/oneshader/shader"
)

// The numbers in this package are the ones the graphics APIs define; the tables here are written from the
// Vulkan registry (vk.xml) and Apple's MTLVertexFormat declaration, not from the code under test.

func TestVulkanEnumValuesMatchTheRegistry(t *testing.T) {
	for _, c := range []struct {
		name      string
		got, want uint32
	}{
		{"VK_DESCRIPTOR_TYPE_SAMPLER", uint32(DescriptorSampler), 0},
		{"VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE", uint32(DescriptorSampledImage), 2},
		{"VK_DESCRIPTOR_TYPE_STORAGE_IMAGE", uint32(DescriptorStorageImage), 3},
		{"VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER", uint32(DescriptorUniformTexelBuffer), 4},
		{"VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER", uint32(DescriptorStorageTexelBuffer), 5},
		{"VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER", uint32(DescriptorUniformBuffer), 6},
		{"VK_DESCRIPTOR_TYPE_STORAGE_BUFFER", uint32(DescriptorStorageBuffer), 7},
		{"VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC", uint32(DescriptorUniformBufferDynamic), 8},
		{"VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC", uint32(DescriptorStorageBufferDynamic), 9},
		// VK_EXT_mutable_descriptor_type is extension 352: 1000000000 + (352-1)*1000.
		{"VK_DESCRIPTOR_TYPE_MUTABLE_EXT", uint32(DescriptorMutable), 1000351000},
		{"VK_SHADER_STAGE_VERTEX_BIT", uint32(StageFlagVertex), 1 << 0},
		{"VK_SHADER_STAGE_FRAGMENT_BIT", uint32(StageFlagFragment), 1 << 4},
		{"VK_SHADER_STAGE_COMPUTE_BIT", uint32(StageFlagCompute), 1 << 5},
		{"VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT", BindingUpdateAfterBind, 1 << 0},
		{"VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT", BindingPartiallyBound, 1 << 2},
		{"VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT", BindingVariableDescriptorCount, 1 << 3},
		{"VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT", SetLayoutUpdateAfterBindPool, 1 << 1},
		// WebGPU: the GPUShaderStage flags.
		{"GPUShaderStage.VERTEX", WebGPUVertex, 1},
		{"GPUShaderStage.FRAGMENT", WebGPUFragment, 2},
		{"GPUShaderStage.COMPUTE", WebGPUCompute, 4},
	} {
		if c.got != c.want {
			t.Errorf("%s: have %#x, the specification says %#x", c.name, c.got, c.want)
		}
	}
}

func TestVertexFormatNumbersMatchTheHeaders(t *testing.T) {
	want := []struct {
		name          string
		vulkan, metal uint32
	}{
		{"float32", 100, 28},   // VK_FORMAT_R32_SFLOAT, MTLVertexFormatFloat
		{"float32x2", 103, 29}, // VK_FORMAT_R32G32_SFLOAT, MTLVertexFormatFloat2
		{"float32x3", 106, 30}, // VK_FORMAT_R32G32B32_SFLOAT, MTLVertexFormatFloat3
		{"float32x4", 109, 31}, // VK_FORMAT_R32G32B32A32_SFLOAT, MTLVertexFormatFloat4
		{"sint32", 99, 32},     // VK_FORMAT_R32_SINT, MTLVertexFormatInt
		{"sint32x2", 102, 33},  // VK_FORMAT_R32G32_SINT, MTLVertexFormatInt2
		{"sint32x3", 105, 34},  // VK_FORMAT_R32G32B32_SINT, MTLVertexFormatInt3
		{"sint32x4", 108, 35},  // VK_FORMAT_R32G32B32A32_SINT, MTLVertexFormatInt4
		{"uint32", 98, 36},     // VK_FORMAT_R32_UINT, MTLVertexFormatUInt
		{"uint32x2", 101, 37},  // VK_FORMAT_R32G32_UINT, MTLVertexFormatUInt2
		{"uint32x3", 104, 38},  // VK_FORMAT_R32G32B32_UINT, MTLVertexFormatUInt3
		{"uint32x4", 107, 39},  // VK_FORMAT_R32G32B32A32_UINT, MTLVertexFormatUInt4
		{"float16x2", 83, 25},  // VK_FORMAT_R16G16_SFLOAT, MTLVertexFormatHalf2
		{"float16x4", 97, 27},  // VK_FORMAT_R16G16B16A16_SFLOAT, MTLVertexFormatHalf4
		{"unorm8x4", 37, 9},    // VK_FORMAT_R8G8B8A8_UNORM, MTLVertexFormatUChar4Normalized
		{"snorm8x4", 38, 12},   // VK_FORMAT_R8G8B8A8_SNORM, MTLVertexFormatChar4Normalized
		{"uint8x4", 41, 3},     // VK_FORMAT_R8G8B8A8_UINT, MTLVertexFormatUChar4
		{"sint8x4", 42, 6},     // VK_FORMAT_R8G8B8A8_SINT, MTLVertexFormatChar4
		{"unorm16x2", 77, 19},  // VK_FORMAT_R16G16_UNORM, MTLVertexFormatUShort2Normalized
		{"unorm16x4", 91, 21},  // VK_FORMAT_R16G16B16A16_UNORM, MTLVertexFormatUShort4Normalized
		{"snorm16x2", 78, 22},  // VK_FORMAT_R16G16_SNORM, MTLVertexFormatShort2Normalized
		{"snorm16x4", 92, 24},  // VK_FORMAT_R16G16B16A16_SNORM, MTLVertexFormatShort4Normalized
		{"uint16x2", 81, 13},   // VK_FORMAT_R16G16_UINT, MTLVertexFormatUShort2
		{"uint16x4", 95, 15},   // VK_FORMAT_R16G16B16A16_UINT, MTLVertexFormatUShort4
		{"sint16x2", 82, 16},   // VK_FORMAT_R16G16_SINT, MTLVertexFormatShort2
		{"sint16x4", 96, 18},   // VK_FORMAT_R16G16B16A16_SINT, MTLVertexFormatShort4
	}
	list := shader.VertexFormats()
	if len(list) != len(want) {
		t.Fatalf("%d formats, want %d", len(list), len(want))
	}
	for i, w := range want {
		f := shader.VertexFormat(w.name)
		if list[i] != f {
			t.Errorf("format %d is %q, want %q", i, list[i], f)
		}
		if got := VulkanFormat(f); got != w.vulkan {
			t.Errorf("VulkanFormat(%s) = %d, want %d", w.name, got, w.vulkan)
		}
		if got := MetalFormat(f); got != w.metal {
			t.Errorf("MetalFormat(%s) = %d, want %d", w.name, got, w.metal)
		}
		n, ok := shader.FormatSize(f)
		x, _ := lookupFormat(f)
		if !ok || n != x.size {
			t.Errorf("FormatSize(%s) = %d, the table says %d", w.name, n, x.size)
		}
	}
}
