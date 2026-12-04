package pipeline

import (
	"slices"

	"recursiveai.org/go/oneshader/shader"
)

// DescriptorType is a VkDescriptorType value.
type DescriptorType uint32

// The descriptor types layouts use, with the numbers of vk.xml.
const (
	DescriptorSampler              DescriptorType = 0
	DescriptorSampledImage         DescriptorType = 2
	DescriptorStorageImage         DescriptorType = 3
	DescriptorUniformTexelBuffer   DescriptorType = 4
	DescriptorStorageTexelBuffer   DescriptorType = 5
	DescriptorUniformBuffer        DescriptorType = 6
	DescriptorStorageBuffer        DescriptorType = 7
	DescriptorUniformBufferDynamic DescriptorType = 8
	DescriptorStorageBufferDynamic DescriptorType = 9
	// DescriptorMutable is VK_DESCRIPTOR_TYPE_MUTABLE_EXT, used for a heap read as several kinds.
	DescriptorMutable DescriptorType = 1000351000
)

// StageFlags is a VkShaderStageFlags value; package shader has the
// stage-set type the compiler uses.
type StageFlags uint32

// Vulkan shader stage bits.
const (
	StageFlagVertex   StageFlags = 0x1
	StageFlagFragment StageFlags = 0x10
	StageFlagCompute  StageFlags = 0x20
)

// Descriptor binding flag bits (VkDescriptorBindingFlagBits) and the descriptor set layout creation flag
// VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT (Vulkan 1.3, descriptor indexing
// feature).
const (
	BindingUpdateAfterBind         uint32 = 0x1
	BindingPartiallyBound          uint32 = 0x4
	BindingVariableDescriptorCount uint32 = 0x8
	SetLayoutUpdateAfterBindPool   uint32 = 0x2
	defaultUnboundedMaxDescriptors uint32 = 4096
)

// DescriptorFor returns the descriptor type of a resource kind; dynamic selects the dynamic-offset form of
// a constant or storage buffer and is ignored for every other kind.
func DescriptorFor(k shader.ResourceKind, dynamic bool) DescriptorType {
	switch k {
	case shader.ConstantBuffer:
		if dynamic {
			return DescriptorUniformBufferDynamic
		}
		return DescriptorUniformBuffer
	case shader.SampledTexture:
		return DescriptorSampledImage
	case shader.StorageTexture:
		return DescriptorStorageImage
	case shader.Sampler:
		return DescriptorSampler
	case shader.ReadOnlyStorageBuffer, shader.StorageBuffer:
		if dynamic {
			return DescriptorStorageBufferDynamic
		}
		return DescriptorStorageBuffer
	case shader.UniformTexelBuffer:
		return DescriptorUniformTexelBuffer
	case shader.StorageTexelBuffer:
		return DescriptorStorageTexelBuffer
	}
	return DescriptorSampledImage
}

// StageFlagsFor converts a stage set to Vulkan's shader stage flags.
func StageFlagsFor(s shader.StageSet) StageFlags {
	var f StageFlags
	if s.Has(shader.Vertex) {
		f |= StageFlagVertex
	}
	if s.Has(shader.Pixel) {
		f |= StageFlagFragment
	}
	if s.Has(shader.Compute) {
		f |= StageFlagCompute
	}
	return f
}

// Adjust holds the options that reshape a conversion without changing what the shader says. All are optional.
type Adjust struct {
	// WidenSets, WidenBindings and WidenPush OR extra stages into the visibility of every binding of a set,
	// of one slot, or of the push-constant ranges, so a bind group made once fits pipelines that use other stages.
	WidenSets     map[uint32]shader.StageSet
	WidenBindings map[Slot]shader.StageSet
	WidenPush     shader.StageSet
	// DynamicBuffers names constant and storage buffers to declare with dynamic offsets; DynamicBindings does
	// the same by slot.
	DynamicBuffers  []string
	DynamicBindings []Slot
}

func (a *Adjust) stages(r Resource) shader.StageSet {
	s := r.Stages | a.WidenSets[r.Set] | a.WidenBindings[Slot{r.Set, r.Binding}]
	return s
}

func (a *Adjust) dynamic(r Resource) bool {
	if r.Kind != shader.ConstantBuffer && !isStorageBuf(r.Kind) {
		return false
	}
	return r.DynamicOffset || slices.Contains(a.DynamicBuffers, r.Name) || slices.Contains(a.DynamicBindings, Slot{r.Set, r.Binding})
}

// VulkanOptions shapes Layout.Vulkan.
type VulkanOptions struct {
	Adjust
	// UnboundedMaxCount is the descriptor count of an unbounded binding; 0 means 4096. UnboundedCounts
	// overrides it per slot.
	UnboundedMaxCount uint32
	UnboundedCounts   map[Slot]uint32
	// PartiallyBound, VariableDescriptorCount (on the highest binding of a set) and UpdateAfterBind set the
	// binding flags of unbounded bindings.
	PartiallyBound          bool
	VariableDescriptorCount bool
	UpdateAfterBind         bool
}

// DescriptorBinding is a VkDescriptorSetLayoutBinding plus the name and flags a host needs.
type DescriptorBinding struct {
	Binding        uint32
	Name           string
	DescriptorType DescriptorType
	Count          uint32
	StageFlags     StageFlags
	IsDynamic      bool
	IsUnbounded    bool
	// BindingFlags are the VkDescriptorBindingFlags for VkDescriptorSetLayoutBindingFlagsCreateInfo.
	BindingFlags uint32
	// MutableTypes lists the descriptor types a DescriptorMutable binding may hold, in increasing order.
	MutableTypes []DescriptorType
}

// DescriptorSetLayout is one VkDescriptorSetLayoutCreateInfo's contents. Sets with no binding are empty.
type DescriptorSetLayout struct {
	Set         uint32
	Bindings    []DescriptorBinding
	CreateFlags uint32
	// HasVariableCount reports that the highest binding has a variable descriptor count, which needs
	// VkDescriptorSetVariableDescriptorCountAllocateInfo when allocating.
	HasVariableCount bool
}

// PushConstantRange is a VkPushConstantRange.
type PushConstantRange struct {
	StageFlags StageFlags
	Offset     uint32
	Size       uint32
}

// VulkanLayout is what a Vulkan pipeline layout is created from.
type VulkanLayout struct {
	SetLayouts         []DescriptorSetLayout
	PushConstantRanges []PushConstantRange
}

// Vulkan converts the layout to descriptor set layouts from set 0 (unused sets are empty, as Vulkan needs
// them) and one push-constant range per block.
func (l *Layout) Vulkan(opt VulkanOptions) *VulkanLayout {
	out := &VulkanLayout{}
	maxSet := -1
	for _, g := range l.Groups {
		maxSet = max(maxSet, int(g.Set))
	}
	out.SetLayouts = make([]DescriptorSetLayout, maxSet+1)
	for i := range out.SetLayouts {
		out.SetLayouts[i] = DescriptorSetLayout{Set: uint32(i), Bindings: []DescriptorBinding{}}
	}
	maxCount := opt.UnboundedMaxCount
	if maxCount == 0 {
		maxCount = defaultUnboundedMaxDescriptors
	}
	for _, g := range l.Groups {
		sl := &out.SetLayouts[g.Set]
		var top uint32
		for _, r := range g.Resources {
			top = max(top, r.Binding)
		}
		for _, r := range g.Resources {
			dyn := opt.dynamic(r)
			b := DescriptorBinding{Binding: r.Binding, Name: r.Name, Count: r.Count, StageFlags: StageFlagsFor(opt.stages(r)),
				IsDynamic: dyn, IsUnbounded: r.Unbounded}
			b.DescriptorType = DescriptorFor(r.Kind, dyn)
			if r.Heap != shader.HeapNone && len(r.HeapKinds) > 0 {
				var types []DescriptorType
				for _, k := range r.HeapKinds {
					if t := DescriptorFor(k, false); !slices.Contains(types, t) {
						types = append(types, t)
					}
				}
				slices.Sort(types)
				if len(types) == 1 {
					b.DescriptorType = types[0]
				} else {
					b.DescriptorType, b.MutableTypes = DescriptorMutable, types
				}
			}
			if r.Unbounded {
				b.Count = maxCount
				if c, ok := opt.UnboundedCounts[Slot{r.Set, r.Binding}]; ok {
					b.Count = c
				}
				if opt.PartiallyBound {
					b.BindingFlags |= BindingPartiallyBound
				}
				if opt.VariableDescriptorCount && r.Binding == top {
					b.BindingFlags |= BindingVariableDescriptorCount
					sl.HasVariableCount = true
				}
				if opt.UpdateAfterBind {
					b.BindingFlags |= BindingUpdateAfterBind
					sl.CreateFlags |= SetLayoutUpdateAfterBindPool
				}
			}
			sl.Bindings = append(sl.Bindings, b)
		}
	}
	for _, p := range l.Push {
		out.PushConstantRanges = append(out.PushConstantRanges, PushConstantRange{
			StageFlags: StageFlagsFor(p.Stages | opt.WidenPush), Size: p.Size})
	}
	return out
}
