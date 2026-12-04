package pipeline

import (
	"math"
	"strconv"
)

// MTLDataType values of function constants.
const (
	MetalDataFloat uint32 = 3
	MetalDataInt   uint32 = 29
	MetalDataUInt  uint32 = 33
	MetalDataBool  uint32 = 53
)

// SpecValues holds one value per specialization constant an entry point reads: the defaults until Set.
type SpecValues struct {
	Constants []SpecConstant
	bits      []uint32
}

// NewSpecValues starts from the entry point's defaults.
func NewSpecValues(e *EntryLayout) *SpecValues {
	return NewSpecValuesFor(e.Spec)
}

// NewSpecValuesFor starts from the defaults of the given constants.
func NewSpecValuesFor(consts []SpecConstant) *SpecValues {
	s := &SpecValues{Constants: append([]SpecConstant(nil), consts...)}
	for _, c := range s.Constants {
		s.bits = append(s.bits, c.Default)
	}
	return s
}

func (s *SpecValues) set(name string, t SpecType, bits uint32) error {
	for i, c := range s.Constants {
		if c.Name == name {
			if c.Type != t {
				return errf(Unsupported, "pipeline: specialization constant '%s' is %s; set it with the matching setter, not a %s value", name, c.Type, t)
			}
			s.bits[i] = bits
			return nil
		}
	}
	return errf(Unsupported, "pipeline: the entry point reads no specialization constant '%s'", name)
}

// SetBool sets a bool constant.
func (s *SpecValues) SetBool(name string, v bool) error {
	b := uint32(0)
	if v {
		b = 1
	}
	return s.set(name, SpecBool, b)
}

// SetInt sets an int constant.
func (s *SpecValues) SetInt(name string, v int32) error { return s.set(name, SpecInt, uint32(v)) }

// SetUint sets a uint constant.
func (s *SpecValues) SetUint(name string, v uint32) error { return s.set(name, SpecUint, v) }

// SetFloat sets a float constant.
func (s *SpecValues) SetFloat(name string, v float32) error {
	return s.set(name, SpecFloat, math.Float32bits(v))
}

// Value returns a constant's current value as a float64 (bool as 0 or 1); false when the name is unknown.
func (s *SpecValues) Value(name string) (float64, bool) {
	for i, c := range s.Constants {
		if c.Name == name {
			return valueOf(c.Type, s.bits[i]), true
		}
	}
	return 0, false
}

func valueOf(t SpecType, b uint32) float64 {
	switch t {
	case SpecInt:
		return float64(int32(b))
	case SpecFloat:
		return float64(math.Float32frombits(b))
	}
	return float64(b)
}

// VulkanSpecEntry is a VkSpecializationMapEntry.
type VulkanSpecEntry struct{ ConstantID, Offset, Size uint32 }

// VulkanSpecInfo is the contents of a VkSpecializationInfo: four bytes per constant, little endian.
type VulkanSpecInfo struct {
	MapEntries []VulkanSpecEntry
	Data       []byte
}

// Vulkan converts the values to VkSpecializationInfo contents.
func (s *SpecValues) Vulkan() VulkanSpecInfo {
	out := VulkanSpecInfo{MapEntries: []VulkanSpecEntry{}, Data: []byte{}}
	for i, c := range s.Constants {
		out.MapEntries = append(out.MapEntries, VulkanSpecEntry{c.ID, uint32(4 * i), 4})
		b := s.bits[i]
		out.Data = append(out.Data, byte(b), byte(b>>8), byte(b>>16), byte(b>>24))
	}
	return out
}

// MetalFunctionConstant is a value for an MTLFunctionConstantValues entry.
type MetalFunctionConstant struct {
	Index    uint32
	DataType uint32
	Bits     uint32
}

// Metal converts the values to function-constant values; constants without an MSL index (a shader compiled
// without MSL) are left out.
func (s *SpecValues) Metal() []MetalFunctionConstant {
	out := []MetalFunctionConstant{}
	for i, c := range s.Constants {
		if c.MetalIndex == NoIndex {
			continue
		}
		dt := MetalDataFloat
		switch c.Type {
		case SpecBool:
			dt = MetalDataBool
		case SpecInt:
			dt = MetalDataInt
		case SpecUint:
			dt = MetalDataUInt
		}
		out = append(out, MetalFunctionConstant{c.MetalIndex, dt, s.bits[i]})
	}
	return out
}

// WebGPU converts the values to the `constants` record of a pipeline stage: keyed by the decimal id.
func (s *SpecValues) WebGPU() map[string]float64 {
	out := make(map[string]float64, len(s.Constants))
	for i, c := range s.Constants {
		out[strconv.FormatUint(uint64(c.ID), 10)] = valueOf(c.Type, s.bits[i])
	}
	return out
}
