package spirv

// ImageFormat describes a SPIR-V storage image format.
type ImageFormat struct {
	// Value is the format's ImageFormat enumerant in the SPIR-V specification.
	Value uint32
	// Class is the scalar class a texel of the format samples as: 'f' for floating-point, normalised and
	// packed float formats, 'i' for signed integer and 'u' for unsigned integer formats.
	Class byte
	// Core is true for the formats a Vulkan device supports for storage images without the
	// StorageImageExtendedFormats capability (the Shader capability alone allows them).
	Core bool
}

// FindImageFormat looks up a format by its HLSL/SPIR-V lower-case name such as "rgba8" or "r32ui", the
// spelling [[vk::image_format]] takes. ok is false, and the result zero, for a name that is not a format
// (including the empty string and "unknown").
func FindImageFormat(name string) (f ImageFormat, ok bool) {
	v, found := imageFormats[name]
	if !found {
		return ImageFormat{}, false
	}
	class := byte('f')
	switch n := len(name); {
	case n > 2 && name[n-2:] == "ui":
		class = 'u'
	case name[n-1] == 'i':
		class = 'i'
	}
	return ImageFormat{Value: v, Class: class, Core: basicFormats[v]}, true
}
