package shader

// vertexFormatSizes lists every vertex format, in a fixed order, with its size in bytes.
var vertexFormatSizes = [...]struct {
	name string
	size uint32
}{
	{"float32", 4},
	{"float32x2", 8},
	{"float32x3", 12},
	{"float32x4", 16},
	{"sint32", 4},
	{"sint32x2", 8},
	{"sint32x3", 12},
	{"sint32x4", 16},
	{"uint32", 4},
	{"uint32x2", 8},
	{"uint32x3", 12},
	{"uint32x4", 16},
	{"float16x2", 4},
	{"float16x4", 8},
	{"unorm8x4", 4},
	{"snorm8x4", 4},
	{"uint8x4", 4},
	{"sint8x4", 4},
	{"unorm16x2", 4},
	{"unorm16x4", 8},
	{"snorm16x2", 4},
	{"snorm16x4", 8},
	{"uint16x2", 4},
	{"uint16x4", 8},
	{"sint16x2", 4},
	{"sint16x4", 8},
}

// FormatSize returns the size in bytes of a vertex format and false for a name that is not one.
func FormatSize(f VertexFormat) (uint32, bool) {
	for _, x := range vertexFormatSizes {
		if x.name == string(f) {
			return x.size, true
		}
	}
	return 0, false
}

// VertexFormats lists every vertex format name, in a fixed order.
func VertexFormats() []VertexFormat {
	out := make([]VertexFormat, len(vertexFormatSizes))
	for i, x := range vertexFormatSizes {
		out[i] = VertexFormat(x.name)
	}
	return out
}

// StageNames lists the stages of a set by name ("Vertex", "Pixel", "Compute"), in stage order.
func StageNames(s StageSet) []string {
	var out []string
	for _, st := range []Stage{Vertex, Pixel, Compute} {
		if s.Has(st) {
			out = append(out, st.String())
		}
	}
	return out
}
