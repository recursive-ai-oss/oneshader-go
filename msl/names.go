package msl

import (
	"strconv"
	"strings"
)

// reserved holds names a generated identifier must not take: C++ and MSL keywords, scalar and vector type
// names, and the library functions this back end calls (a local named min would hide min()).
var reserved = func() map[string]bool {
	m := map[string]bool{}
	for _, w := range strings.Fields(`
alignas alignof and and_eq asm auto bitand bitor bool break case catch char class compl const constexpr
const_cast continue decltype default delete do double dynamic_cast else enum explicit export extern false
float for friend goto if inline int long mutable namespace new noexcept not not_eq nullptr operator or
or_eq private protected public register reinterpret_cast return short signed sizeof static static_assert
static_cast struct switch template this thread_local throw true try typedef typeid typename union unsigned
using virtual void volatile wchar_t while xor xor_eq
kernel vertex fragment device constant thread threadgroup threadgroup_imageblock ray_data object_data
uchar ushort uint ulong half bfloat metal main array atomic sampler
abs sign floor ceil rint round trunc fract sqrt rsqrt exp exp2 log log2 pow sin cos tan asin acos atan atan2
sinh cosh tanh min max clamp mix step smoothstep fma length distance cross normalize reflect refract
faceforward determinant transpose isnan isinf popcount clz ctz reverse_bits select any all dot fmod
precise fast level bias gradient2d gradient3d gradientcube min_lod_clamp component
mem_flags mem_none mem_device mem_threadgroup mem_texture thread_scope_threadgroup memory_order_relaxed
discard_fragment is_function_constant_defined`) {
		m[w] = true
	}
	return m
}()

// reservedPrefixes are families of names the library owns.
var reservedPrefixes = []string{"__", "simd_", "quad_", "atomic_", "texture1d", "texture2d", "texture3d", "texturecube", "texture_buffer",
	"depth2d", "depthcube", "make_", "get_", "as_type", "threadgroup_", "simdgroup_", "packed_", "pad_"}

// isReserved reports whether name cannot be used as a generated identifier.
func isReserved(name string) bool {
	if reserved[name] {
		return true
	}
	for _, p := range reservedPrefixes {
		if strings.HasPrefix(name, p) {
			return true
		}
	}
	return vectorTypeName(name)
}

// vectorTypeName reports whether name is a scalar-with-count type name such as float4, uint2 or half3x3.
func vectorTypeName(name string) bool {
	for _, p := range []string{"uint", "int", "float", "half", "short", "ushort", "uchar", "char", "bool", "long", "ulong", "bfloat"} {
		if !strings.HasPrefix(name, p) {
			continue
		}
		rest := name[len(p):]
		if rest == "" {
			return true
		}
		ok := true
		for i := 0; i < len(rest); i++ {
			if (rest[i] < '0' || rest[i] > '9') && rest[i] != 'x' {
				ok = false
				break
			}
		}
		if ok {
			return true
		}
	}
	return false
}

// identOf makes name a valid identifier: characters outside [A-Za-z0-9_] become '_', a leading digit gets
// a prefix, and an empty result is replaced by fallback.
func identOf(name, fallback string) string {
	var sb strings.Builder
	for i := 0; i < len(name); i++ {
		c := name[i]
		switch {
		case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z', c == '_', c >= '0' && c <= '9':
			sb.WriteByte(c)
		default:
			sb.WriteByte('_')
		}
	}
	s := sb.String()
	if s == "" || strings.Trim(s, "_") == "" {
		return fallback
	}
	if s[0] >= '0' && s[0] <= '9' {
		s = "_" + s
	}
	return s
}

// namer hands out identifiers unique within one source file.
type namer struct {
	used map[string]bool
	seq  map[string]int
}

func newNamer() *namer { return &namer{used: map[string]bool{}, seq: map[string]int{}} }

// reserve marks a name taken.
func (n *namer) reserve(s string) { n.used[s] = true }

// fresh returns base made valid and unique. A reserved word gets a "0" suffix (main becomes main0).
func (n *namer) fresh(base, fallback string) string {
	b := identOf(base, fallback)
	if isReserved(b) {
		b += "0"
	}
	if !n.used[b] {
		n.used[b] = true
		return b
	}
	for {
		n.seq[b]++
		c := b + "_" + strconv.Itoa(n.seq[b])
		if !n.used[c] {
			n.used[c] = true
			return c
		}
	}
}

// member returns a valid member name; members need no uniqueness beyond their struct, which the caller
// ensures by passing the index as a fallback.
func memberName(base string, idx int, strip bool) string {
	if strip {
		return "m" + strconv.Itoa(idx)
	}
	b := identOf(base, "m"+strconv.Itoa(idx))
	if isReserved(b) {
		b += "0"
	}
	return b
}
