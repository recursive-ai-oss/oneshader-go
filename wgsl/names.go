package wgsl

import (
	"strconv"
	"strings"
)

// wgslWords lists every identifier the emitter must not use for its own declarations: the keywords (WGSL
// 3.6), the reserved words (16.2) and the predeclared types and built-in functions, because a module-scope
// declaration with the name of a built-in function would hide it from the code the emitter writes.
var wgslWords = func() map[string]bool {
	m := map[string]bool{}
	add := func(s string) {
		for _, w := range strings.Fields(s) {
			m[w] = true
		}
	}
	add(`alias break case const const_assert continue continuing default diagnostic discard else enable false fn for if let loop
		override requires return struct switch true var while`)
	add(`NULL Self abstract active alignas alignof as asm asm_fragment async attribute auto await become cast catch class co_await
		co_return co_yield coherent column_major common compile compile_fragment concept const_cast consteval constexpr constinit crate
		debugger decltype delete demote demote_to_helper do dynamic_cast enum explicit export extends extern external fallthrough filter
		final finally friend from fxgroup get goto groupshared highp impl implements import inline instanceof interface layout lowp macro
		macro_rules match mediump meta mod module move mut mutable namespace new nil noexcept noinline nointerpolation non_coherent
		noncoherent noperspective null nullptr of operator package packoffset partition pass patch pixelfragment precise precision
		premerge priv protected pub public readonly ref regardless register reinterpret_cast require resource restrict self set shared
		sizeof smooth snorm static static_assert static_cast std subroutine super target template this thread_local throw trait try type
		typedef typeid typename typeof union unless unorm unsafe unsized use using varying virtual volatile wgsl where with writeonly yield`)
	add(`bool i32 u32 f32 f16 array atomic ptr sampler sampler_comparison`)
	add(`abs acos acosh all any arrayLength asin asinh atan atan2 atanh atomicAdd atomicAnd atomicCompareExchangeWeak atomicExchange
		atomicLoad atomicMax atomicMin atomicOr atomicStore atomicSub atomicXor bitcast ceil clamp cos cosh countLeadingZeros
		countOneBits countTrailingZeros cross degrees determinant distance dot dot4I8Packed dot4U8Packed dpdx dpdxCoarse dpdxFine dpdy
		dpdyCoarse dpdyFine exp exp2 extractBits faceForward firstLeadingBit firstTrailingBit floor fma fract frexp fwidth fwidthCoarse
		fwidthFine insertBits inverseSqrt ldexp length log log2 max min mix modf normalize pack2x16float pack2x16snorm pack2x16unorm
		pack4x8snorm pack4x8unorm pack4xI8 pack4xI8Clamp pack4xU8 pack4xU8Clamp pow quantizeToF16 radians reflect refract reverseBits
		round saturate select sign sin sinh smoothstep sqrt step storageBarrier tan tanh textureBarrier textureDimensions textureGather
		textureGatherCompare textureLoad textureNumLayers textureNumLevels textureNumSamples textureSample textureSampleBias
		textureSampleBaseClampToEdge textureSampleCompare textureSampleCompareLevel textureSampleGrad textureSampleLevel textureStore
		transpose trunc unpack2x16float unpack2x16snorm unpack2x16unorm unpack4x8snorm unpack4x8unorm unpack4xI8 unpack4xU8
		workgroupBarrier workgroupUniformLoad subgroupAdd subgroupAll subgroupAnd subgroupAny subgroupBallot subgroupBroadcast
		subgroupBroadcastFirst subgroupElect subgroupExclusiveAdd subgroupExclusiveMul subgroupInclusiveAdd subgroupInclusiveMul
		subgroupMax subgroupMin subgroupMul subgroupOr subgroupShuffle subgroupShuffleDown subgroupShuffleUp subgroupShuffleXor
		subgroupXor subgroupBarrier quadBroadcast quadSwapDiagonal quadSwapX quadSwapY`)
	return m
}()

func isDigit(c byte) bool { return c >= '0' && c <= '9' }

// reserved reports whether s is a keyword, reserved word or predeclared name.
func reserved(s string) bool {
	if s == "_" || strings.HasPrefix(s, "__") || wgslWords[s] {
		return true
	}
	// vec2, vec3f, vec4<...> and mat2x2f style names, and the texture type family.
	if strings.HasPrefix(s, "texture_") || strings.HasPrefix(s, "sampler") {
		return true
	}
	if strings.HasPrefix(s, "vec") && len(s) >= 4 && s[3] >= '2' && s[3] <= '4' {
		rest := s[4:]
		return rest == "" || rest == "f" || rest == "h" || rest == "i" || rest == "u"
	}
	if strings.HasPrefix(s, "mat") && len(s) >= 6 && s[3] >= '2' && s[3] <= '4' && s[4] == 'x' && s[5] >= '2' && s[5] <= '4' {
		rest := s[6:]
		return rest == "" || rest == "f" || rest == "h"
	}
	return false
}

// generated reports whether s has the shape of a name the emitter makes itself (a value, a phi variable,
// a helper or a private constant); a source name of that shape is given a trailing underscore.
func generated(s string) bool {
	if strings.HasPrefix(s, "osh_") || strings.HasPrefix(s, "const_bits_") {
		return true
	}
	if len(s) >= 2 && (s[0] == 'v' || s[0] == 'p' || s[0] == 'b') {
		for i := 1; i < len(s); i++ {
			if !isDigit(s[i]) {
				return false
			}
		}
		return true
	}
	return false
}

// sanitize turns a source name into a WGSL identifier: every byte that is not an ASCII letter, digit or
// underscore becomes an underscore, a leading digit gets an "n" in front and a name that would start
// with two underscores loses them.
func sanitize(s string) string {
	b := make([]byte, 0, len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z', c == '_', isDigit(c):
			b = append(b, c)
		case c >= 0x80:
			// one underscore per UTF-8 sequence
			if i == 0 || s[i-1] < 0x80 || c >= 0xC0 {
				b = append(b, '_')
			}
		default:
			b = append(b, '_')
		}
	}
	if len(b) == 0 {
		return "n"
	}
	if isDigit(b[0]) {
		b = append([]byte{'n'}, b...)
	}
	for len(b) > 1 && b[0] == '_' && b[1] == '_' {
		b = b[1:]
	}
	return string(b)
}

// EntryFunctionName returns the name the WGSL function of an entry point gets: the HLSL name with every
// character that is not an ASCII letter, digit or underscore turned into an underscore, and a trailing
// underscore on names WGSL reserves or predeclares ("loop" becomes "loop_").
func EntryFunctionName(name string) string {
	s := sanitize(name)
	if reserved(s) || generated(s) {
		s += "_"
	}
	return s
}

// namer hands out unique identifiers for one module.
type namer struct {
	used map[string]bool
}

func newNamer() *namer { return &namer{used: map[string]bool{}} }

// take registers an exact name; it reports false when the name is already in use.
func (n *namer) take(s string) bool {
	if n.used[s] {
		return false
	}
	n.used[s] = true
	return true
}

// unique returns base made safe and different from every name handed out before.
func (n *namer) unique(base string) string {
	s := sanitize(base)
	if reserved(s) || generated(s) {
		s += "_"
	}
	if n.take(s) {
		return s
	}
	for i := 2; ; i++ {
		c := s + "_" + strconv.Itoa(i)
		if n.take(c) {
			return c
		}
	}
}

// fresh returns an exact generated name without sanitising it.
func (n *namer) fresh(s string) string {
	if n.take(s) {
		return s
	}
	for i := 2; ; i++ {
		c := s + "_" + strconv.Itoa(i)
		if n.take(c) {
			return c
		}
	}
}
