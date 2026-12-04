package oneshader

import (
	"io/fs"

	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/preprocess"
	"recursiveai.org/go/oneshader/shader"
)

// Target is an output format; see [shader.Target], which defines it for the generated code too. Targets are
// numbered from zero, so the zero Target is TargetSPIRV; a value of NumTargets or more is not a target.
type Target = shader.Target

// Output formats.
const (
	TargetSPIRV = shader.SPIRV
	TargetMSL   = shader.MSL
	TargetWGSL  = shader.WGSL
	// TargetIR is the verified intermediate representation in its binary form (see ir.Encode). It lets a
	// CPU executor run the same shader the GPU targets run.
	TargetIR = shader.IR
	// TargetDXIL is a DXIL container (shader model 6) for Direct3D 12, one per entry point.
	TargetDXIL = shader.DXIL
)

// ParseTarget returns the target spelled "spirv", "msl", "wgsl", "ir" or "dxil"; see [shader.ParseTarget].
func ParseTarget(name string) (Target, bool) { return shader.ParseTarget(name) }

// IncludeRequest asks an IncludeResolver for a file; see the preprocess package.
type IncludeRequest = preprocess.IncludeRequest

// IncludeFile is a file an IncludeResolver found; see the preprocess package.
type IncludeFile = preprocess.IncludeFile

// ResolverFunc adapts a function to IncludeResolver.
type ResolverFunc = preprocess.ResolverFunc

// IncludeResolver finds the files an #include names; see the preprocess package.
type IncludeResolver = preprocess.IncludeResolver

// Define is a macro defined before the first line of the source; see the preprocess package.
type Define = preprocess.Define

type config struct {
	name         string
	defines      []Define
	resolver     IncludeResolver
	includeFS    fs.FS
	includeDirs  []string
	limits       Limits
	hlslVersion  int
	profile      string
	spirv        bool
	spirvMinor   int
	targets      []Target
	enable16     bool
	dxilModel    int
	dxilPixelPos bool
	packing      layout.MatrixPacking
	entries      []EntryRequest
	specs        []specOverride
	resHeap      *HeapBinding
	sampHeap     *HeapBinding
	dropNames    bool
	debug        DebugInfo
	debugRoot    string
	noOptimize   bool
}

type specOverride struct {
	name  string
	value float64
}

// EntryRequest names a function to compile as an entry point of the given stage.
type EntryRequest struct {
	// Name is the function to compile.
	Name string
	// Stage is the pipeline stage. Its zero value is StageVertex, a valid stage, so an EntryRequest that
	// leaves it unset asks for a vertex entry point; a value that is not a Stage constant is rejected.
	Stage Stage
}

// HeapBinding is the Vulkan descriptor set and binding of a descriptor heap array.
type HeapBinding struct {
	// Binding is the descriptor binding and Set the descriptor set.
	Binding, Set int
}

// DebugInfo says how much source information blobs carry: SPIR-V debug instructions, MSL #line directives.
type DebugInfo uint8

// Debug information levels. The zero value, DebugNone, carries none.
const (
	DebugNone DebugInfo = iota
	DebugLines
	DebugFull
)

// Option configures Compile.
type Option func(*config)

// WithName sets the name of the main source, used in diagnostics and as the base folder of quoted
// includes. The default is "main.hlsl". CompileFile and CompileFS set it from the path.
func WithName(name string) Option { return func(c *config) { c.name = name } }

// WithDefine defines the macro name as value before the first line, like a -D option. An empty value
// defines it as empty. A name with a parameter list, "SQ(x)", defines a function-like macro. Defines
// apply in order and replace earlier ones and the predefined macros.
func WithDefine(name, value string) Option {
	return func(c *config) { c.defines = append(c.defines, Define{Name: name, Value: value, HasValue: true}) }
}

// WithDefines adds several defines at once.
func WithDefines(defs ...Define) Option {
	return func(c *config) { c.defines = append(c.defines, defs...) }
}

// WithIncludeFS resolves #include through fsys: a quoted include looks in the including file's folder
// first, then in dirs in order (paths inside fsys); an angled include tries dirs first. WithIncludeFS
// replaces an earlier WithIncludeResolver and the reverse.
func WithIncludeFS(fsys fs.FS, dirs ...string) Option {
	return func(c *config) {
		c.includeFS, c.includeDirs, c.resolver = fsys, dirs, nil
	}
}

// WithIncludeResolver resolves #include through r, which replaces the standard lookup entirely.
func WithIncludeResolver(r IncludeResolver) Option {
	return func(c *config) { c.resolver, c.includeFS = r, nil }
}

// WithIncludeDirs adds include directories to the lookup CompileFile and WithIncludeFS use.
func WithIncludeDirs(dirs ...string) Option {
	return func(c *config) { c.includeDirs = append(c.includeDirs, dirs...) }
}

// WithLimits sets the limits on untrusted input; zero fields keep their defaults.
func WithLimits(l Limits) Option { return func(c *config) { c.limits = l } }

// WithHLSLVersion sets the value of __HLSL_VERSION (default 2021; 0 means the default). A negative version
// is the error OSH0005.
func WithHLSLVersion(v int) Option { return func(c *config) { c.hlslVersion = v } }

// WithTargetProfile sets a shader profile such as "cs_6_6", which defines __SHADER_TARGET_STAGE,
// __SHADER_TARGET_MAJOR and __SHADER_TARGET_MINOR.
func WithTargetProfile(profile string) Option { return func(c *config) { c.profile = profile } }

// WithSPIRVVersion marks the compile as a Vulkan SPIR-V compile of SPIR-V 1.minor, which defines
// __spirv__, __SPIRV_MAJOR_VERSION__ and __SPIRV_MINOR_VERSION__. A minor outside 0 to 6 is the error
// OSH0005.
func WithSPIRVVersion(minor int) Option {
	return func(c *config) { c.spirv, c.spirvMinor = true, minor }
}

// WithTargets selects the output formats: one blob per entry point and target, in Result.Blobs. A value
// that is not a Target is the error OSH0002. Without WithTargets the compile checks the source (parse and
// semantic analysis) and produces no blobs and no reflection.
func WithTargets(targets ...Target) Option {
	return func(c *config) { c.targets = append([]Target(nil), targets...) }
}

// WithEnable16BitTypes allows int16_t, uint16_t and float16_t and stores half and the min-precision types
// in 16 bits (DXC's -enable-16bit-types). Without it the 16-bit type names are error OSH0360 and half is a
// 32-bit type.
func WithEnable16BitTypes(on bool) Option { return func(c *config) { c.enable16 = on } }

// WithDXILShaderModel sets the minor version of shader model 6 the DXIL target writes (6.minor, 0 to 8). The
// default, 0, picks for each entry point the lowest model that has every feature it uses. A model too low for
// the shader is an error diagnostic naming the feature that needs more; a minor above 8 or below 0 is an
// error. Other targets ignore it.
func WithDXILShaderModel(minor int) Option { return func(c *config) { c.dxilModel = minor } }

// WithDXILPixelPosition makes the DXIL target list SV_Position as the first input of every pixel entry point whose
// shader does not declare it, so the interpolants sit in the registers after it, where a vertex shader that writes
// SV_Position leaves them. Direct3D 12 refuses a vertex and pixel pair whose registers for a semantic differ
// ("mismatched hardware registers"), which is what a pixel shader without SV_Position gets otherwise; DXC's output
// has the same problem. The default, false, writes what DXC does. A pixel shader that declares SV_Position, and the
// other targets, are unaffected.
func WithDXILPixelPosition(on bool) Option { return func(c *config) { c.dxilPixelPos = on } }

// WithMatrixPacking sets the packing of matrices that have no row_major or column_major qualifier. The
// default is layout.ColumnMajor, as in HLSL.
func WithMatrixPacking(p layout.MatrixPacking) Option { return func(c *config) { c.packing = p } }

// WithEntryPoints replaces discovery by [shader(...)] attributes: exactly the listed functions are compiled,
// each with the given stage, whether or not they carry the attribute. A name the file does not define is
// the error OSH0320; a stage that is not one of the Stage constants, or an empty name, is OSH0005. Blobs and reflection list entry points in source order, not list order.
func WithEntryPoints(eps ...EntryRequest) Option {
	return func(c *config) { c.entries = append(c.entries, eps...) }
}

// WithSpecConstant fixes the specialization constant name to value, so the compiled shader has a plain
// constant in its place and reflection no longer lists it. value must fit the constant's type (a bool takes
// 0 or 1, an int or uint a whole number in range, a float a finite 32-bit value) or the compile fails with
// OSH0335; a name the file has no constant of is the warning OSH0335 (names are case-sensitive). Later
// calls for the same name win.
func WithSpecConstant(name string, value float64) Option {
	return func(c *config) { c.specs = append(c.specs, specOverride{name, value}) }
}

// WithResourceHeapBinding places ResourceDescriptorHeap at the given Vulkan binding and set. Without it the
// heap takes the first free binding of set 0. A negative binding or set is the error OSH0005.
func WithResourceHeapBinding(binding, set int) Option {
	return func(c *config) { c.resHeap = &HeapBinding{binding, set} }
}

// WithSamplerHeapBinding places SamplerDescriptorHeap at the given Vulkan binding and set, like
// WithResourceHeapBinding.
func WithSamplerHeapBinding(binding, set int) Option {
	return func(c *config) { c.sampHeap = &HeapBinding{binding, set} }
}

// WithKeepNames chooses whether blobs keep the shader's own names (the default, true) or replace them with
// generated ones: SPIR-V names types, variables, functions and members (OpName, OpMemberName), and the WGSL
// and MSL targets keep the names of structures, members, resources and local variables. Entry function
// names are always kept, except where WGSL reserves them (see the wgsl package). Reflection and behaviour do
// not depend on it. Other targets ignore it.
func WithKeepNames(on bool) Option { return func(c *config) { c.dropNames = !on } }

// WithDebugInfo sets the source information carried by blobs (default DebugNone). For MSL, DebugLines and
// DebugFull both add #line directives.
func WithDebugInfo(level DebugInfo) Option { return func(c *config) { c.debug = level } }

// WithOptimize switches the IR optimizer on (the default) or off. Blobs from either setting behave the
// same.
func WithOptimize(on bool) Option { return func(c *config) { c.noOptimize = !on } }
