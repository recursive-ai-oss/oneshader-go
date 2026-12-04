package oneshader

import (
	"io/fs"

	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/preprocess"
)

// Target is an output format.
type Target int

// Output formats. The zero Target is invalid.
const (
	TargetSPIRV Target = iota + 1
	TargetMSL
	TargetWGSL
	// TargetIR is the verified intermediate representation in its binary form (see ir.Encode). It lets a
	// CPU executor run the same shader the GPU targets run.
	TargetIR
)

// String returns "SPIR-V", "MSL", "WGSL" or "IR".
func (t Target) String() string {
	switch t {
	case TargetSPIRV:
		return "SPIR-V"
	case TargetMSL:
		return "MSL"
	case TargetWGSL:
		return "WGSL"
	case TargetIR:
		return "IR"
	}
	return "Target(invalid)"
}

func (t Target) valid() bool { return t >= TargetSPIRV && t <= TargetIR }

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
	name        string
	defines     []Define
	resolver    IncludeResolver
	includeFS   fs.FS
	includeDirs []string
	limits      Limits
	hlslVersion int
	profile     string
	spirv       bool
	spirvMinor  int
	targets     []Target
	enable16    bool
	packing     layout.MatrixPacking
	optLevel    OptLevel
	dropNames   bool
}

func (c *config) keepNames() bool { return !c.dropNames }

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

// WithFlag defines the macro name as 1, like "-D name".
func WithFlag(name string) Option {
	return func(c *config) { c.defines = append(c.defines, Define{Name: name}) }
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

// WithHLSLVersion sets the value of __HLSL_VERSION (default 2021).
func WithHLSLVersion(v int) Option { return func(c *config) { c.hlslVersion = v } }

// WithTargetProfile sets a shader profile such as "cs_6_6", which defines __SHADER_TARGET_STAGE,
// __SHADER_TARGET_MAJOR and __SHADER_TARGET_MINOR.
func WithTargetProfile(profile string) Option { return func(c *config) { c.profile = profile } }

// WithSPIRVVersion marks the compile as a Vulkan SPIR-V compile of SPIR-V 1.minor, which defines
// __spirv__, __SPIRV_MAJOR_VERSION__ and __SPIRV_MINOR_VERSION__.
func WithSPIRVVersion(minor int) Option {
	return func(c *config) { c.spirv, c.spirvMinor = true, minor }
}

// WithTargets selects the output formats. A value that is not a Target is the error OSH0002. Code
// generation is not available in this release: a valid target is the error OSH0001. Without WithTargets
// the compile stops after parsing.
func WithTargets(targets ...Target) Option {
	return func(c *config) { c.targets = append([]Target(nil), targets...) }
}

// WithEnable16BitTypes allows int16_t, uint16_t and float16_t and stores half and the min-precision types
// in 16 bits (DXC's -enable-16bit-types). Without it the 16-bit type names are error OSH0360 and half is a
// 32-bit type.
func WithEnable16BitTypes(on bool) Option { return func(c *config) { c.enable16 = on } }

// WithMatrixPacking sets the packing of matrices that have no row_major or column_major qualifier. The
// default is layout.ColumnMajor, as in HLSL.
func WithMatrixPacking(p layout.MatrixPacking) Option { return func(c *config) { c.packing = p } }

// OptLevel is how much of the IR optimizer Compile runs; see WithOptimize.
type OptLevel uint8

// Optimizer levels.
const (
	// OptFull runs every pass, including inlining and common-subexpression elimination. It is the default.
	OptFull OptLevel = iota
	// OptBasic runs the per-function cleanups (promotion of locals, folding, dead code, control-flow
	// simplification) without inlining.
	OptBasic
	// OptOff emits the lowered IR as it is.
	OptOff
)

// WithOptimize sets how much of the IR optimizer runs before code generation (default OptFull). Blobs
// from every level behave the same; reflection is derived before optimization, so it does not depend on
// the level either. If a pass fails, Compile emits the unoptimized module and adds warning OSH6001.
func WithOptimize(level OptLevel) Option { return func(c *config) { c.optLevel = level } }

// WithKeepNames chooses whether the WGSL target keeps the shader's own names for structures, members,
// resources and local variables (the default, true) or replaces them with generated ones. Entry function
// names are always kept, except where WGSL reserves them (see the wgsl package). Other targets ignore it.
func WithKeepNames(keep bool) Option { return func(c *config) { c.dropNames = !keep } }
