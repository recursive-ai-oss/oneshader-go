package cli

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader"
	"recursiveai.org/go/oneshader/layout"
)

// compileOpts is what the two modes share: the compile options a command line or a flag set describes.
type compileOpts struct {
	ctx      context.Context // ends the compile early; nil means never
	targets  []oneshader.Target
	defines  []oneshader.Define
	includes []string
	entries  []oneshader.EntryRequest
	w16      bool
	dxilSM   int
	psPos    bool
	noOpt    bool
	noNames  bool
	debug    oneshader.DebugInfo
	debugDir string // folder debug file names are relative to (MSL line directives); empty keeps them as given
	packing  layout.MatrixPacking
	hv       int
	profile  string
	resHeap  *[2]int
	sampHeap *[2]int
}

func (c *compileOpts) options() []oneshader.Option {
	o := []oneshader.Option{oneshader.WithTargets(c.targets...), oneshader.WithEnable16BitTypes(c.w16),
		oneshader.WithOptimize(!c.noOpt), oneshader.WithKeepNames(!c.noNames), oneshader.WithDebugInfo(c.debug),
		oneshader.WithMatrixPacking(c.packing), oneshader.WithDefines(c.defines...), oneshader.WithIncludeDirs(c.includes...)}
	if len(c.entries) > 0 {
		o = append(o, oneshader.WithEntryPoints(c.entries...))
	}
	if c.debugDir != "" {
		o = append(o, oneshader.WithDebugSourceRoot(c.debugDir))
	}
	if c.dxilSM != 0 {
		o = append(o, oneshader.WithDXILShaderModel(c.dxilSM))
	}
	if c.psPos {
		o = append(o, oneshader.WithDXILPixelPosition(true))
	}
	if c.hv != 0 {
		o = append(o, oneshader.WithHLSLVersion(c.hv))
	}
	if c.profile != "" {
		o = append(o, oneshader.WithTargetProfile(c.profile))
	}
	if c.resHeap != nil {
		o = append(o, oneshader.WithResourceHeapBinding(c.resHeap[0], c.resHeap[1]))
	}
	if c.sampHeap != nil {
		o = append(o, oneshader.WithSamplerHeapBinding(c.sampHeap[0], c.sampHeap[1]))
	}
	return o
}

func parseTargets(names []string) ([]oneshader.Target, error) {
	var out []oneshader.Target
	for _, n := range names {
		t, ok := targetByName(n)
		if !ok {
			return nil, fmt.Errorf("unknown target %q; use spirv, msl, wgsl, dxil or ir", n)
		}
		dup := false
		for _, x := range out {
			dup = dup || x == t
		}
		if !dup {
			out = append(out, t)
		}
	}
	if len(out) == 0 {
		out = []oneshader.Target{oneshader.TargetSPIRV}
	}
	return out, nil
}

// targetByName reads a target name the way the command accepts it: the spellings of
// oneshader.ParseTarget in any ASCII case, plus the older "spir-v" and "metal".
func targetByName(n string) (oneshader.Target, bool) {
	if foldEq(n, "spir-v") {
		n = "spirv"
	} else if foldEq(n, "metal") {
		n = "msl"
	}
	for t := oneshader.Target(0); t.Valid(); t++ {
		if foldEq(n, t.String()) {
			return t, true
		}
	}
	return 0, false
}

func debugLevel(s string) (oneshader.DebugInfo, bool) {
	switch {
	case foldEq(s, "none"), foldEq(s, "false"), s == "":
		return oneshader.DebugNone, true
	case foldEq(s, "lines"), foldEq(s, "true"):
		return oneshader.DebugLines, true
	case foldEq(s, "full"):
		return oneshader.DebugFull, true
	}
	return 0, false
}

func parseEntries(s string) ([]oneshader.EntryRequest, error) {
	var out []oneshader.EntryRequest
	for _, item := range splitList(s) {
		name, stage, ok := strings.Cut(item, ":")
		if !ok || name == "" {
			return nil, fmt.Errorf("entry %q: write NAME:vertex, NAME:pixel or NAME:compute", item)
		}
		switch {
		case foldEq(stage, "vertex"):
			out = append(out, oneshader.EntryRequest{Name: name, Stage: oneshader.StageVertex})
		case foldEq(stage, "pixel"), foldEq(stage, "fragment"):
			out = append(out, oneshader.EntryRequest{Name: name, Stage: oneshader.StagePixel})
		case foldEq(stage, "compute"):
			out = append(out, oneshader.EntryRequest{Name: name, Stage: oneshader.StageCompute})
		default:
			return nil, fmt.Errorf("entry %q: the stage %q is not vertex, pixel or compute", item, stage)
		}
	}
	return out, nil
}

const compileUsage = `usage: oneshader [compile] [options] file.hlsl
       oneshader gen [flags] file.hlsl...     (Go bindings; see 'oneshader gen -h')

Compiles one HLSL file to SPIR-V (Vulkan 1.2+), Metal Shading Language, WGSL, DXIL (shader model 6) or the
binary intermediate representation. DXC's core options work unchanged.

DXC-compatible options:
  -T profile              vs_6_x, ps_6_x or cs_6_x (also _5_x); the stage comes from the profile
  -E name                 entry point (default main with -T)
  -D NAME[=VALUE]         macro; without a value it is 1
  -I dir                  #include search directory
  -Fo file                output file; several outputs are written beside it as name.<entry><ext>
  -spirv                  emit SPIR-V (the default when no target is named)
  -O0, -Od, -O1..-O3      optimizer off or on (default on)
  -Zpr, -Zpc              row-major or column-major default matrix packing
  -HV 2021                HLSL version (202x also accepted)
  -WX                     warnings are errors
  -enable-16bit-types     half and min16* are 16-bit
  -fdxil-shader-model N   DXIL shader model 6.N (default 0: the lowest that has every feature used)
  -fdxil-ps-position      DXIL pixel inputs always start with SV_Position (row 0), so a pixel shader without it
                          links to a vertex shader that writes it; DXC's output does not do this
  -fvk-bind-resource-heap binding set    where ResourceDescriptorHeap lives
  -fvk-bind-sampler-heap binding set     where SamplerDescriptorHeap lives
  -fspv-target-env=vulkan1.2|vulkan1.3
  -Zi                     source lines in the output
  -fspv-debug=vulkan-with-source|vulkan|file|source|line|tool
  -nologo                 accepted, ignored

oneshader options:
  --target spirv|msl|wgsl|dxil|ir   target; repeat for several
  --all-entries           compile every [shader("...")] entry point (the default without -T)
  --reflect file.json     write reflection as JSON
  --depfile file          write a Make-style dependency file
  --no-names              leave source names out of the output
  --debug-root dir        make file names in debug information relative to dir
  --version, --help

Without -Fo a single output goes to standard output.

Exit codes: 0 success; 1 the shader did not compile or an output could not be written; 2 the command line is wrong.
`

func profileStage(p string) (oneshader.Stage, error) {
	i := strings.IndexByte(p, '_')
	if i <= 0 {
		return 0, fmt.Errorf("-T %s is not a profile such as cs_6_0", p)
	}
	kind, rest := p[:i], p[i+1:]
	switch kind {
	case "gs", "hs", "ds", "ms", "as", "lib", "rootsig":
		return 0, fmt.Errorf("the profile %s is not supported: geometry, tessellation, mesh, amplification and library shaders are out of scope; use vs_, ps_ or cs_", p)
	case "vs", "ps", "cs":
	default:
		return 0, fmt.Errorf("the profile %s is unknown; use vs_6_x, ps_6_x or cs_6_x", p)
	}
	ok := len(rest) >= 3 && rest[0] >= '0' && rest[0] <= '9' && rest[1] == '_'
	for j := 2; j < len(rest); j++ {
		ok = ok && rest[j] >= '0' && rest[j] <= '9'
	}
	if !ok {
		return 0, fmt.Errorf("the profile %s is malformed; write it as %s_6_0", p, kind)
	}
	return map[string]oneshader.Stage{"vs": oneshader.StageVertex, "ps": oneshader.StagePixel, "cs": oneshader.StageCompute}[kind], nil
}

type compileArgs struct {
	compileOpts
	profileSet, entrySet  bool
	stage                 oneshader.Stage
	entry                 string
	out, reflect, depfile string
	input                 string
	allEntries, wx        bool
	spirvFlag             bool
	help, version         bool
	debugRoot             string
}

// parseCompileArgs reads a DXC-style command line. The error text names the option that is wrong.
func parseCompileArgs(args []string) (*compileArgs, error) {
	c := &compileArgs{entry: "main"}
	var targetNames []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		// value returns the option's value: attached after the flag, or the next argument.
		value := func(flag string) (string, error) {
			if len(a) > len(flag) && !strings.HasPrefix(a[len(flag):], "=") || strings.HasPrefix(a, "--") && strings.Contains(a, "=") && strings.HasPrefix(a, flag+"=") {
				return strings.TrimPrefix(a[len(flag):], "="), nil
			}
			if i+1 >= len(args) {
				return "", fmt.Errorf("%s needs a value", flag)
			}
			i++
			return args[i], nil
		}
		two := func(flag string) ([2]int, error) {
			var out [2]int
			if i+2 >= len(args) {
				return out, fmt.Errorf("%s needs two numbers, a binding and a set", flag)
			}
			for k := 0; k < 2; k++ {
				n := 0
				s := args[i+1+k]
				if s == "" {
					return out, fmt.Errorf("%s: %q is not a number", flag, s)
				}
				for j := 0; j < len(s); j++ {
					if s[j] < '0' || s[j] > '9' || n > 1<<24 {
						return out, fmt.Errorf("%s: %q is not a number", flag, s)
					}
					n = n*10 + int(s[j]-'0')
				}
				out[k] = n
			}
			i += 2
			return out, nil
		}
		var err error
		switch {
		case a == "--help" || a == "-help" || a == "-h" || a == "-?":
			c.help = true
			return c, nil
		case a == "--version":
			c.version = true
			return c, nil
		case a == "--all-entries":
			c.allEntries = true
		case a == "--no-names":
			c.noNames = true
		case a == "-nologo":
		case a == "-spirv":
			c.spirvFlag = true
		case a == "-WX":
			c.wx = true
		case a == "-Zi":
			c.debug = max(c.debug, oneshader.DebugLines)
		case a == "-Zpr":
			c.packing = layout.RowMajor
		case a == "-Zpc":
			c.packing = layout.ColumnMajor
		case a == "-fdxil-ps-position":
			c.psPos = true
		case a == "-enable-16bit-types":
			c.w16 = true
		case strings.HasPrefix(a, "-fdxil-shader-model"):
			var v string
			if w, ok := strings.CutPrefix(a, "-fdxil-shader-model="); ok {
				v = w
			} else {
				v, err = value("-fdxil-shader-model")
			}
			if err == nil {
				n, perr := strconv.Atoi(v)
				if perr != nil || n < 0 || n > 8 {
					err = fmt.Errorf("-fdxil-shader-model: %q is not a shader model 6 minor version (0 to 8)", v)
				}
				c.dxilSM = n
			}
		case a == "-Od" || a == "-O0":
			c.noOpt = true
		case a == "-O1" || a == "-O2" || a == "-O3":
			c.noOpt = false
		case strings.HasPrefix(a, "--target"):
			var v string
			if v, err = value("--target"); err == nil {
				targetNames = append(targetNames, v)
			}
		case strings.HasPrefix(a, "--reflect"):
			c.reflect, err = value("--reflect")
		case strings.HasPrefix(a, "--depfile"):
			c.depfile, err = value("--depfile")
		case strings.HasPrefix(a, "--debug-root"):
			c.debugRoot, err = value("--debug-root")
		case a == "-fvk-bind-resource-heap":
			var v [2]int
			if v, err = two(a); err == nil {
				c.resHeap = &v
			}
		case a == "-fvk-bind-sampler-heap":
			var v [2]int
			if v, err = two(a); err == nil {
				c.sampHeap = &v
			}
		case strings.HasPrefix(a, "-fspv-target-env="):
			switch v := a[len("-fspv-target-env="):]; v {
			case "vulkan1.2", "vulkan1.3":
			default:
				err = fmt.Errorf("-fspv-target-env=%s is not supported: use vulkan1.2 or vulkan1.3 (the output is valid for Vulkan 1.2 and newer)", v)
			}
		case strings.HasPrefix(a, "-fspv-debug="):
			switch v := a[len("-fspv-debug="):]; v {
			case "vulkan-with-source", "vulkan":
				c.debug = oneshader.DebugFull
			case "file", "source", "line", "tool":
				c.debug = max(c.debug, oneshader.DebugLines)
			default:
				err = fmt.Errorf("-fspv-debug=%s is not supported: use vulkan-with-source, vulkan, file, source, line or tool", v)
			}
		case strings.HasPrefix(a, "-HV"):
			var v string
			if v, err = value("-HV"); err == nil {
				switch v {
				case "2021":
					c.hv = 2021
				case "202x":
					c.hv = 2022
				default:
					err = fmt.Errorf("-HV %s is not supported: use 2021 (or 202x)", v)
				}
			}
		case strings.HasPrefix(a, "-Fo"):
			c.out, err = value("-Fo")
		case strings.HasPrefix(a, "-T"):
			var v string
			if v, err = value("-T"); err == nil {
				c.stage, err = profileStage(v)
				c.profile = v
				c.profileSet = true
			}
		case strings.HasPrefix(a, "-E"):
			c.entry, err = value("-E")
			c.entrySet = true
		case strings.HasPrefix(a, "-D"):
			var v string
			if v, err = value("-D"); err == nil {
				c.defines = append(c.defines, parseDefine(v))
			}
		case strings.HasPrefix(a, "-I"):
			var v string
			if v, err = value("-I"); err == nil {
				c.includes = append(c.includes, v)
			}
		case strings.HasPrefix(a, "-") && a != "-":
			if strings.HasPrefix(a, "-fvk-") || strings.HasPrefix(a, "-fspv-") || len(a) > 2 && a[1] != '-' {
				err = fmt.Errorf("the option %s is not supported; oneshader always uses DXC's default Vulkan layout and binding rules (use [[vk::binding]], [[vk::location]] and [[vk::offset]] in the shader)", a)
			} else {
				err = fmt.Errorf("unknown option %s; run 'oneshader --help' for the options", a)
			}
		default:
			if c.input != "" {
				err = fmt.Errorf("unexpected second input %s: the command compiles one file at a time (already given %s)", a, c.input)
			}
			c.input = a
		}
		if err != nil {
			return nil, err
		}
	}
	if c.allEntries && (c.profileSet || c.entrySet) {
		return nil, fmt.Errorf("--all-entries cannot be combined with -T or -E; it compiles every [shader(\"...\")] entry point")
	}
	var err error
	if c.targets, err = parseTargets(targetNames); err != nil {
		return nil, err
	}
	if c.spirvFlag && !hasTarget(c.targets, oneshader.TargetSPIRV) || c.spirvFlag && len(targetNames) > 0 && !hasTarget(c.targets, oneshader.TargetSPIRV) {
		c.targets = append([]oneshader.Target{oneshader.TargetSPIRV}, c.targets...)
	}
	if c.input == "" {
		return nil, fmt.Errorf("no input file; name the HLSL file to compile")
	}
	return c, nil
}

func hasTarget(ts []oneshader.Target, t oneshader.Target) bool {
	for _, x := range ts {
		if x == t {
			return true
		}
	}
	return false
}

func targetExt(t oneshader.Target) string {
	switch t {
	case oneshader.TargetMSL:
		return ".metal"
	case oneshader.TargetWGSL:
		return ".wgsl"
	case oneshader.TargetIR:
		return ".ir"
	case oneshader.TargetDXIL:
		return ".dxil"
	}
	return ".spv"
}

func runCompile(args []string, env *Env) int {
	c, err := parseCompileArgs(args)
	if err != nil {
		return cliErrorf(env, "%v", err)
	}
	if c.help {
		fmt.Fprint(env.Stdout, compileUsage)
		return ExitOK
	}
	if c.version {
		fmt.Fprintf(env.Stdout, "oneshader %s\n", env.Version)
		return ExitOK
	}
	co := c.compileOpts
	co.ctx = env.Context
	if c.profileSet && !c.allEntries {
		co.entries = []oneshader.EntryRequest{{Name: c.entry, Stage: c.stage}}
	}
	copts := co.options()
	if c.debugRoot != "" {
		copts = append(copts, oneshader.WithDebugSourceRoot(c.debugRoot))
	}
	res, err := oneshader.CompileFileContext(co.context(), c.input, copts...)
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		fmt.Fprintf(env.Stderr, "oneshader: %s: interrupted\n", c.input)
		return ExitFailed
	}
	failed := !res.Success()
	for _, d := range res.Diagnostics {
		if d.Severity == oneshader.SeverityInfo {
			continue
		}
		if d.Severity == oneshader.SeverityWarning && c.wx {
			failed = true
		}
		if !d.Span.IsKnown() {
			d.Span = oneshader.Span{File: c.input, Line: 1, Column: 1}
		}
		fmt.Fprintln(env.Stderr, strings.Join(strings.Split(d.String(), "\n"), " "))
	}
	if failed {
		return ExitFailed
	}
	type output struct {
		path string
		data []byte
	}
	var outs []output
	multiEntry := false
	seen := map[string]bool{}
	for _, b := range res.Blobs {
		if len(seen) > 0 && !seen[b.Entry] {
			multiEntry = true
		}
		seen[b.Entry] = true
	}
	multiTarget := len(co.targets) > 1
	for _, b := range res.Blobs {
		path := c.out
		if (multiEntry || multiTarget) && c.out != "" {
			ext := filepath.Ext(c.out)
			base := strings.TrimSuffix(c.out, ext)
			if multiTarget {
				ext = targetExt(b.Target)
			}
			if multiEntry {
				base += "." + b.Entry
			}
			path = base + ext
		}
		outs = append(outs, output{path, b.Data})
	}
	if c.out == "" && len(outs) > 1 {
		return cliErrorf(env, "%d outputs need -Fo; name an output file", len(outs))
	}
	for _, o := range outs {
		if o.path == "" {
			if _, err := env.Stdout.Write(o.data); err != nil {
				fmt.Fprintf(env.Stderr, "oneshader: error: cannot write standard output: %v\n", err)
				return ExitFailed
			}
			continue
		}
		if err := writeOutput(o.path, o.data); err != nil {
			fmt.Fprintf(env.Stderr, "oneshader: error: cannot write %s: %v\n", o.path, err)
			return ExitFailed
		}
	}
	if c.reflect != "" && res.Reflection != nil {
		if err := writeOutput(c.reflect, reflectionDoc(res.Reflection)); err != nil {
			fmt.Fprintf(env.Stderr, "oneshader: error: cannot write %s: %v\n", c.reflect, err)
			return ExitFailed
		}
	}
	if c.depfile != "" {
		var targets []string
		for _, o := range outs {
			if o.path != "" {
				targets = append(targets, o.path)
			}
		}
		if err := writeOutput(c.depfile, depfile(targets, c.input, res.Files)); err != nil {
			fmt.Fprintf(env.Stderr, "oneshader: error: cannot write %s: %v\n", c.depfile, err)
			return ExitFailed
		}
	}
	return ExitOK
}

func writeOutput(path string, data []byte) error {
	if dir := filepath.Dir(path); dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	return os.WriteFile(path, data, 0o644)
}

// depfile renders "outputs: files read" in Make syntax with $, # and spaces escaped, the main file first.
func depfile(targets []string, input string, files []string) []byte {
	esc := func(s string) string {
		s = strings.ReplaceAll(s, "$", "$$")
		s = strings.ReplaceAll(s, "#", `\#`)
		return strings.ReplaceAll(s, " ", `\ `)
	}
	var b bytes.Buffer
	for i, t := range targets {
		if i > 0 {
			b.WriteByte(' ')
		}
		b.WriteString(esc(t))
	}
	b.WriteString(":")
	deps := []string{input}
	for _, f := range files {
		if f != input {
			deps = append(deps, f)
		}
	}
	for _, d := range deps {
		b.WriteByte(' ')
		b.WriteString(esc(d))
	}
	b.WriteByte('\n')
	return b.Bytes()
}

// reflectionDoc is the reflection JSON document with its final newline, the bytes every consumer embeds or writes.
func reflectionDoc(r *oneshader.Reflection) []byte {
	return append(r.AppendJSON(nil), 0x0a)
}

// context returns the compile's context, never nil.
func (o compileOpts) context() context.Context {
	if o.ctx == nil {
		return context.Background()
	}
	return o.ctx
}
