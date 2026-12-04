package cli

import (
	"bytes"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"recursiveai.org/go/oneshader"
	"recursiveai.org/go/oneshader/gen"
)

type multi []string

func (m *multi) String() string     { return strings.Join(*m, ",") }
func (m *multi) Set(s string) error { *m = append(*m, s); return nil }

const genUsage = `usage: oneshader gen [flags] file.hlsl...

Compiles each HLSL file and writes Go bindings next to it: <name>_shader.go, a layout test
<name>_shader_test.go and the compiled blobs the source embeds. Run it from //go:generate.

flags:
  -pkg name            package of the generated files (default $GOPACKAGE, else the directory's name)
  -targets list        spirv, msl, wgsl, ir separated by ',' or ';' (default spirv)
  -accessibility mode  exported (default) or unexported
  -class name          identifier prefix instead of the file name in PascalCase
  -D NAME[=VALUE]      define a macro (repeatable)
  -I dir               #include search directory (repeatable)
  -entries list        VSMain:vertex,PSMain:pixel,CSMain:compute instead of [shader("...")] attributes
  -16bit               enable 16-bit types
  -O=false             turn the optimizer off
  -debug level         none (default), lines or full source information in SPIR-V and MSL
  -debug-root dir      file names in debug information are relative to dir (default .)
  -axes list           variants: ALPHA_TEST;LIGHTING=NONE|LAMBERT|PBR (flags and choices, first axis slowest)
  -variant Name=defs   a hand-named variant with macros A;B=2 (repeatable; not with -axes)
  -max-variants n      variant limit (default 64)
  -o dir               directory for the generated files (default .)
`

func runGen(args []string, env *Env) int {
	fs := flag.NewFlagSet("gen", flag.ContinueOnError)
	fs.SetOutput(env.Stderr)
	fs.Usage = func() { fmt.Fprint(env.Stderr, genUsage) }
	var (
		pkg    = fs.String("pkg", "", "")
		tgts   = fs.String("targets", "spirv", "")
		access = fs.String("accessibility", "exported", "")
		class  = fs.String("class", "", "")
		ents   = fs.String("entries", "", "")
		w16    = fs.Bool("16bit", false, "")
		opt    = fs.Bool("O", true, "")
		debug  = fs.String("debug", "none", "")
		droot  = fs.String("debug-root", ".", "")
		axes   = fs.String("axes", "", "")
		maxv   = fs.Int("max-variants", 0, "")
		outDir = fs.String("o", ".", "")
		defs   multi
		incs   multi
		vars   multi
	)
	fs.Var(&defs, "D", "")
	fs.Var(&incs, "I", "")
	fs.Var(&vars, "variant", "")
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return ExitOK
		}
		return ExitUsage
	}
	if fs.NArg() == 0 {
		return cliErrorf(env, "gen needs at least one HLSL file; "+usageSuffix)
	}
	var unexported bool
	switch {
	case foldEq(*access, "exported") || foldEq(*access, "public"):
	case foldEq(*access, "unexported") || foldEq(*access, "internal"):
		unexported = true
	default:
		return cliErrorf(env, "OSH0901: -accessibility %q is not exported or unexported", *access)
	}
	targets, err := parseTargets(splitList(*tgts))
	if err != nil {
		return cliErrorf(env, "%v", err)
	}
	for _, t := range targets {
		if t == oneshader.TargetDXIL {
			return cliErrorf(env, "OSH0002: -targets dxil is not available in generated code yet; use `oneshader compile --target dxil` for DXIL containers")
		}
	}
	if *pkg == "" {
		*pkg = env.Getenv("GOPACKAGE")
	}
	if *pkg == "" {
		wd, _ := os.Getwd()
		*pkg = goIdent(filepath.Base(wd))
	}
	level, ok := debugLevel(*debug)
	if !ok {
		return cliErrorf(env, "-debug %q is not none, lines or full", *debug)
	}
	co := compileOpts{targets: targets, w16: *w16, noOpt: !*opt, debug: level, debugDir: *droot, includes: incs}
	for _, d := range defs {
		co.defines = append(co.defines, parseDefine(d))
	}
	if *ents != "" {
		reqs, err := parseEntries(*ents)
		if err != nil {
			return cliErrorf(env, "%v", err)
		}
		co.entries = reqs
	}
	if *axes != "" && len(vars) > 0 {
		return cliErrorf(env, "OSH0906: -axes and -variant both describe variants; use one of them")
	}
	if err := os.MkdirAll(*outDir, 0o755); err != nil {
		fmt.Fprintf(env.Stderr, "oneshader: error: %v\n", err)
		return ExitFailed
	}
	failed := false
	stems := map[string]string{}
	for _, path := range fs.Args() {
		files, ok := genOne(path, co, gen.Options{Package: *pkg, Unexported: unexported, Class: *class}, *axes, vars, *maxv, env)
		if !ok {
			failed = true
			continue
		}
		stem := strings.TrimSuffix(files[0].Name, "_shader.go")
		if prev, dup := stems[stem]; dup {
			fmt.Fprintf(env.Stderr, "%s:1:1: OSH0902: %s and %s both generate %s_shader.go; rename one of the files or run gen for each in its own package\n", path, prev, path, stem)
			failed = true
			continue
		}
		stems[stem] = path
		for _, f := range files {
			if err := writeIfChanged(filepath.Join(*outDir, f.Name), f.Data); err != nil {
				fmt.Fprintf(env.Stderr, "oneshader: error: %v\n", err)
				failed = true
			}
		}
	}
	if failed {
		return ExitFailed
	}
	return ExitOK
}

func writeIfChanged(path string, data []byte) error {
	if old, err := os.ReadFile(path); err == nil && bytes.Equal(old, data) {
		return nil
	}
	return os.WriteFile(path, data, 0o644)
}

func goIdent(s string) string {
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c == '_' || c >= '0' && c <= '9' && b.Len() > 0 {
			b.WriteByte(c)
		}
	}
	if b.Len() == 0 {
		return "shaders"
	}
	return b.String()
}

// genOne compiles one file (and its variants) and returns the generated files.
func genOne(path string, co compileOpts, o gen.Options, axesFlag string, vars multi, maxv int, env *Env) ([]gen.File, bool) {
	report := func(ds []oneshader.Diagnostic) {
		for _, d := range ds {
			printGenDiag(env, path, d)
		}
	}
	if axesFlag == "" && len(vars) == 0 {
		res, _ := oneshader.CompileFile(path, co.options()...)
		report(res.Diagnostics)
		if !res.Success() {
			return nil, false
		}
		files, err := gen.Files(res, o)
		if err != nil {
			fmt.Fprintf(env.Stderr, "%s:1:1: %v\n", path, err)
			return nil, false
		}
		return files, true
	}
	var v gen.Variants
	var combos []gen.AxisCombination
	if axesFlag != "" {
		ax, err := gen.ParseAxes(axesFlag)
		if err != nil {
			fmt.Fprintf(env.Stderr, "%s:1:1: %v\n", path, err)
			return nil, false
		}
		combos, err = gen.Expand(ax, maxv)
		if err != nil {
			fmt.Fprintf(env.Stderr, "%s:1:1: %v\n", path, err)
			return nil, false
		}
		v.Axes = ax
	} else {
		limit := maxv
		if limit <= 0 {
			limit = gen.DefaultMaxVariants
		}
		if len(vars) > limit {
			fmt.Fprintf(env.Stderr, "%s:1:1: %s: %d variants are over the limit of %d; remove some or raise -max-variants\n", path, gen.CodeTooManyVariants, len(vars), limit)
			return nil, false
		}
		for _, s := range vars {
			name, defs, _ := strings.Cut(s, "=")
			combos = append(combos, gen.AxisCombination{Name: name, Defines: splitDefs(defs)})
		}
	}
	// Errors common to every variant are reported once, with the variants they occurred under.
	var order []oneshader.Diagnostic
	under := map[oneshader.Diagnostic][]string{}
	ok := true
	for _, c := range combos {
		vc := co
		for _, d := range c.Defines {
			vc.defines = append(append([]oneshader.Define(nil), vc.defines...), parseDefine(d))
		}
		res, _ := oneshader.CompileFile(path, vc.options()...)
		for _, d := range res.Diagnostics {
			if _, seen := under[d]; !seen {
				order = append(order, d)
			}
			under[d] = append(under[d], c.Name)
		}
		if !res.Success() {
			ok = false
		}
		v.Items = append(v.Items, gen.Variant{Name: c.Name, Defines: c.Defines, Values: c.Values, Result: res})
	}
	for _, d := range order {
		names := under[d]
		if len(names) == len(combos) && len(combos) > 1 {
			d.Message += " (in all " + fmt.Sprint(len(combos)) + " variants)"
		} else if len(combos) > 1 {
			d.Message += " (variants " + strings.Join(names, "; ") + ")"
		}
		printGenDiag(env, path, d)
	}
	if !ok {
		return nil, false
	}
	o.Variants = &v
	files, err := gen.Files(nil, o)
	if err != nil {
		fmt.Fprintf(env.Stderr, "%s:1:1: %v\n", path, err)
		return nil, false
	}
	return files, true
}

func splitDefs(s string) []string { return splitList(strings.ReplaceAll(s, ",", ";")) }

func printGenDiag(env *Env, path string, d oneshader.Diagnostic) {
	if d.Severity == oneshader.SeverityInfo {
		return
	}
	file, line, col := path, 1, 1
	if d.Span.IsKnown() {
		file, line, col = d.Span.File, d.Span.Line, d.Span.Column
	}
	sev := ""
	if d.Severity == oneshader.SeverityWarning {
		sev = "warning: "
	}
	fmt.Fprintf(env.Stderr, "%s:%d:%d: %s%s: %s\n", file, line, col, sev, d.Code, strings.Join(strings.Fields(d.Message), " "))
}
