package cli

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"recursiveai.org/go/oneshader"
	"recursiveai.org/go/oneshader/gen"
)

type multi []string

func (m *multi) String() string     { return strings.Join(*m, ",") }
func (m *multi) Set(s string) error { *m = append(*m, s); return nil }

const genUsage = `usage: oneshader gen [flags] file.hlsl...

A file argument may be a pattern: * ? [..] as in path.Match, and dir/**/*.hlsl for a whole tree
(go generate does not expand patterns itself). Matches are processed in sorted order.

Compiles each HLSL file and writes Go bindings next to it: <name>_shader.go, the layout checks
<name>_shader_layout.go (or a test, see -layout-checks) and the compiled blobs the source embeds. Run it from
//go:generate. Lists are separated by commas; flags may be written with one dash or two.

flags:
  -pkg name            package of the generated files (default $GOPACKAGE, else the directory's name)
  -targets list        spirv, msl, wgsl, ir, dxil separated by ',' (';' is accepted too; default spirv)
  -accessibility mode  exported (default) or unexported
  -class name          identifier prefix instead of the file name in PascalCase
  -D NAME[=VALUE]      define a macro (repeatable)
  -I dir               #include search directory (repeatable)
  -entries list        VSMain:vertex,PSMain:pixel,CSMain:compute instead of [shader("...")] attributes
  -16bit               enable 16-bit types
  -dxil-ps-position    DXIL pixel inputs always start with SV_Position (row 0), so a pixel shader without it links
                       to a vertex shader that writes it (Direct3D 12 refuses the pair otherwise)
  -optimize            run the optimizer (default true; -optimize=false turns it off)
  -layout-checks mode  compile (default): constant assertions on struct sizes and offsets in <name>_shader_layout.go,
                       which imports unsafe for constants only; test: a test through reflect instead, so the
                       generated package imports no unsafe; none: no checks
  -debug level         none (default), lines or full source information in SPIR-V and MSL
  -debug-root dir      file names in debug information are relative to dir (default .)
  -axes list           variants: ALPHA_TEST,LIGHTING=NONE|LAMBERT|PBR (flags and choices, first axis slowest)
  -variant Name=defs   a hand-named variant with macros A,B=2 (repeatable; not with -axes)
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
		psPos  = fs.Bool("dxil-ps-position", false, "")
		opt    = fs.Bool("optimize", true, "")
		lchk   = fs.String("layout-checks", "compile", "")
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
	targets, err := parseTargets(splitTargets(*tgts))
	if err != nil {
		return cliErrorf(env, "%v", err)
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
	checks, ok := gen.ParseLayoutChecks(*lchk)
	if !ok {
		return cliErrorf(env, "-layout-checks %q is not compile, test or none", *lchk)
	}
	co := compileOpts{ctx: env.Context, targets: targets, w16: *w16, psPos: *psPos, noOpt: !*opt, debug: level, debugDir: *droot, includes: incs}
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
	inputs, err := expandInputs(fs.Args())
	if err != nil {
		return cliErrorf(env, "%v", err)
	}
	for _, path := range inputs {
		files, ok := genOne(path, co, gen.Options{Package: *pkg, Unexported: unexported, Class: *class, LayoutChecks: checks}, *axes, vars, *maxv, env)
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
		res, err := oneshader.CompileFileContext(co.context(), path, co.options()...)
		if interrupted(env, path, err) {
			return nil, false
		}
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
			combos = append(combos, gen.AxisCombination{Name: name, Defines: splitList(defs)})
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
		res, err := oneshader.CompileFileContext(vc.context(), path, vc.options()...)
		if interrupted(env, path, err) {
			return nil, false
		}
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

// expandInputs replaces each pattern argument by the files it matches, sorted; "**/" matches any number of
// directories. An argument without pattern characters is kept as written, so a missing file is reported by
// the compile that reads it.
func expandInputs(args []string) ([]string, error) {
	var out []string
	for _, a := range args {
		if !strings.ContainsAny(a, "*?[") {
			out = append(out, a)
			continue
		}
		var matches []string
		if i := strings.Index(filepath.ToSlash(a), "**/"); i >= 0 {
			slash := filepath.ToSlash(a)
			root, pat := slash[:i], slash[i+3:]
			if root == "" {
				root = "."
			}
			err := filepath.WalkDir(filepath.FromSlash(root), func(p string, d os.DirEntry, err error) error {
				if err != nil || d.IsDir() {
					return nil
				}
				if ok, _ := filepath.Match(pat, d.Name()); ok {
					matches = append(matches, p)
				}
				return nil
			})
			if err != nil {
				return nil, err
			}
		} else {
			var err error
			if matches, err = filepath.Glob(a); err != nil {
				return nil, fmt.Errorf("OSH0003: the pattern %q is malformed: %v", a, err)
			}
		}
		if len(matches) == 0 {
			return nil, fmt.Errorf("OSH0003: no file matches %q; check the pattern and the directory go generate runs in", a)
		}
		sort.Strings(matches)
		out = append(out, matches...)
	}
	return out, nil
}

// interrupted reports a compile that the context ended.
func interrupted(env *Env, path string, err error) bool {
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		fmt.Fprintf(env.Stderr, "oneshader: %s: interrupted\n", path)
		return true
	}
	return false
}
