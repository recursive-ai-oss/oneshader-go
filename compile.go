package oneshader

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/preprocess"
	"recursiveai.org/go/oneshader/syntax"
)

// Result is what a compile produced. It is never nil, also when the compile failed: Diagnostics says why.
type Result struct {
	// Diagnostics lists every error, warning and note in the order they were found.
	Diagnostics []Diagnostic
	// Files lists the files read: the main file first, then includes in the order first opened.
	Files []string

	// Blobs holds the compiled code, one per entry point and target, entry points in source order.
	Blobs []Blob
	// Reflection describes the shader's interface; nil unless a target was selected and the compile succeeded.
	Reflection *Reflection

	info *sema.Info
	srcs map[string][]byte // text of each file read, for debug information
}

// Success reports whether the compile produced no errors.
func (r *Result) Success() bool {
	for _, d := range r.Diagnostics {
		if d.Severity == SeverityError {
			return false
		}
	}
	return true
}

// DiagnosticsError is the error Compile returns when there are errors in the source. It lists the error
// diagnostics (not the warnings).
type DiagnosticsError struct {
	// Diagnostics lists the errors, in the order they were found; Result.Errors returns the same list.
	Diagnostics []Diagnostic
	cause       error
}

// Unwrap returns the first I/O error behind the diagnostics: the error reading the main file, or the error
// an include resolver gave for a file it could not find. errors.Is(err, fs.ErrNotExist) therefore works on
// a missing file. It is nil when no diagnostic came from I/O.
func (e *DiagnosticsError) Unwrap() error { return e.cause }

// Error implements error: it describes what went wrong.
func (e *DiagnosticsError) Error() string {
	if len(e.Diagnostics) == 0 {
		return "oneshader: compile failed"
	}
	s := e.Diagnostics[0].String()
	if n := len(e.Diagnostics) - 1; n > 0 {
		s += " (and " + strconv.Itoa(n) + " more)"
	}
	return s
}

// ErrLimit is matched by errors.Is for a compile that stopped at one of the Limits: include depth,
// macro expansion, nesting or the error cap.
var ErrLimit = errors.New("oneshader: input exceeds a limit")

// Is reports whether the error list holds a limit diagnostic and target is ErrLimit.
func (e *DiagnosticsError) Is(target error) bool {
	if target != ErrLimit {
		return false
	}
	for _, d := range e.Diagnostics {
		switch d.Code {
		case diag.CodeIncludeDepth, diag.CodeMacroNesting, diag.CodePreprocessorLimit, diag.CodeSyntaxTooDeep, diag.CodeTooManyErrors:
			return true
		}
	}
	return false
}

// Compile compiles HLSL source. The returned Result is never nil; the error is nil when the source has no
// errors and otherwise a *DiagnosticsError listing them (match limits with errors.Is(err, ErrLimit)).
//
// Compile runs the preprocessor, the parser, semantic analysis and, for each target WithTargets selects,
// the optimizer and the code generator. #include needs WithIncludeFS or WithIncludeResolver; without either
// every include is an error. Compile is safe for concurrent use: it keeps no state between calls.
// CompileContext adds cancellation.
func Compile(src []byte, opts ...Option) (*Result, error) {
	c := config{name: "main.hlsl"}
	for _, o := range opts {
		o(&c)
	}
	return compile(context.Background(), src, &c)
}

// CompileContext is Compile with a context: when ctx ends the compile stops at its next check (every few
// hundred tokens, statements or functions, and between phases and targets) and returns ctx.Err() with a
// Result that holds the files read so far and no blobs or reflection. Compile is CompileContext with
// context.Background().
func CompileContext(ctx context.Context, src []byte, opts ...Option) (*Result, error) {
	c := config{name: "main.hlsl"}
	for _, o := range opts {
		o(&c)
	}
	return compile(ctx, src, &c)
}

// CompileFS compiles the file name in fsys, resolving includes in the same file system.
func CompileFS(fsys fs.FS, name string, opts ...Option) (*Result, error) {
	src, err := fs.ReadFile(fsys, name)
	if err != nil {
		return unreadable(name, err)
	}
	c := config{name: name, includeFS: fsys}
	for _, o := range opts {
		o(&c)
	}
	if c.includeFS == nil && c.resolver == nil {
		c.includeFS = fsys
	}
	return compile(context.Background(), src, &c)
}

// CompileFSContext is CompileFS with a context; see CompileContext.
func CompileFSContext(ctx context.Context, fsys fs.FS, name string, opts ...Option) (*Result, error) {
	src, err := fs.ReadFile(fsys, name)
	if err != nil {
		return unreadable(name, err)
	}
	c := config{name: name, includeFS: fsys}
	for _, o := range opts {
		o(&c)
	}
	if c.includeFS == nil && c.resolver == nil {
		c.includeFS = fsys
	}
	return compile(ctx, src, &c)
}

// CompileFile compiles the file at path. Quoted includes resolve against the file's folder, then against
// the directories given by WithIncludeDirs; diagnostics name files by the paths used here, with '/'.
func CompileFile(path string, opts ...Option) (*Result, error) {
	src, err := os.ReadFile(path)
	if err != nil {
		return unreadable(path, err)
	}
	c := config{name: filepath.ToSlash(path)}
	for _, o := range opts {
		o(&c)
	}
	if c.resolver == nil && c.includeFS == nil {
		c.resolver = &preprocess.SearchPath{Dirs: c.includeDirs, Read: func(p string) ([]byte, error) {
			return os.ReadFile(filepath.FromSlash(p))
		}}
	}
	return compile(context.Background(), src, &c)
}

// CompileFileContext is CompileFile with a context; see CompileContext.
func CompileFileContext(ctx context.Context, path string, opts ...Option) (*Result, error) {
	src, err := os.ReadFile(path)
	if err != nil {
		return unreadable(path, err)
	}
	c := config{name: filepath.ToSlash(path)}
	for _, o := range opts {
		o(&c)
	}
	if c.resolver == nil && c.includeFS == nil {
		c.resolver = &preprocess.SearchPath{Dirs: c.includeDirs, Read: func(p string) ([]byte, error) {
			return os.ReadFile(filepath.FromSlash(p))
		}}
	}
	return compile(ctx, src, &c)
}

// compile runs the pipeline. A recovered panic is the diagnostic OSH7000, never an escape.
func compile(ctx context.Context, src []byte, c *config) (res *Result, err error) {
	if err := ctx.Err(); err != nil {
		return &Result{}, err
	}
	defer func() {
		if r := recover(); r != nil {
			d := Diagnostic{Severity: SeverityError, Code: diag.CodeInternalError, Span: Span{File: c.name, Line: 1, Column: 1},
				Message: fmt.Sprintf("internal error: %v; this is a bug in the compiler, please report the shader that caused it", r)}
			res = &Result{Diagnostics: []Diagnostic{d}}
			err = &DiagnosticsError{Diagnostics: []Diagnostic{d}}
		}
	}()
	res, err = compileRun(ctx, src, c)
	if cerr := ctx.Err(); cerr != nil {
		res.Blobs, res.Reflection = nil, nil
		return res, cerr
	}
	return res, err
}

func unreadable(path string, err error) (*Result, error) {
	d := Diagnostic{Severity: SeverityError, Code: diag.CodeFileNotReadable, Message: "cannot read " + path + ": " + err.Error()}
	return &Result{Diagnostics: []Diagnostic{d}, Files: []string{path}}, &DiagnosticsError{Diagnostics: []Diagnostic{d}, cause: err}
}

func compileRun(ctx context.Context, src []byte, c *config) (*Result, error) {
	lim := c.limits.WithDefaults()
	bag := diag.NewBag(lim.MaxErrors)
	bag.Context = ctx
	res := &Result{}
	for _, t := range c.targets {
		if !t.Valid() {
			bag.Add(Diagnostic{Severity: SeverityError, Code: diag.CodeTargetNotAvailable,
				Message: "target " + strconv.Itoa(int(t)) + " is not one of TargetSPIRV, TargetMSL, TargetWGSL, TargetIR or TargetDXIL",
				Span:    Span{File: c.name, Line: 1, Column: 1}})
		} else if t != TargetSPIRV && t != TargetMSL && t != TargetWGSL && t != TargetIR && t != TargetDXIL {
			bag.Add(Diagnostic{Severity: SeverityError, Code: diag.CodeNotImplemented,
				Message: t.String() + " output is not available yet; leave WithTargets out to check the source only",
				Span:    Span{File: c.name, Line: 1, Column: 1}})
		}
	}
	checkOptions(c, bag)
	popts := preprocess.Options{Defines: c.defines, HLSLVersion: c.hlslVersion, TargetProfile: c.profile,
		SPIRVMinor: preprocess.NoSPIRV, Bag: bag,
		Limits: preprocess.Limits{MaxIncludeDepth: c.limits.MaxIncludeDepth, MaxIncludeCount: c.limits.MaxIncludeCount,
			MaxExpansionSteps: c.limits.MaxExpansionSteps, MaxOutputTokens: c.limits.MaxOutputTokens,
			MaxMacroNesting: c.limits.MaxMacroNesting, MaxErrors: c.limits.MaxErrors}}
	switch {
	case c.resolver != nil:
		popts.Resolver = c.resolver
	case c.includeFS != nil:
		popts.Resolver = preprocess.FSResolver(c.includeFS, c.includeDirs...)
	}
	var ioCause error // the first error an include lookup gave
	if r := popts.Resolver; r != nil {
		popts.Resolver = preprocess.ResolverFunc(func(req preprocess.IncludeRequest) (preprocess.IncludeFile, error) {
			f, err := r.Resolve(req)
			if err != nil && ioCause == nil {
				ioCause = err
			}
			return f, err
		})
	}
	if c.spirv {
		popts.SPIRVMinor = c.spirvMinor
	}
	pre := preprocess.Preprocess(c.name, src, &popts)
	res.Files = pre.Files
	res.srcs = pre.Sources
	unit := syntax.Parse(pre.Tokens, &syntax.ParseOptions{MaxNesting: lim.MaxNesting, Bag: bag})
	if !bag.HasErrors() && !bag.Stopped() {
		res.info = sema.Check(unit, bag, sema.Options{Enable16BitTypes: c.enable16, DefaultMatrixPacking: c.packing, EntryPoints: semaEntries(c.entries),
			MaxTemplateInstantiations: lim.MaxTemplateInstantiations, MaxArrayBytes: lim.MaxArrayBytes,
			WarnSharedWebGPU: wantsTarget(c, TargetWGSL), WarnSharedMetal: wantsTarget(c, TargetMSL),
			PartitionedWaves: len(c.targets) > 0 && onlyTarget(c, TargetDXIL)})
	}
	if res.info != nil && !bag.HasErrors() && !bag.Stopped() {
		generate(res, c, bag)
	}
	res.Diagnostics = bag.Items
	if bag.HasErrors() {
		// A compile that failed in any target hands out nothing: no target's blobs, no reflection.
		res.Blobs, res.Reflection = nil, nil
	}
	if res.Success() {
		return res, nil
	}
	errs := res.Errors()
	de := &DiagnosticsError{Diagnostics: errs}
	for _, d := range errs {
		if d.Code == diag.CodeIncludeNotFound {
			de.cause = ioCause
			break
		}
	}
	return res, de
}

// Errors returns the error diagnostics of the compile, in the order they were found: the list a
// *DiagnosticsError carries. It is empty when the compile succeeded.
func (r *Result) Errors() []Diagnostic {
	var errs []Diagnostic
	for _, d := range r.Diagnostics {
		if d.Severity == SeverityError {
			errs = append(errs, d)
		}
	}
	return errs
}

func semaEntries(eps []EntryRequest) []sema.EntryRequest {
	var out []sema.EntryRequest
	for _, e := range eps {
		out = append(out, sema.EntryRequest{Name: e.Name, Stage: sema.Stage(e.Stage)})
	}
	return out
}

// checkOptions reports option values outside their range as OSH0005, each at the start of the main file.
func checkOptions(c *config, bag *diag.Bag) {
	bad := func(msg string) {
		bag.Add(Diagnostic{Severity: SeverityError, Code: diag.CodeBadOption, Message: msg, Span: Span{File: c.name, Line: 1, Column: 1}})
	}
	if c.hlslVersion < 0 {
		bad("WithHLSLVersion(" + strconv.Itoa(c.hlslVersion) + ") is negative; use 0 for the default (2021) or a year such as 2018")
	}
	if c.spirv && (c.spirvMinor < 0 || c.spirvMinor > 6) {
		bad("WithSPIRVVersion(" + strconv.Itoa(c.spirvMinor) + ") is not a SPIR-V 1.x version; use 0 to 6")
	}
	for _, h := range []*HeapBinding{c.resHeap, c.sampHeap} {
		if h != nil && (h.Binding < 0 || h.Set < 0) {
			bad("a descriptor heap binding or set is negative; use zero or more")
		}
	}
	for _, e := range c.entries {
		if e.Name == "" {
			bad("WithEntryPoints has an entry with no function name; name the function to compile")
		}
		if e.Stage > StageCompute {
			bad("entry point " + strconv.Quote(e.Name) + " has stage " + strconv.Itoa(int(e.Stage)) + ", which is not StageVertex, StagePixel or StageCompute")
		}
	}
}
