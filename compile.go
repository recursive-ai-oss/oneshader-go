package oneshader

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"

	"recursiveai.org/go/oneshader/internal/core"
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
	// Unit is the syntax tree of the preprocessed source; after errors it holds Bad nodes where the
	// parser recovered.
	Unit *syntax.Unit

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
	Diagnostics []Diagnostic
}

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
		case CodeIncludeDepth, CodeMacroNesting, CodePreprocessorLimit, CodeSyntaxTooDeep, CodeTooManyErrors:
			return true
		}
	}
	return false
}

// Compile compiles HLSL source. The returned Result is never nil; the error is nil when the source has no
// errors and otherwise a *DiagnosticsError listing them (match limits with errors.Is(err, ErrLimit)).
//
// In this release Compile runs the preprocessor and the parser. #include needs WithIncludeFS or
// WithIncludeResolver; without either every include is an error.
func Compile(src []byte, opts ...Option) (*Result, error) {
	c := config{name: "main.hlsl"}
	for _, o := range opts {
		o(&c)
	}
	return compile(src, &c)
}

// CompileFS compiles the file name in fsys, resolving includes in the same file system.
func CompileFS(fsys fs.FS, name string, opts ...Option) (*Result, error) {
	src, err := fs.ReadFile(fsys, name)
	if err != nil {
		d := Diagnostic{Severity: SeverityError, Code: CodeFileNotReadable,
			Message: "cannot read " + name + ": " + err.Error()}
		return &Result{Diagnostics: []Diagnostic{d}, Files: []string{name}}, &DiagnosticsError{Diagnostics: []Diagnostic{d}}
	}
	c := config{name: name, includeFS: fsys}
	for _, o := range opts {
		o(&c)
	}
	if c.includeFS == nil && c.resolver == nil {
		c.includeFS = fsys
	}
	return compile(src, &c)
}

// CompileFile compiles the file at path. Quoted includes resolve against the file's folder, then against
// the directories given by WithIncludeDirs; diagnostics name files by the paths used here, with '/'.
func CompileFile(path string, opts ...Option) (*Result, error) {
	src, err := os.ReadFile(path)
	if err != nil {
		d := Diagnostic{Severity: SeverityError, Code: CodeFileNotReadable,
			Message: "cannot read " + path + ": " + err.Error()}
		return &Result{Diagnostics: []Diagnostic{d}, Files: []string{path}}, &DiagnosticsError{Diagnostics: []Diagnostic{d}}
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
	return compile(src, &c)
}

func compile(src []byte, c *config) (*Result, error) {
	lim := c.limits.WithDefaults()
	bag := core.NewBag(lim.MaxErrors)
	res := &Result{}
	for _, t := range c.targets {
		if !t.valid() {
			bag.Add(Diagnostic{Severity: SeverityError, Code: CodeTargetNotAvailable,
				Message: "target " + strconv.Itoa(int(t)) + " is not one of TargetSPIRV, TargetMSL, TargetWGSL, TargetIR or TargetDXIL",
				Span:    Span{File: c.name, Line: 1, Column: 1}})
		} else if t != TargetSPIRV && t != TargetMSL && t != TargetWGSL && t != TargetIR && t != TargetDXIL {
			bag.Add(Diagnostic{Severity: SeverityError, Code: CodeNotImplemented,
				Message: t.String() + " output is not available yet; leave WithTargets out to check the source only",
				Span:    Span{File: c.name, Line: 1, Column: 1}})
		}
	}
	popts := preprocess.Options{Defines: c.defines, HLSLVersion: c.hlslVersion, TargetProfile: c.profile,
		SPIRV: c.spirv, SPIRVMinor: c.spirvMinor, Limits: c.limits}
	switch {
	case c.resolver != nil:
		popts.Resolver = c.resolver
	case c.includeFS != nil:
		popts.Resolver = preprocess.FSResolver(c.includeFS, c.includeDirs...)
	}
	pre := preprocess.Preprocess(c.name, src, &popts, bag)
	res.Files = pre.Files
	res.srcs = pre.Sources
	res.Unit = syntax.Parse(pre.Tokens, bag, lim.MaxNesting)
	if !bag.HasErrors() {
		res.info = sema.Check(res.Unit, bag, sema.Options{Enable16BitTypes: c.enable16, DefaultMatrixPacking: c.packing, EntryPoints: semaEntries(c.entries)})
	}
	if res.info != nil && !bag.HasErrors() {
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
	var errs []Diagnostic
	for _, d := range res.Diagnostics {
		if d.Severity == SeverityError {
			errs = append(errs, d)
		}
	}
	return res, &DiagnosticsError{Diagnostics: errs}
}

func semaEntries(eps []EntryRequest) []sema.EntryRequest {
	var out []sema.EntryRequest
	for _, e := range eps {
		out = append(out, sema.EntryRequest{Name: e.Name, Stage: sema.Stage(e.Stage)})
	}
	return out
}
