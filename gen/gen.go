// Package gen writes Go bindings for compiled HLSL: one struct per constant buffer, push-constant block,
// structured-buffer element and vertex input, laid out to the shader's byte layout; binding constants; the
// entry points as shader.Entry values; and the compiled blobs, embedded with go:embed.
//
// Output is deterministic: the same compile result and options give the same bytes. Generated code imports
// only the standard library and recursiveai.org/go/oneshader/shader. Its layout checks (Options.LayoutChecks)
// are constant expressions over unsafe.Sizeof and unsafe.Offsetof, in a file of their own that imports unsafe
// and uses no pointer.
package gen

import (
	"fmt"
	"go/token"
	"strings"

	"recursiveai.org/go/oneshader"
	"recursiveai.org/go/oneshader/diag"
)

// Options controls what Files writes.
type Options struct {
	// Package is the Go package clause of the generated files. It is required.
	Package string
	// Unexported makes every generated top-level identifier unexported, so a library can use shaders
	// without adding them to its API. The default is exported.
	Unexported bool
	// Class is the identifier prefix of every generated name. The default is the source file's name in
	// PascalCase ("ui-rect.hlsl" gives "UiRect"). It is used as written, except that the first letter is
	// upper-cased (or lower-cased with Unexported).
	Class string
	// Stem is the file name stem of the generated files ("sprite" gives sprite_shader.go). The default is
	// the source file's name without its directory and extension.
	Stem string
	// Variants, when set, generates one set of blobs per variant and a lookup table, instead of the
	// single compile result passed to Files.
	Variants *Variants
	// LayoutChecks says how the generated structs are checked against the shader's byte layout. The zero
	// value is LayoutCompile.
	LayoutChecks LayoutChecks
}

// LayoutChecks selects how generated structs are checked against the byte layout the shader demands.
type LayoutChecks uint8

// Layout check modes.
const (
	// LayoutCompile (the default) writes <stem>_shader_layout.go, constant assertions on unsafe.Sizeof and
	// unsafe.Offsetof that stop the build of the generated package when a struct is not laid out as the shader
	// demands. The file imports unsafe, for constants only.
	LayoutCompile LayoutChecks = iota
	// LayoutTest writes <stem>_shader_test.go instead, a test that checks the same sizes and offsets through
	// reflect, so the generated package imports no unsafe.
	LayoutTest
	// LayoutNone writes neither.
	LayoutNone
)

// ParseLayoutChecks returns the mode spelled "compile", "test" or "none".
func ParseLayoutChecks(s string) (LayoutChecks, bool) {
	switch s {
	case "compile":
		return LayoutCompile, true
	case "test":
		return LayoutTest, true
	case "none":
		return LayoutNone, true
	}
	return 0, false
}

// String returns the spelling ParseLayoutChecks reads.
func (c LayoutChecks) String() string {
	switch c {
	case LayoutTest:
		return "test"
	case LayoutNone:
		return "none"
	}
	return "compile"
}

// Axis is one dimension of a variant matrix: a flag when Choices is empty, otherwise a choice among
// the listed values.
type Axis struct {
	// Name is the macro the axis sets.
	Name string
	// Choices is the values the macro takes, one variant each.
	Choices []string
}

// Variant is one compile of the same source under one set of defines.
type Variant struct {
	// Name is the variant's identifier part, for example "ExtraOff_LightingPbr" or a hand-named "Day".
	Name string
	// Defines are the macros the variant compiled under, as written ("A", "B=2").
	Defines []string
	// Values holds the variant's value per axis: "0" or "1" for a flag, the choice otherwise. It is empty
	// for hand-named variants.
	Values []string
	// Result is the compile of this combination.
	Result *oneshader.Result
}

// Variants describes a file compiled many times.
type Variants struct {
	// Axes is the axes that were combined.
	Axes []Axis
	// Items holds one compile per combination, in axis order with the first axis varying slowest.
	Items []Variant
}

// File is one generated file.
type File struct {
	// Name is the file name without a directory.
	Name string
	// Data is the file contents.
	Data []byte
}

// Error is a generation failure: something in the shader that cannot be expressed in Go, or two names that
// collide. Code is an OSH diagnostic code.
type Error struct {
	// Code is the stable OSHnnnn code.
	Code diag.Code
	// Message is what is wrong and what to do about it.
	Message string
}

// Error returns "code: message".
func (e *Error) Error() string { return string(e.Code) + ": " + e.Message }

// Diagnostic codes the generator reports.
const (
	// CodeNameClash: two generated names are equal.
	CodeNameClash diag.Code = "OSH0902"
	// CodeUnsupportedMember: a buffer member has no Go form.
	CodeUnsupportedMember diag.Code = "OSH0903"
	// CodeBadResult: the result to generate from failed to compile or lacks reflection.
	CodeBadResult diag.Code = "OSH0900"
)

func errf(code diag.Code, format string, args ...any) error {
	return &Error{Code: code, Message: fmt.Sprintf(format, args...)}
}

// Files returns every file the bindings consist of: the Go source first, then the layout checks or the test
// (see Options.LayoutChecks; LayoutNone writes neither), then the blobs the source embeds, in a fixed order.
func Files(r *oneshader.Result, o Options) ([]File, error) {
	if o.Package == "" {
		return nil, errf(CodeBadResult, "Options.Package is empty")
	}
	if !token.IsIdentifier(o.Package) {
		return nil, errf(CodeBadResult, "Options.Package %q is not a Go identifier; use a name such as \"shaders\"", o.Package)
	}
	if !validClass(o.Class) {
		return nil, errf(CodeBadResult, "Options.Class %q is not usable in a Go identifier; use ASCII letters, digits and underscores, not starting with a digit", o.Class)
	}
	for i := 0; i < len(o.Stem); i++ {
		if c := o.Stem[i]; !isIdent(c) && c != '-' {
			return nil, errf(CodeBadResult, "Options.Stem %q is not a file name stem; use ASCII letters, digits, \"_\" and \"-\"", o.Stem)
		}
	}
	var units []unit
	var src string
	if o.Variants != nil {
		if len(o.Variants.Items) == 0 {
			return nil, errf(CodeBadResult, "Options.Variants has no items")
		}
		for i := range o.Variants.Items {
			v := &o.Variants.Items[i]
			units = append(units, unit{name: v.Name, res: v.Result, v: v})
		}
	} else {
		units = []unit{{res: r}}
	}
	for _, u := range units {
		if u.res == nil || u.res.Reflection == nil || !u.res.Success() {
			return nil, errf(CodeBadResult, "the shader did not compile; fix its errors before generating bindings")
		}
		if src == "" {
			src = u.res.Reflection.SourceName
		}
	}
	g := newGenerator(o, src, units)
	if err := g.run(); err != nil {
		return nil, err
	}
	return g.files(), nil
}

// ---- naming ----

// pascalName is the identifier a file or class name becomes: names with an upper-case letter keep their
// spelling with characters that cannot be in an identifier replaced by "_"; any other name is split at "_"
// and such characters and each part is capitalised ("msdf_text" gives "MsdfText"); a leading digit gets "_".
func pascalName(s string) string {
	hasUpper := false
	for i := 0; i < len(s); i++ {
		if s[i] >= 'A' && s[i] <= 'Z' {
			hasUpper = true
		}
	}
	var b strings.Builder
	if hasUpper {
		for i := 0; i < len(s); i++ {
			if isIdent(s[i]) {
				b.WriteByte(s[i])
			} else {
				b.WriteByte('_')
			}
		}
	} else {
		up := true
		for i := 0; i < len(s); i++ {
			c := s[i]
			if !isIdent(c) || c == '_' {
				up = true
				continue
			}
			if up && c >= 'a' && c <= 'z' {
				c -= 'a' - 'A'
			}
			up = false
			b.WriteByte(c)
		}
	}
	out := b.String()
	if out == "" {
		return "Shader"
	}
	if out[0] >= '0' && out[0] <= '9' {
		out = "_" + out
	}
	return out
}

func isIdent(c byte) bool {
	return c == '_' || c >= '0' && c <= '9' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z'
}

func upperFirst(s string) string {
	if s != "" && s[0] >= 'a' && s[0] <= 'z' {
		return string(s[0]-'a'+'A') + s[1:]
	}
	return s
}

func lowerFirst(s string) string {
	if s != "" && s[0] >= 'A' && s[0] <= 'Z' {
		return string(s[0]-'A'+'a') + s[1:]
	}
	return s
}

// baseStem is a path's file name without directory and extension.
func baseStem(p string) string {
	if i := strings.LastIndexAny(p, `/\`); i >= 0 {
		p = p[i+1:]
	}
	if i := strings.LastIndexByte(p, '.'); i > 0 {
		p = p[:i]
	}
	return p
}

// fileStem makes a stem safe for a Go file name: letters, digits, "_" and "-" kept, the rest "_"; the
// suffixes _test and GOOS/GOARCH names would change what the go tool does with the file, so "_" is appended.
func fileStem(s string) string {
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		c := s[i]
		if isIdent(c) || c == '-' {
			b.WriteByte(c)
		} else {
			b.WriteByte('_')
		}
	}
	out := b.String()
	if out == "" {
		out = "shader"
	}
	if out[0] == '_' || out[0] == '.' {
		out = "x" + out
	}
	return out
}

// validClass reports whether a class name is empty (derive it) or ASCII identifier characters not led by a digit.
func validClass(s string) bool {
	for i := 0; i < len(s); i++ {
		if !isIdent(s[i]) || (i == 0 && s[i] >= '0' && s[i] <= '9') {
			return false
		}
	}
	return true
}
