package dxil

import (
	"errors"
	"fmt"
	"strings"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/ir"
)

// Codes of the errors Emit returns.
const (
	// CodeInvalid is a module the verifier rejects, an option out of range (including a shader model too low
	// for the shader) or a limit of this back end.
	CodeInvalid diag.Code = "OSH5301"
	// CodeUnsupported is a construct DXIL cannot express (or this back end does not yet).
	CodeUnsupported diag.Code = "OSH5302"
	// CodeInternal is a defect in this back end.
	CodeInternal = diag.CodeInternal
)

// ErrUnsupported is matched (errors.Is) by errors for IR constructs DXIL cannot express.
var ErrUnsupported = errors.New("dxil: unsupported construct")

// Error is a failure to emit, in the one shape every back end uses. Func names the entry point being
// emitted, if any; Pos is the HLSL position of the construct when the IR carries one. An error with Code
// CodeUnsupported matches ErrUnsupported.
type Error struct {
	// Code is the stable OSHnnnn code.
	Code diag.Code
	// Func is the function being emitted, "" when the error is not in one.
	Func string
	// Pos is the source position of the instruction.
	Pos ir.Pos
	// Msg is what the emitter could not express.
	Msg string
	all []*Error
}

// Error implements error: "dxil: file:line:col: OSHnnnn: @func: message", leaving out what is unknown.
func (e *Error) Error() string {
	var sb strings.Builder
	sb.WriteString("dxil: ")
	if e.Pos.Line != 0 {
		sb.WriteString(e.Pos.String() + ": ")
	}
	sb.WriteString(string(e.Code) + ": ")
	if e.Func != "" {
		sb.WriteString("@" + e.Func + ": ")
	}
	sb.WriteString(e.Msg)
	return sb.String()
}

// Is reports ErrUnsupported for refusals.
func (e *Error) Is(t error) bool { return t == ErrUnsupported && e.Code == CodeUnsupported }

// Refusals returns every failure found, in order: the error itself when it is the only one.
func (e *Error) Refusals() []*Error {
	if len(e.all) > 0 {
		return e.all
	}
	return []*Error{e}
}

// Options control Emit. The zero value emits every entry point at the lowest shader model that has every
// feature the shader uses, with names kept and no 16-bit types.
type Options struct {
	// EntryPoint names the only entry point to emit; "" emits all of them. Unknown names are an error.
	EntryPoint string
	// ShaderModel is the minor version of shader model 6 to target. 0 (the default) picks the lowest
	// version that has every feature the shader uses; a version too low for the shader is an error (code
	// CodeInvalid) naming the feature that needs more. Versions above 8 are an error.
	ShaderModel int
	// Enable16BitTypes allows native 16-bit types (shader model 6.2); it is the same switch as layout.Options.Enable16BitTypes and the root WithEnable16BitTypes.
	Enable16BitTypes bool
	// PixelPosition makes every pixel entry point list SV_Position (row 0, never read) in its input signature when
	// the shader does not declare it, which gives its interpolants the rows after it. Direct3D 12 links a vertex and a
	// pixel stage by the hardware registers of their semantics, and a vertex shader writes SV_Position at row 0, so a
	// pixel shader that leaves it out has every interpolant one row off and the runtime refuses the pair (DXC's
	// output has the same shape; it is why Direct3D samples declare the position in the pixel input). The zero value
	// writes what DXC does.
	PixelPosition bool
	// DropNames leaves the names of groupshared and other module-level variables out of the container.
	// Entry points, resources and types keep theirs, which the DXIL metadata needs. The zero value keeps
	// every name.
	DropNames bool
}

// Entry is one compiled entry point: a DXIL container.
type Entry struct {
	// Name is the entry point name.
	Name string
	// Stage is the entry point's pipeline stage.
	Stage ir.Stage
	// Data is the DXIL container for the entry point.
	Data []byte
	// Bindings lists the resources the entry point uses, in declaration order, with the register each got.
	Bindings []Binding
}

// Binding is the register space and register a global resource (or the push-constant block) is bound to.
// A descriptor array starts at Register.
type Binding struct {
	// Name is the resource name.
	Name string
	// Space is the register space.
	Space uint32
	// Register is the register number within the space.
	Register uint32
}

// Result is the output of Emit.
type Result struct {
	// Entries are in module order.
	Entries []Entry
}

// Emit compiles the entry points of m (or the one Options.EntryPoint names) each to its own DXIL container.
func Emit(m *ir.Module, o Options) (*Result, error) {
	if m == nil {
		return nil, &Error{Code: CodeInvalid, Msg: "nil module"}
	}
	if o.ShaderModel < 0 || o.ShaderModel > maxShaderModel {
		return nil, &Error{Code: CodeInvalid, Msg: fmt.Sprintf("shader model 6.%d is not supported (6.0 to 6.%d)", o.ShaderModel, maxShaderModel)}
	}
	var out Result
	var errs []*Error
	if o.EntryPoint != "" {
		found := false
		for _, e := range m.Entries {
			found = found || e.Name == o.EntryPoint
		}
		if !found {
			return nil, &Error{Code: CodeInvalid, Msg: fmt.Sprintf("no entry point named %q", o.EntryPoint)}
		}
	}
	for _, e := range m.Entries {
		if o.EntryPoint != "" && e.Name != o.EntryPoint {
			continue
		}
		data, binds, es := emitEntry(m, e, o)
		if len(es) > 0 {
			errs = append(errs, es...)
			continue
		}
		out.Entries = append(out.Entries, Entry{Name: e.Name, Stage: e.Stage, Data: data, Bindings: binds})
	}
	if len(errs) > 0 {
		first := *errs[0]
		if len(errs) > 1 {
			first.all = errs
		}
		return nil, &first
	}
	if len(out.Entries) == 0 {
		return nil, &Error{Code: CodeInvalid, Msg: "module has no entry points"}
	}
	return &out, nil
}

// maxShaderModel is the highest shader model 6 minor version this back end writes.
const maxShaderModel = 8
