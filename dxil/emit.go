package dxil

import (
	"errors"
	"fmt"
	"strings"

	"recursiveai.org/go/oneshader/ir"
)

// Diagnostic codes of this back end.
const (
	// CodeInvalid is a module the verifier rejects or a limit of this back end.
	CodeInvalid = "OSH5301"
	// CodeUnsupported is a construct DXIL cannot express (or this back end does not yet).
	CodeUnsupported = "OSH5302"
	// CodeInternal is a defect in this back end.
	CodeInternal = "OSH0399"
)

// ErrUnsupported is matched (errors.Is) by errors for IR constructs DXIL cannot express.
var ErrUnsupported = errors.New("dxil: unsupported construct")

// Error is a failure to emit. Func names the entry point being emitted; Pos is the HLSL position of the
// construct when the IR carries one.
type Error struct {
	Code string
	Func string
	Pos  ir.Pos
	Msg  string
	// All lists every refusal found when there was more than one.
	All []*Error
}

func (e *Error) Error() string {
	var sb strings.Builder
	if e.Pos.Line != 0 {
		sb.WriteString(e.Pos.String() + ": ")
	}
	sb.WriteString(e.Code + ": ")
	if e.Func != "" {
		sb.WriteString("@" + e.Func + ": ")
	}
	sb.WriteString(e.Msg)
	return sb.String()
}

// Is reports ErrUnsupported for refusals.
func (e *Error) Is(t error) bool { return t == ErrUnsupported && e.Code == CodeUnsupported }

// Options control Emit.
type Options struct {
	// EntryPoint names the entry point to emit; "" emits the module's only entry point and fails when
	// there are several (use EmitAll).
	EntryPoint string
	// ShaderModel is the minor version of shader model 6 to target. 0 (the default) picks the lowest
	// version that has every feature the shader uses.
	ShaderModel int
	// Enable16 allows native 16-bit types (shader model 6.2).
	Enable16 bool
}

// Entry is one compiled entry point: a DXIL container.
type Entry struct {
	Name  string
	Stage ir.Stage
	Data  []byte
	// Bindings lists the resources the entry point uses, in declaration order, with the register each got.
	Bindings []Binding
}

// Binding is the register space and register a global resource (or the push-constant block) is bound to.
// A descriptor array starts at Register.
type Binding struct {
	Name     string
	Space    uint32
	Register uint32
}

// Emit compiles one entry point of m to a DXIL container.
func Emit(m *ir.Module, o Options) ([]byte, error) {
	es, err := EmitAll(m, o)
	if err != nil {
		return nil, err
	}
	if o.EntryPoint == "" && len(es) != 1 {
		return nil, &Error{Code: CodeInvalid, Msg: fmt.Sprintf("the module has %d entry points; name one in Options.EntryPoint or use EmitAll", len(es))}
	}
	return es[0].Data, nil
}

// EmitAll compiles every entry point (or the one Options names) to its own DXIL container, in module order.
func EmitAll(m *ir.Module, o Options) ([]Entry, error) {
	var out []Entry
	var errs []*Error
	if o.EntryPoint != "" {
		found := false
		for _, e := range m.Entries {
			found = found || e.Name == o.EntryPoint
		}
		if !found {
			return nil, &Error{Code: CodeInvalid, Msg: "no entry point named " + o.EntryPoint}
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
		out = append(out, Entry{Name: e.Name, Stage: e.Stage, Data: data, Bindings: binds})
	}
	if len(errs) > 0 {
		first := *errs[0]
		if len(errs) > 1 {
			first.All = errs
		}
		return nil, &first
	}
	if len(out) == 0 {
		return nil, &Error{Code: CodeInvalid, Msg: "the module has no entry point"}
	}
	return out, nil
}
