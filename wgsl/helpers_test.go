package wgsl_test

import (
	"errors"
	"fmt"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/wgsl"
)

// wgslOne is the module of the only emitted entry point with the warnings of the run.
type wgslOne struct {
	wgsl.Entry
	Warnings []diag.Diagnostic
}

// wgslEmit emits a module that yields exactly one entry point.
func wgslEmit(m *ir.Module, opt wgsl.Options) (*wgslOne, error) {
	res, err := wgsl.Emit(m, opt)
	if err != nil {
		return nil, err
	}
	if len(res.Entries) != 1 {
		return nil, fmt.Errorf("%d entry points, want 1", len(res.Entries))
	}
	return &wgslOne{Entry: res.Entries[0], Warnings: res.Warnings}, nil
}

// wgslRefusals returns the refusals of err as diagnostics.
func wgslRefusals(we *wgsl.Error) []diag.Diagnostic {
	if !errors.Is(we, wgsl.ErrUnsupported) {
		return nil
	}
	var out []diag.Diagnostic
	for _, x := range we.Refusals() {
		out = append(out, diag.Diagnostic{Severity: diag.Error, Code: x.Code, Message: x.Msg,
			Span: diag.Span{File: x.Pos.File, Line: x.Pos.Line, Column: x.Pos.Col}})
	}
	return out
}
