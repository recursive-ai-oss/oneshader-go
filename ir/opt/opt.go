// Package opt optimizes ir modules. It folds constants, removes dead code, inlines calls, promotes local
// variables to SSA values and simplifies control flow, and it keeps the module verifiable and its
// structured control flow (merge and continue blocks) valid after every pass.
//
// The passes, in the order Run applies them:
//
//  1. Inlining of every call, callees first, within size limits. A callee whose only return sits outside
//     every construct is spliced in; any other callee is wrapped in a loop that runs once, where a return
//     stores its value and breaks, and a return inside an inner loop or switch also sets a flag that the
//     construct's merge block tests to keep breaking outward. Calls in a loop header block stay calls.
//  2. Per function, until nothing changes: control-flow simplification (constant branches and switches,
//     unreachable code, straight-line merging), SROA (structs and small arrays indexed by constants
//     become one variable per element), mem2reg (scalars, vectors and matrices become SSA values with
//     phi nodes), combine (constant folding and exact algebraic identities), CSE along the dominator
//     tree (pure instructions, plus loads from constant buffers, resources and stage inputs) and dead code
//     elimination (including stores to variables nobody reads).
//
// Folding is limited to results that are the same on every implementation: wrapping integer arithmetic,
// shifts inside the operand width, and float add, subtract, multiply, divide and remainder in the
// operand's own precision when operands and result are finite and normal. Division by zero, INT_MIN / -1,
// NaN, infinite or subnormal values, overflow and underflow, out-of-range conversions and transcendental
// functions are left for the GPU. Instructions marked Precise are folded but never rewritten by
// algebraic identities. Specialization constants are never folded.
//
// Run is deterministic: the same module and options give the same result.
package opt

import (
	"errors"
	"fmt"

	"recursiveai.org/go/oneshader/ir"
)

// Level selects how much Run does. The zero value is Full.
type Level uint8

// Levels.
const (
	// Full runs every pass, including inlining and CSE.
	Full Level = iota
	// Basic runs the per-function cleanups without inlining and CSE.
	Basic
	// Off leaves the module as it is.
	Off
)

// Options configure Run and Optimize. The zero value means Full with the default limits.
type Options struct {
	// Level is how much to optimise; the zero value is the full pipeline.
	Level Level
	// VerifyEachPass verifies the module after every pass and names the pass that broke it. Without it the
	// module is verified once at the end.
	VerifyEachPass bool
	// MaxInlineInsts is the largest callee, in instructions, Run inlines (default 4096).
	MaxInlineInsts int
	// MaxFuncInsts stops inlining into a function once it would exceed this many instructions (default
	// 1<<16).
	MaxFuncInsts int
	// MaxModuleInsts is how many instructions inlining may add to the whole module in all (default
	// 1<<19); calls past it stay calls.
	MaxModuleInsts int
	// MaxRounds bounds the per-function cleanup rounds (default 8).
	MaxRounds int
	// Limits bound the verifier, which Run calls on its input and output.
	Limits ir.Limits
}

func (o Options) withDefaults() Options {
	if o.MaxInlineInsts <= 0 {
		o.MaxInlineInsts = 4096
	}
	if o.MaxFuncInsts <= 0 {
		o.MaxFuncInsts = 1 << 16
	}
	if o.MaxModuleInsts <= 0 {
		o.MaxModuleInsts = 1 << 19
	}
	if o.MaxRounds <= 0 {
		o.MaxRounds = 8
	}
	return o
}

// Stats describes what Run did.
type Stats struct {
	// InstsBefore and InstsAfter count the module's instructions before and after the run.
	InstsBefore, InstsAfter int
	Inlined                 int // calls inlined
	FuncsDropped            int // functions no entry point reaches
}

// PassError reports that a pass left the module invalid. It is a bug in the optimizer; the module is
// unusable, and callers that need a fallback use Optimize, which leaves its input untouched.
type PassError struct {
	// Pass is the pass that left the module invalid.
	Pass string
	// Err is the verifier's complaint.
	Err error
}

// Error implements error: it describes what went wrong.
func (e *PassError) Error() string {
	return fmt.Sprintf("opt: pass %s left the module invalid: %v", e.Pass, e.Err)
}

// Unwrap returns the verifier's error.
func (e *PassError) Unwrap() error { return e.Err }

// ErrInvalidInput is wrapped by the error Run returns when its input does not verify.
var ErrInvalidInput = errors.New("opt: the module does not verify")

func moduleInsts(m *ir.Module) int {
	n := 0
	for _, f := range m.Funcs {
		n += instCount(f)
	}
	return n
}

// Run optimizes m in place. The module must verify; Run verifies it first and returns an error wrapping
// ErrInvalidInput if it does not. If a pass leaves the module invalid (a bug) it returns a *PassError and
// m must not be used; Optimize avoids that by working on a copy.
func Run(m *ir.Module, o Options) (Stats, error) {
	o = o.withDefaults()
	var st Stats
	if err := ir.VerifyWith(m, o.Limits); err != nil {
		return st, fmt.Errorf("%w: %w", ErrInvalidInput, err)
	}
	st.InstsBefore = moduleInsts(m)
	st.InstsAfter = st.InstsBefore
	if o.Level == Off {
		return st, nil
	}
	check := func(pass string) error {
		if !o.VerifyEachPass {
			return nil
		}
		if err := ir.VerifyWith(m, o.Limits); err != nil {
			return &PassError{pass, err}
		}
		return nil
	}
	full := o.Level == Full
	if full {
		st.Inlined = inlineModule(m, o)
		if err := check("inline"); err != nil {
			return st, err
		}
	}
	for _, f := range m.Funcs {
		for round := 0; round < o.MaxRounds; round++ {
			changed := false
			passes := []struct {
				name string
				run  func() bool
				on   bool
			}{
				{"simplifycfg", func() bool { return simplifyCFG(m, f) }, true},
				{"sroa", func() bool { return sroa(m, f) }, true},
				{"mem2reg", func() bool { return mem2reg(m, f) }, true},
				{"combine", func() bool { return combine(m, f) }, true},
				{"cse", func() bool { return cse(m, f) }, full},
				{"dce", func() bool { return dce(f) > 0 }, true},
			}
			for _, p := range passes {
				if !p.on {
					continue
				}
				if p.run() {
					changed = true
				}
				if err := check(p.name + " @" + f.Name); err != nil {
					return st, err
				}
			}
			if !changed {
				break
			}
		}
	}
	if full {
		st.FuncsDropped = dropDeadFuncs(m)
	}
	if err := ir.VerifyWith(m, o.Limits); err != nil {
		return st, &PassError{"final", err}
	}
	st.InstsAfter = moduleInsts(m)
	return st, nil
}

// Optimize optimizes a copy of m and returns it, leaving m untouched. When the optimizer fails it returns
// a nil module and the error; the caller still has m, which is what to fall back to.
func Optimize(m *ir.Module, o Options) (*ir.Module, Stats, error) {
	data, err := ir.Encode(m)
	if err != nil {
		return nil, Stats{}, fmt.Errorf("%w: %w", ErrInvalidInput, err)
	}
	c, err := ir.Decode(data)
	if err != nil {
		return nil, Stats{}, err
	}
	st, err := Run(c, o)
	if err != nil {
		return nil, st, err
	}
	return c, st, nil
}
