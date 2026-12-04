package wgsl_test

import (
	"bytes"
	"errors"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/wgsl"
)

// FuzzEmit parses mutated IR text and emits every entry point: a refusal is fine, a panic, an internal
// error or output that changes between two runs is not.
func FuzzEmit(f *testing.F) {
	for _, c := range modCases {
		f.Add([]byte(ir.Print(c.build(newTB(f)))))
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		m, err := ir.Parse(data)
		if err != nil || ir.Verify(m) != nil {
			return
		}
		for _, e := range m.Entries {
			opt := wgsl.Options{EntryPoint: e.Name}
			a, err := wgsl.Emit(m, opt)
			if err != nil {
				var we *wgsl.Error
				if !errors.As(err, &we) || len(we.Diagnostics) == 0 && strings.Contains(we.Msg, "internal error") {
					t.Fatalf("entry %s: %v", e.Name, err)
				}
				continue
			}
			b, err := wgsl.Emit(m, opt)
			if err != nil || !bytes.Equal(a.Text, b.Text) {
				t.Fatalf("entry %s: second emit differs (%v)", e.Name, err)
			}
		}
	})
}
