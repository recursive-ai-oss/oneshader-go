package dxil_test

import (
	"bytes"
	"errors"
	"testing"

	"recursiveai.org/go/oneshader/dxil"
	"recursiveai.org/go/oneshader/ir"
)

// FuzzEmit feeds arbitrary IR (text or binary form) to the DXIL back end. Whatever the module, Emit must
// return a container or an ordinary refusal, never an internal error, and must give the same bytes twice.
func FuzzEmit(f *testing.F) {
	for _, c := range modCases {
		m := c.build(newTB(f))
		f.Add([]byte(ir.Print(m)))
		if enc, err := ir.Encode(m); err == nil {
			f.Add(enc)
		}
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<15 {
			return
		}
		m, err := ir.Parse(data)
		if err != nil {
			if m, err = ir.Decode(data); err != nil {
				return
			}
		}
		if ir.Verify(m) != nil {
			return
		}
		out, err := dxil.Emit(m, dxil.Options{Enable16BitTypes: true})
		var de *dxil.Error
		if errors.As(err, &de) {
			for _, e := range de.Refusals() {
				if e.Code == dxil.CodeInternal {
					t.Fatalf("internal error: %v\n%s", e, ir.Print(m))
				}
			}
			return
		}
		again, err := dxil.Emit(m, dxil.Options{Enable16BitTypes: true})
		if err != nil || len(again.Entries) != len(out.Entries) {
			t.Fatalf("second emit differs: %v", err)
		}
		for i := range out.Entries {
			if !bytes.Equal(out.Entries[i].Data, again.Entries[i].Data) {
				t.Fatalf("entry %s is not deterministic", out.Entries[i].Name)
			}
		}
	})
}
