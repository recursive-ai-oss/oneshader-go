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
		out, err := dxil.EmitAll(m, dxil.Options{Enable16: true})
		var de *dxil.Error
		if errors.As(err, &de) {
			for _, e := range append([]*dxil.Error{de}, de.All...) {
				if e.Code == dxil.CodeInternal {
					t.Fatalf("internal error: %v\n%s", e, ir.Print(m))
				}
			}
			return
		}
		again, err := dxil.EmitAll(m, dxil.Options{Enable16: true})
		if err != nil || len(again) != len(out) {
			t.Fatalf("second emit differs: %v", err)
		}
		for i := range out {
			if !bytes.Equal(out[i].Data, again[i].Data) {
				t.Fatalf("entry %s is not deterministic", out[i].Name)
			}
		}
	})
}
