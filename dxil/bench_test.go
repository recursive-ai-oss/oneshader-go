package dxil_test

import (
	"bytes"
	"testing"

	"recursiveai.org/go/oneshader/dxil"
)

// BenchmarkEmit emits every hand-built module that DXIL can express, one container per iteration batch.
func BenchmarkEmit(b *testing.B) {
	var mods []modCase
	for _, c := range modCases {
		if _, no := refused[c.name]; !no {
			mods = append(mods, c)
		}
	}
	for _, c := range mods {
		out, err := emitOne(c.build(newTB(b)), dxil.Options{Enable16BitTypes: true})
		if err != nil || !bytes.HasPrefix(out, []byte("DXBC")) {
			b.Fatalf("%s: %v", c.name, err)
		}
	}
	built := make([]modCase, len(mods))
	copy(built, mods)
	b.ReportAllocs()
	for b.Loop() {
		for _, c := range built {
			m := c.build(newTB(b))
			if _, err := emitOne(m, dxil.Options{Enable16BitTypes: true}); err != nil {
				b.Fatal(err)
			}
		}
	}
}

// BenchmarkEmitCompute emits one compute module over and over, to isolate the back end from module building.
func BenchmarkEmitCompute(b *testing.B) {
	m := modCases[0].build(newTB(b))
	if out, err := emitOne(m, dxil.Options{Enable16BitTypes: true}); err != nil || !bytes.HasPrefix(out, []byte("DXBC")) {
		b.Fatalf("%v", err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := emitOne(m, dxil.Options{Enable16BitTypes: true}); err != nil {
			b.Fatal(err)
		}
	}
}
