package opt_test

import (
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/ir/opt"
)

// largeModules parses 300 generated programs (about 5 thousand functions' worth of control flow) and returns
// their encoded form, so each benchmark iteration starts from fresh, unoptimized IR.
func largeModules(b *testing.B) (blobs [][]byte, insts int) {
	b.Helper()
	for seed := uint64(1); seed <= 300; seed++ {
		m := parse(b, randomProgram(seed))
		for _, f := range m.Funcs {
			for _, blk := range f.Blocks {
				insts += len(blk.Insts)
			}
		}
		data, err := ir.Encode(m)
		if err != nil {
			b.Fatal(err)
		}
		blobs = append(blobs, data)
	}
	return blobs, insts
}

func decodeAll(b *testing.B, blobs [][]byte) []*ir.Module {
	ms := make([]*ir.Module, len(blobs))
	for i, d := range blobs {
		m, err := ir.Decode(d)
		if err != nil {
			b.Fatal(err)
		}
		ms[i] = m
	}
	return ms
}

// BenchmarkPass times each pass over the whole set; the "decode" row is the cost of making fresh modules, which
// every other row includes.
func BenchmarkPass(b *testing.B) {
	blobs, insts := largeModules(b)
	b.Run("decode", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			decodeAll(b, blobs)
		}
		b.ReportMetric(float64(insts), "insts")
	})
	for _, name := range opt.PassNames {
		b.Run(name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				for _, m := range decodeAll(b, blobs) {
					opt.RunPass(name, m)
				}
			}
		})
	}
}

// BenchmarkRun times the whole optimizer per level, after checking that the result still verifies.
func BenchmarkRun(b *testing.B) {
	blobs, _ := largeModules(b)
	for _, lv := range []struct {
		name  string
		level opt.Level
	}{{"off", opt.Off}, {"basic", opt.Basic}, {"full", opt.Full}} {
		b.Run(lv.name, func(b *testing.B) {
			for _, m := range decodeAll(b, blobs[:20]) {
				if _, err := opt.Run(m, opt.Options{Level: lv.level}); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportAllocs()
			for b.Loop() {
				for _, m := range decodeAll(b, blobs) {
					if _, err := opt.Run(m, opt.Options{Level: lv.level}); err != nil {
						b.Fatal(err)
					}
				}
			}
		})
	}
}
