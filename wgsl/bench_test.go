package wgsl_test

import (
	"errors"
	"strconv"
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/spirv"
	"recursiveai.org/go/oneshader/wgsl"
)

// largeModule builds a compute shader with a chain of helper functions and many arithmetic, memory and
// control-flow instructions, roughly the size of a big generated kernel.
func largeModule(tb testing.TB, funcs, perFunc int) *ir.Module {
	x := newTB(tb)
	ts := x.ts
	out := x.buf("out", 0, 0, ts.F32, 4)
	var prev *ir.Func
	for i := 0; i < funcs; i++ {
		f := x.fn("f"+string(rune('a'+i%26))+strconv.Itoa(i), ts.F32, &ir.Param{Name: "x", Ty: ts.F32})
		b := x.b
		v := ir.Value(f.Params[0])
		for k := 0; k < perFunc; k++ {
			switch k % 4 {
			case 0:
				v = b.Bin(ir.OpAdd, v, x.f(float32(k)))
			case 1:
				v = b.Bin(ir.OpMul, v, x.f(0.5))
			case 2:
				v = b.Intrinsic(ir.IntrSqrt, b.Intrinsic(ir.IntrAbs, v))
			default:
				v = b.Select(b.Bin(ir.OpLt, v, x.f(10)), v, b.Bin(ir.OpSub, v, x.f(1)))
			}
		}
		if prev != nil {
			v = b.Call(prev, v)
		}
		b.Ret(v)
		prev = f
	}
	main := x.fn("main", ts.Void)
	x.b.Store(x.b.Chain(out, x.i(0), x.i(0)), x.b.Call(prev, x.f(1)))
	x.b.Ret(nil)
	x.m.AddEntry("main", ir.StageCompute, main).WorkgroupSize = [3]int{1, 1, 1}
	return x.done()
}

// BenchmarkEmitLarge emits about 100k instructions of arithmetic and calls as WGSL.
func BenchmarkEmitLarge(b *testing.B) {
	m := largeModule(b, 500, 200)
	res, err := wgsl.Emit(m, wgsl.Options{})
	if err != nil || len(res.Text) == 0 {
		b.Fatal("emit", err)
	}
	b.SetBytes(int64(len(res.Text)))
	b.ReportAllocs()
	for b.Loop() {
		if _, err := wgsl.Emit(m, wgsl.Options{}); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkEmitLargeSPIRV is the SPIR-V emitter on the same module, for scale.
func BenchmarkEmitLargeSPIRV(b *testing.B) {
	m := largeModule(b, 500, 200)
	b.ReportAllocs()
	for b.Loop() {
		if _, err := spirv.Emit(m, spirv.Options{}); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkEmitModules emits every hand-built module, the mix of resources, control flow and atomics the tests use.
func BenchmarkEmitModules(b *testing.B) {
	var ms []*ir.Module
	for _, c := range modCases {
		ms = append(ms, c.build(newTB(b)))
	}
	b.ReportAllocs()
	for b.Loop() {
		for _, m := range ms {
			// the refusal cases are part of the mix: refusing is work too
			for _, e := range m.Entries {
				if _, err := wgsl.Emit(m, wgsl.Options{EntryPoint: e.Name}); err != nil && !errors.Is(err, wgsl.ErrUnsupported) {
					b.Fatal(err)
				}
			}
		}
	}
}
