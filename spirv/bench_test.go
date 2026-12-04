package spirv_test

import (
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/spirv"
)

// largeModule builds a compute shader with a chain of helper functions and many arithmetic, memory and
// control-flow instructions, roughly the size of a big generated kernel.
func largeModule(tb testing.TB, funcs, perFunc int) *ir.Module {
	x := newTB(tb)
	ts := x.ts
	out := x.buf("out", 0, 0, ts.F32, 4)
	var prev *ir.Func
	for i := 0; i < funcs; i++ {
		f := x.fn("f"+string(rune('a'+i%26))+itoa(i), ts.F32, &ir.Param{Name: "x", Ty: ts.F32})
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

func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	var b []byte
	for ; i > 0; i /= 10 {
		b = append([]byte{byte('0' + i%10)}, b...)
	}
	return string(b)
}

func BenchmarkEmitLarge(b *testing.B) {
	m := largeModule(b, 500, 200) // about 100k instructions
	bin, err := spirv.Emit(m, spirv.Options{})
	if err != nil {
		b.Fatal(err)
	}
	b.SetBytes(int64(len(bin)))
	b.ReportAllocs()
	for b.Loop() {
		if _, err := spirv.Emit(m, spirv.Options{}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkVerifyLarge(b *testing.B) {
	m := largeModule(b, 500, 200)
	b.ReportAllocs()
	for b.Loop() {
		if err := ir.Verify(m); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkPrintParseLarge(b *testing.B) {
	m := largeModule(b, 100, 200)
	text := ir.Print(m)
	b.SetBytes(int64(len(text)))
	b.ReportAllocs()
	for b.Loop() {
		m2, err := ir.Parse([]byte(text))
		if err != nil || ir.Print(m2) != text {
			b.Fatal("round trip", err)
		}
	}
}
