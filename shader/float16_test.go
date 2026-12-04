package shader

import (
	"math"
	"testing"
)

func TestFloat16RoundTripsEveryValue(t *testing.T) {
	for i := 0; i < 1<<16; i++ {
		h := Float16(i)
		f := h.Float32()
		if f != f {
			if g := Float16From(f); g.Float32() == g.Float32() {
				t.Fatalf("NaN %#04x came back as %#04x", i, uint16(g))
			}
			continue
		}
		if g := Float16From(f); g != h {
			t.Fatalf("%#04x -> %v -> %#04x", i, f, uint16(g))
		}
	}
}

// TestFloat16FromRoundsToNearestEven compares with the nearest of all 65536 halves, found by exhaustive search.
func TestFloat16FromRoundsToNearestEven(t *testing.T) {
	var finite []Float16
	for i := 0; i < 1<<16; i++ {
		if h := Float16(i); h&0x7c00 != 0x7c00 {
			finite = append(finite, h)
		}
	}
	nearest := func(x float32) Float16 {
		best, bestD := Float16(0), math.Inf(1)
		for _, h := range finite {
			d := math.Abs(float64(h.Float32()) - float64(x))
			if d < bestD || d == bestD && h&1 == 0 && best&1 == 1 {
				best, bestD = h, d
			}
		}
		return best
	}
	cases := []float32{0, 1, -1, 0.1, 65504, 65519.99, 6.1e-5, 5.96e-8, 2.98e-8, 2.9802322e-8, 3e-8, 1.0009765625, 1.00048828125, 1.0014648, 2047.5, 2048.5, -3.14159}
	for x, i := uint32(12345), 0; i < 300; i++ {
		x = x*1664525 + 1013904223
		// Spread the sample over the half range: exponents from the subnormals to just over the maximum.
		cases = append(cases, math.Float32frombits(x&0x807fffff|uint32(100+(x>>24)%34)<<23))
	}
	for _, x := range cases {
		if math.Abs(float64(x)) >= 65520 {
			continue
		}
		got, want := Float16From(x), nearest(x)
		if got.Float32() != want.Float32() {
			t.Errorf("Float16From(%v) = %#04x, want %#04x", x, uint16(got), uint16(want))
		}
	}
	if Float16From(65520).Float32() != float32(math.Inf(1)) || Float16From(float32(math.Inf(-1))).Float32() != float32(math.Inf(-1)) {
		t.Error("overflow is not infinity")
	}
	if Float16From(float32(math.NaN())).Float32() == Float16From(float32(math.NaN())).Float32() {
		t.Error("NaN is not NaN")
	}
	if Float16From(float32(math.Copysign(0, -1))) != 0x8000 {
		t.Error("negative zero lost its sign")
	}
}
