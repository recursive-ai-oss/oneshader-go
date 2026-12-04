package layout_test

import (
	"errors"
	"testing"

	"recursiveai.org/go/oneshader/layout"
)

var (
	f32  = layout.Scalar(layout.Float)
	u32  = layout.Scalar(layout.UInt)
	half = layout.Scalar(layout.Half)
)

func fields(ts ...layout.Type) []layout.Field {
	var fs []layout.Field
	for i, t := range ts {
		fs = append(fs, layout.Field{Name: string(rune('a' + i)), Type: t})
	}
	return fs
}

func offsets(l *layout.Layout) []int {
	var o []int
	for _, m := range l.Members {
		o = append(o, m.Offset)
	}
	return o
}

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func mustCompute(t *testing.T, ty layout.Type, r layout.Rules, o layout.Options) *layout.Layout {
	t.Helper()
	l, err := layout.Compute(ty, r, o)
	if err != nil {
		t.Fatalf("Compute(%v): %v", ty, err)
	}
	return l
}

func TestVectorRelaxedPlacement(t *testing.T) {
	// A float after a float3 fits in the vector's last 4 bytes; a float3 after it starts a new 16-byte slot
	// (DXC's vector-relaxed rules: vectors align to their scalar unless they would straddle 16 bytes).
	s := layout.NewStruct("S", fields(layout.Vector(f32, 3), f32, layout.Vector(f32, 3)))
	for _, r := range []layout.Rules{layout.RulesConstant, layout.RulesStorage} {
		l := mustCompute(t, s, r, layout.Options{})
		if got := offsets(l); !equalInts(got, []int{0, 12, 16}) {
			t.Errorf("%v: offsets %v, want [0 12 16]", r, got)
		}
	}
	// Relaxed placement lets a float2 start at 4 after a float; a float3 that would then cross a 16-byte
	// boundary moves to the next one.
	s = layout.NewStruct("S", fields(f32, layout.Vector(f32, 2), layout.Vector(f32, 3), f32))
	l := mustCompute(t, s, layout.RulesStorage, layout.Options{})
	if got := offsets(l); !equalInts(got, []int{0, 4, 16, 28}) {
		t.Errorf("offsets %v, want [0 4 16 28]", got)
	}
}

func TestArrayStride(t *testing.T) {
	arr := layout.Array(f32, 3)
	c := mustCompute(t, arr, layout.RulesConstant, layout.Options{})
	if c.Stride != 16 {
		t.Errorf("constant float[3] stride %d, want 16", c.Stride)
	}
	s := mustCompute(t, arr, layout.RulesStorage, layout.Options{})
	if s.Stride != 4 || s.Size != 12 {
		t.Errorf("storage float[3] stride %d size %d, want 4 and 12", s.Stride, s.Size)
	}
	rt := mustCompute(t, layout.Array(f32, 0), layout.RulesStorage, layout.Options{})
	if !rt.Unsized || rt.Size != 0 {
		t.Errorf("runtime array: unsized %v size %d", rt.Unsized, rt.Size)
	}
}

func TestMatrixStride(t *testing.T) {
	m := layout.Matrix(f32, 3, 3)
	l := mustCompute(t, m, layout.RulesConstant, layout.Options{})
	if l.MatrixStride != 16 || l.Packing != layout.ColumnMajor {
		t.Errorf("float3x3: stride %d packing %v", l.MatrixStride, l.Packing)
	}
	l = mustCompute(t, layout.Matrix(f32, 2, 2), layout.RulesStorage, layout.Options{})
	if l.MatrixStride != 8 {
		t.Errorf("storage float2x2 stride %d, want 8", l.MatrixStride)
	}
	l = mustCompute(t, layout.Matrix(f32, 2, 2), layout.RulesConstant, layout.Options{})
	if l.MatrixStride != 16 {
		t.Errorf("constant float2x2 stride %d, want 16", l.MatrixStride)
	}
	// row_major stores rows: a float2x3 has two stored vectors of three floats.
	l = mustCompute(t, layout.Matrix(f32, 2, 3), layout.RulesStorage, layout.Options{DefaultMatrixPacking: layout.RowMajor})
	if l.Packing != layout.RowMajor || l.MatrixStride != 16 || l.Size != 32 {
		t.Errorf("row_major float2x3: packing %v stride %d size %d", l.Packing, l.MatrixStride, l.Size)
	}
	// A one-row or one-column matrix is a plain vector.
	l = mustCompute(t, layout.Matrix(f32, 1, 3), layout.RulesConstant, layout.Options{})
	if l.MatrixStride != 0 || l.Size != 12 {
		t.Errorf("float1x3: stride %d size %d, want 0 and 12", l.MatrixStride, l.Size)
	}
}

func TestSixteenBit(t *testing.T) {
	s := layout.NewStruct("S", fields(half, layout.Vector(half, 3), half))
	l := mustCompute(t, s, layout.RulesStorage, layout.Options{Enable16BitTypes: true})
	if got := offsets(l); !equalInts(got, []int{0, 2, 8}) || l.Size != 16 {
		t.Errorf("16-bit: offsets %v size %d, want [0 2 8] and 16 (struct size rounds up to its 16-byte alignment)", got, l.Size)
	}
	l = mustCompute(t, s, layout.RulesStorage, layout.Options{})
	if got := offsets(l); !equalInts(got, []int{0, 4, 16}) {
		t.Errorf("32-bit half: offsets %v, want [0 4 16]", got)
	}
}

func TestExplicitOffsets(t *testing.T) {
	off := 32
	fs := fields(f32, u32)
	fs[1].Offset = &off
	l := mustCompute(t, layout.NewStruct("S", fs), layout.RulesConstant, layout.Options{})
	if got := offsets(l); !equalInts(got, []int{0, 32}) {
		t.Errorf("offsets %v, want [0 32]", got)
	}
	// Two members on the same bytes are refused.
	clash := 2
	fs = fields(f32, u32)
	fs[1].Offset = &clash
	_, err := layout.Compute(layout.NewStruct("S", fs), layout.RulesConstant, layout.Options{})
	var le *layout.Error
	if !errors.As(err, &le) {
		t.Fatalf("overlapping offsets: err = %v, want *layout.Error", err)
	}
}

func TestNoLayout(t *testing.T) {
	_, err := layout.Compute(layout.NewResource(layout.Texture2D, f32, 0), layout.RulesConstant, layout.Options{})
	if !errors.Is(err, layout.ErrNoLayout) {
		t.Errorf("a texture has no buffer layout: err = %v", err)
	}
}

func TestDeterministic(t *testing.T) {
	s := layout.NewStruct("S", fields(layout.Vector(f32, 3), layout.Matrix(f32, 4, 3), layout.Array(u32, 5)))
	a := mustCompute(t, s, layout.RulesConstant, layout.Options{})
	b := mustCompute(t, s, layout.RulesConstant, layout.Options{})
	if a.Size != b.Size || !equalInts(offsets(a), offsets(b)) {
		t.Error("two runs differ")
	}
}
