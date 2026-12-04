package wgsl_test

import (
	"errors"
	"math"
	"math/rand"
	"strconv"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/wgsl"
)

func init() {
	modCases = append(modCases, modCase{"do_while", func(x *tb) *ir.Module {
		ts := x.ts
		out := x.buf("out", 0, 0, ts.U32, 4)
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		entry := f.Blocks[0]
		head, body, cont, exit := b.NewBlock("head"), b.NewBlock("body"), b.NewBlock("cont"), b.NewBlock("exit")
		b.SetBlock(entry)
		k := b.Alloca(ts.U32, "k")
		s := b.Alloca(ts.U32, "s")
		b.Store(k, x.u(0))
		b.Store(s, x.u(0))
		id := b.Extract(b.Load(gid), 0)
		b.Br(head)
		b.SetBlock(head)
		b.Loop(exit, cont, ir.HintNone)
		b.Br(body)
		b.SetBlock(body)
		k1 := b.Bin(ir.OpAdd, b.Load(k), x.u(1))
		b.Store(k, k1)
		b.Store(s, b.Bin(ir.OpAdd, b.Load(s), k1))
		b.CondBr(b.Bin(ir.OpLt, k1, b.Bin(ir.OpAdd, id, x.u(3))), cont, exit)
		b.SetBlock(cont)
		b.Br(head)
		b.SetBlock(exit)
		b.Store(b.Chain(out, x.i(0), x.i(0)), b.Load(s))
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}})
}

func TestDoWhileBreakIf(t *testing.T) {
	for _, c := range modCases {
		if c.name != "do_while" {
			continue
		}
		res, err := wgslEmit(c.build(newTB(t)), wgsl.Options{})
		if err != nil {
			t.Fatal(err)
		}
		for _, want := range []string{"loop {", "continuing {", "break if "} {
			if !strings.Contains(string(res.Text), want) {
				t.Errorf("missing %q in\n%s", want, res.Text)
			}
		}
	}
}

// refusal builds a module around one construct and checks WGSL refuses it with OSH5202 at the line.
func TestRefusals(t *testing.T) {
	type tc struct {
		name  string
		build func(x *tb) *ir.Module
		lines []int
	}
	computeWith := func(body func(x *tb, b *ir.Builder)) func(x *tb) *ir.Module {
		return func(x *tb) *ir.Module {
			f := x.fn("main", x.ts.Void)
			body(x, x.b)
			x.b.Ret(nil)
			x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
			return x.done()
		}
	}
	cases := []tc{
		{"double", computeWith(func(x *tb, b *ir.Builder) {
			b.Pos = ir.Pos{Line: 7, Col: 3}
			d := b.Convert(x.ts.F64, x.f(1))
			b.Bin(ir.OpMul, d, d)
		}), []int{7}},
		{"int64", computeWith(func(x *tb, b *ir.Builder) {
			b.Pos = ir.Pos{Line: 9, Col: 1}
			b.Convert(x.ts.U64, x.u(1))
		}), []int{9}},
		{"resource array", func(x *tb) *ir.Module {
			img := x.ts.Image(ir.ImageDesc{Sampled: x.ts.F32, Dim: ir.Dim2D})
			g := x.m.AddGlobal("Tex", ir.SpaceUniformConstant, x.ts.Array(img, 4, 0))
			g.Pos = ir.Pos{Line: 2, Col: 1}
			g.Set, g.Binding = 0, 0
			f := x.fn("main", x.ts.Void)
			x.b.Chain(g, x.i(1))
			x.b.Ret(nil)
			x.m.AddEntry("main", ir.StageCompute, f)
			return x.done()
		}, []int{2}},
		{"buffer texture", func(x *tb) *ir.Module {
			img := x.ts.Image(ir.ImageDesc{Sampled: x.ts.F32, Dim: ir.DimBuffer})
			g := x.m.AddGlobal("TB", ir.SpaceUniformConstant, img)
			g.Set, g.Binding = 0, 0
			g.Pos = ir.Pos{Line: 4, Col: 1}
			f := x.fn("main", x.ts.Void)
			x.b.Inst(ir.OpTexQueryLevels, 0, nil, nil, g)
			x.b.Ret(nil)
			x.m.AddEntry("main", ir.StageCompute, f)
			return x.done()
		}, []int{4}},
		{"1d array texture", func(x *tb) *ir.Module {
			img := x.ts.Image(ir.ImageDesc{Sampled: x.ts.F32, Dim: ir.Dim1D, Arrayed: true})
			g := x.m.AddGlobal("T1A", ir.SpaceUniformConstant, img)
			g.Set, g.Binding = 0, 0
			g.Pos = ir.Pos{Line: 3, Col: 1}
			f := x.fn("main", x.ts.Void)
			x.b.Inst(ir.OpTexQueryLevels, 0, nil, nil, g)
			x.b.Ret(nil)
			x.m.AddEntry("main", ir.StageCompute, f)
			return x.done()
		}, []int{3}},
		{"storage texture without format", func(x *tb) *ir.Module {
			img := x.ts.Image(ir.ImageDesc{Sampled: x.ts.F32, Dim: ir.Dim2D, Storage: true})
			g := x.m.AddGlobal("T", ir.SpaceUniformConstant, img)
			g.Set, g.Binding = 0, 0
			g.Pos = ir.Pos{Line: 2, Col: 1}
			f := x.fn("main", x.ts.Void)
			xy := x.b.Construct(x.vec(x.ts.I32, 2), x.i(0), x.i(0))
			x.b.Inst(ir.OpTexStore, 0, nil, nil, g, xy, x.b.Construct(x.vec(x.ts.F32, 4), x.f(1)))
			x.b.Ret(nil)
			x.m.AddEntry("main", ir.StageCompute, f)
			return x.done()
		}, []int{2}},
		{"storage texture read-write", func(x *tb) *ir.Module {
			img := x.ts.Image(ir.ImageDesc{Sampled: x.ts.F32, Dim: ir.Dim2D, Storage: true, Format: "rgba8"})
			g := x.m.AddGlobal("T", ir.SpaceUniformConstant, img)
			g.Set, g.Binding = 0, 0
			g.Pos = ir.Pos{Line: 2, Col: 1}
			f := x.fn("main", x.ts.Void)
			xy := x.b.Construct(x.vec(x.ts.I32, 2), x.i(0), x.i(0))
			v := x.b.Inst(ir.OpTexLoad, 0, nil, nil, g, xy)
			x.b.Inst(ir.OpTexStore, 0, nil, nil, g, xy, v)
			x.b.Ret(nil)
			x.m.AddEntry("main", ir.StageCompute, f)
			return x.done()
		}, []int{2}},
		{"clip distance", func(x *tb) *ir.Module {
			sv := x.builtin("sv", ir.SpaceOutput, x.vec(x.ts.F32, 4), ir.BuiltInPosition)
			cd := x.builtin("cd", ir.SpaceOutput, x.ts.Array(x.ts.F32, 1, 0), ir.BuiltInClipDistance)
			cd.Pos = ir.Pos{Line: 3, Col: 1}
			f := x.fn("vs", x.ts.Void)
			x.b.Store(sv, x.b.Construct(x.vec(x.ts.F32, 4), x.f(0)))
			x.b.Store(x.b.Chain(cd, x.i(0)), x.f(0))
			x.b.Ret(nil)
			x.m.AddEntry("vs", ir.StageVertex, f)
			return x.done()
		}, []int{3}},
		{"wave in vertex", func(x *tb) *ir.Module {
			sv := x.builtin("sv", ir.SpaceOutput, x.vec(x.ts.F32, 4), ir.BuiltInPosition)
			f := x.fn("vs", x.ts.Void)
			x.b.Pos = ir.Pos{Line: 5, Col: 1}
			w := x.b.Wave(ir.WaveSum, x.f(1))
			x.b.Store(sv, x.b.Construct(x.vec(x.ts.F32, 4), w))
			x.b.Ret(nil)
			x.m.AddEntry("vs", ir.StageVertex, f)
			return x.done()
		}, []int{5}},
		{"bool stage output", func(x *tb) *ir.Module {
			sv := x.builtin("sv", ir.SpaceOutput, x.vec(x.ts.F32, 4), ir.BuiltInPosition)
			fl := x.out("flag", x.ts.Bool, 0)
			fl.Pos = ir.Pos{Line: 2, Col: 1}
			f := x.fn("vs", x.ts.Void)
			x.b.Store(sv, x.b.Construct(x.vec(x.ts.F32, 4), x.f(1)))
			x.b.Store(fl, x.m.Bool(true))
			x.b.Ret(nil)
			x.m.AddEntry("vs", ir.StageVertex, f)
			return x.done()
		}, []int{2}},
		{"large specialization id", func(x *tb) *ir.Module {
			s := x.m.AddSpec(70000, "BIG", x.ts.U32, 1)
			out := x.buf("out", 0, 0, x.ts.U32, 4)
			f := x.fn("main", x.ts.Void)
			x.b.Store(x.b.Chain(out, x.i(0), x.i(0)), s)
			x.b.Ret(nil)
			x.m.AddEntry("main", ir.StageCompute, f)
			return x.done()
		}, []int{0}},
		{"cooperative matrix", computeWith(func(x *tb, b *ir.Builder) {
			b.Pos = ir.Pos{Line: 4, Col: 1}
			b.Construct(x.ts.Coop(x.ts.F32, 16, 16, ir.CoopAcc), x.f(0))
		}), []int{4}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			m := c.build(newTB(t))
			_, err := wgslEmit(m, wgsl.Options{})
			var we *wgsl.Error
			if !errors.Is(err, wgsl.ErrUnsupported) || !errors.As(err, &we) {
				t.Fatalf("want a refusal, got %v", err)
			}
			if len(wgslRefusals(we)) != len(c.lines) {
				t.Fatalf("diagnostics %v, want lines %v", wgslRefusals(we), c.lines)
			}
			for i, d := range wgslRefusals(we) {
				if d.Code != "OSH5202" || d.Span.Line != c.lines[i] || d.Message == "" {
					t.Errorf("diagnostic %d = %+v, want OSH5202 at line %d", i, d, c.lines[i])
				}
			}
		})
	}
}

func TestPreciseWarnsOnce(t *testing.T) {
	x := newTB(t)
	out := x.buf("out", 0, 0, x.ts.F32, 4)
	f := x.fn("main", x.ts.Void)
	x.b.Pos = ir.Pos{Line: 6, Col: 2}
	a := x.b.Bin(ir.OpMul, x.f(2), x.f(3))
	a.Precise = true
	x.b.Pos = ir.Pos{Line: 7, Col: 2}
	c := x.b.Bin(ir.OpAdd, a, x.f(1))
	c.Precise = true
	x.b.Store(x.b.Chain(out, x.i(0), x.i(0)), c)
	x.b.Ret(nil)
	x.m.AddEntry("main", ir.StageCompute, f)
	res, err := wgslEmit(x.done(), wgsl.Options{})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Warnings) != 1 || res.Warnings[0].Code != "OSH5205" || res.Warnings[0].Span.Line != 6 {
		t.Fatalf("warnings = %+v", res.Warnings)
	}
}

func TestEntryNames(t *testing.T) {
	for in, want := range map[string]string{
		"CSMain": "CSMain", "loop": "loop_", "vec3": "vec3_", "array": "array_", "My_Entry": "My_Entry", "a-b": "a_b", "9lives": "n9lives",
		"v12": "v12_", "texture_2d": "texture_2d_", "mat4x4f": "mat4x4f_", "select": "select_", "main": "main", "": "n", "__x": "_x",
	} {
		if got := wgsl.EntryFunctionName(in); got != want {
			t.Errorf("EntryFunctionName(%q) = %q, want %q", in, got, want)
		}
	}
}

// Source names that look like the emitter's own, or collide with each other, still give a valid module.
func TestNameCollisions(t *testing.T) {
	x := newTB(t)
	ts := x.ts
	a := x.buf("v1", 0, 0, ts.U32, 4)
	b := x.buf("p2", 0, 1, ts.U32, 4)
	c := x.buf("const_bits_7fc00000", 0, 2, ts.F32, 4)
	st := x.lay("v1", 4, ir.Member{Name: "x", Type: ts.F32, Offset: 0}, ir.Member{Name: "x", Type: ts.F32, Offset: 4})
	_ = st
	f := x.fn("main", ts.Void)
	l := x.b.Alloca(ts.F32, "v1")
	x.b.Store(l, x.m.ScalarConst(ts.F32, 0x7fc00000))
	x.b.Store(x.b.Chain(a, x.i(0), x.i(0)), x.u(1))
	x.b.Store(x.b.Chain(b, x.i(0), x.i(0)), x.u(2))
	x.b.Store(x.b.Chain(c, x.i(0), x.i(0)), x.b.Load(l))
	x.b.Ret(nil)
	x.m.AddEntry("main", ir.StageCompute, f)
	res, err := wgslEmit(x.done(), wgsl.Options{})
	if err != nil {
		t.Fatal(err)
	}
	naga(t, "collisions", string(res.Text))
	seen := map[string]bool{}
	for _, l := range strings.Split(string(res.Text), "\n") {
		if i := strings.Index(l, "> "); i >= 0 && strings.Contains(l, " var<") {
			name := strings.Split(l[i+2:], ":")[0]
			if seen[name] {
				t.Errorf("duplicate declaration %s in\n%s", name, res.Text)
			}
			seen[name] = true
		}
	}
}

func TestFloatLiterals(t *testing.T) {
	x := newTB(t)
	out := x.buf("out", 0, 0, x.ts.F32, 4)
	f := x.fn("main", x.ts.Void)
	bits := []uint32{0x3dcccccd, 0x4b800000, 0x7f7fffff, 0xff7fffff, 0x00800000, 0x00000001, 0x80000000, 0x7fc00000, 0x7f800000, 0xff800000, math.Float32bits(123456.789), 0x3f800000, 0}
	for i, b := range bits {
		x.b.Store(x.b.Chain(out, x.i(0), x.i(int32(i))), x.m.ScalarConst(x.ts.F32, uint64(b)))
	}
	x.b.Ret(nil)
	x.m.AddEntry("main", ir.StageCompute, f)
	res, err := wgslEmit(x.done(), wgsl.Options{})
	if err != nil {
		t.Fatal(err)
	}
	text := string(res.Text)
	for _, want := range []string{"(0.1f)", "(16777216.0f)", "(3.4028234663852885981170418348451692544e38f)", "(-3.4028234663852885981170418348451692544e38f)",
		"(1.1754944E-38f)", "(1E-45f)", "(123456.79f)", "(1.0f)", "(0.0f)", "bitcast<f32>(const_bits_80000000)", "bitcast<f32>(const_bits_7fc00000)",
		"var<private> const_bits_80000000: u32 = 0x80000000u;"} {
		if !strings.Contains(text, want) {
			t.Errorf("missing %q in\n%s", want, text)
		}
	}
	naga(t, "floats", text)
}

// Every finite f32 literal the emitter writes reads back as the same bits (FLT_MAX aside, which is written
// as its exact expansion and also reads back as itself).
func TestFloatLiteralRoundTrip(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	x := newTB(t)
	out := x.buf("out", 0, 0, x.ts.F32, 4)
	f := x.fn("main", x.ts.Void)
	var want []uint32
	for len(want) < 3000 {
		b := r.Uint32()
		if b&0x7fffffff >= 0x7f800000 || b == 0x80000000 {
			continue
		}
		want = append(want, b)
		x.b.Store(x.b.Chain(out, x.i(0), x.i(int32(len(want)))), x.m.ScalarConst(x.ts.F32, uint64(b)))
	}
	x.b.Ret(nil)
	x.m.AddEntry("main", ir.StageCompute, f)
	res, err := wgslEmit(x.done(), wgsl.Options{})
	if err != nil {
		t.Fatal(err)
	}
	i := 0
	for _, l := range strings.Split(string(res.Text), "\n") {
		j := strings.Index(l, "bitcast<u32>(")
		if j < 0 {
			continue
		}
		lit := strings.TrimSuffix(l[j+len("bitcast<u32>("):], ");")
		if !strings.HasSuffix(lit, "f") {
			continue
		}
		v, err := strconv.ParseFloat(strings.TrimSuffix(lit, "f"), 32)
		if err != nil {
			t.Fatalf("%q: %v", lit, err)
		}
		if got := math.Float32bits(float32(v)); got != want[i] {
			t.Fatalf("literal %q reads back as %#x, want %#x", lit, got, want[i])
		}
		i++
	}
	if i != len(want) {
		t.Fatalf("found %d literals, want %d", i, len(want))
	}
}
