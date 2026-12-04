package ir_test

import (
	"errors"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/ir"
)

// irSample builds a module with a laid-out buffer, a loop with a phi, a selection, a call and an entry.
func irSample(t testing.TB) *ir.Module {
	m := ir.NewModule()
	ts := m.Types
	elem := ts.Struct("Elem", []ir.Member{{Name: "v", Type: ts.F32, Offset: 0}, {Name: "m", Type: ts.Matrix(ts.F32, 2, 2), Offset: 16, RowMajor: true, MatrixStride: 16}}, true, 48)
	buf := ts.Struct("Buf", []ir.Member{{Name: "data", Type: ts.Array(elem, 0, 48), Offset: 0}}, true, 0)
	g := m.AddGlobal("buf", ir.SpaceStorage, buf)
	g.Set, g.Binding = 0, 1
	spec := m.AddSpec(7, "N", ts.U32, 4)

	sq := m.AddFunc("sq", ts.F32, &ir.Param{Name: "x", Ty: ts.F32})
	b := ir.NewBuilder(m)
	b.SetFunc(sq)
	b.SetBlock(sq.NewBlock("entry"))
	b.Ret(b.Bin(ir.OpMul, sq.Params[0], sq.Params[0]))

	main := m.AddFunc("main", ts.Void)
	b.SetFunc(main)
	entry, head, body, cont, exit := b.NewBlock("entry"), b.NewBlock("head"), b.NewBlock("body"), b.NewBlock("cont"), b.NewBlock("exit")
	b.SetBlock(entry)
	acc := b.Alloca(ts.F32, "acc")
	b.Store(acc, m.Float(0))
	b.Br(head)
	b.SetBlock(head)
	b.Loop(exit, cont, ir.HintUnroll)
	i := b.Phi(ts.U32, []*ir.Block{entry, cont}, []ir.Value{m.Uint(0), m.Uint(0)}) // patched below
	b.Br(body)
	b.SetBlock(body)
	c := b.Bin(ir.OpLt, i, spec)
	b.Selection(cont, ir.HintNone)
	b.CondBr(c, cont, exit)
	// selection merge cont is also loop continue; use a separate merge for clarity
	b.SetBlock(cont)
	next := b.Bin(ir.OpAdd, i, m.Uint(1))
	b.Br(head)
	i.Args[1] = next
	b.SetBlock(exit)
	p := b.Chain(g, m.Int(0), i)
	_ = p
	b.Ret(nil)
	return m
}

func TestBuilderErrorsAreRecorded(t *testing.T) {
	m := ir.NewModule()
	f := m.AddFunc("f", m.Types.Void)
	b := ir.NewBuilder(m)
	b.SetFunc(f)
	b.SetBlock(f.NewBlock("e"))
	b.Bin(ir.OpAdd, m.Int(1), m.Float(1))
	if b.Err() == nil || !strings.Contains(b.Err().Error(), "operands differ") {
		t.Fatalf("err = %v", b.Err())
	}
}

func TestRoundTrip(t *testing.T) {
	m := ir.NewModule()
	ts := m.Types
	st := ts.Struct("S", []ir.Member{{Name: "a", Type: ts.F32, Offset: 0}, {Name: "b", Type: ts.Vector(ts.F32, 3), Offset: 16}}, true, 32)
	pt := ts.Struct("S", []ir.Member{{Name: "a", Type: ts.F32}, {Name: "b", Type: ts.Vector(ts.F32, 3)}}, false, 0)
	if st == pt || st.Plain() != pt {
		t.Fatalf("laid-out and plain twins must differ and link: %v %v", st, pt)
	}
	cb := m.AddGlobal("cb", ir.SpaceUniform, st)
	cb.Set, cb.Binding = 2, 3
	tex := m.AddGlobal("tex", ir.SpaceUniformConstant, ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.Dim2D}))
	tex.Set, tex.Binding = 0, 0
	smp := m.AddGlobal("smp", ir.SpaceUniformConstant, ts.Sampler(false))
	smp.Set, smp.Binding = 0, 1
	pos := m.AddGlobal("pos", ir.SpaceOutput, ts.Vector(ts.F32, 4))
	pos.BuiltIn = ir.BuiltInPosition
	uv := m.AddGlobal("uv", ir.SpaceInput, ts.Vector(ts.F32, 2))
	uv.Location, uv.Flat = 0, true
	col := m.AddGlobal("col", ir.SpaceOutput, ts.Vector(ts.F32, 4))
	col.Location = 0
	f := m.AddFunc("ps", ts.Void)
	b := ir.NewBuilder(m)
	b.SetFunc(f)
	b.SetBlock(f.NewBlock("entry"))
	uvv := b.Load(uv)
	s := b.Inst(ir.OpTexSample, 0, nil, []int64{1, 1}, tex, smp, uvv)
	ld := b.Load(cb)
	x := b.Extract(ld, 0)
	scaled := b.Bin(ir.OpMul, s, x)
	scaled.Precise = true
	b.Store(col, scaled)
	b.Intrinsic(ir.IntrFloor, uvv)
	b.Ret(nil)
	if b.Err() != nil {
		t.Fatal(b.Err())
	}
	m.AddEntry("ps", ir.StageFragment, f)
	if err := ir.Verify(m); err != nil {
		t.Fatalf("verify: %v\n%s", err, ir.Print(m))
	}
	text := ir.Print(m)
	m2, err := ir.Parse([]byte(text))
	if err != nil {
		t.Fatalf("parse: %v\n%s", err, text)
	}
	if err := ir.Verify(m2); err != nil {
		t.Fatalf("verify parsed: %v", err)
	}
	if text2 := ir.Print(m2); text2 != text {
		t.Fatalf("round trip differs:\n%s\n---\n%s", text, text2)
	}
}

func TestSampleModuleVerifiesOrReportsPositions(t *testing.T) {
	m := irSample(t)
	err := ir.Verify(m)
	// the sample deliberately uses cont as merge and continue: the verifier must say so, with a position
	var ve *ir.VerifyError
	if !errors.As(err, &ve) {
		t.Fatalf("want a *VerifyError, got %v", err)
	}
	found := false
	for _, e := range ve.Errors {
		if e.Func == "main" && e.Block >= 0 && strings.Contains(e.Msg, "merge") {
			found = true
		}
	}
	if !found {
		t.Fatalf("no positioned merge error in %v", err)
	}
}

func TestVerifyRejects(t *testing.T) {
	type tc struct {
		name, want string
		build      func(m *ir.Module, b *ir.Builder, f *ir.Func)
	}
	ts := func(m *ir.Module) *ir.Types { return m.Types }
	cases := []tc{
		{"no terminator", "does not end in a terminator", func(m *ir.Module, b *ir.Builder, f *ir.Func) {
			b.Bin(ir.OpAdd, m.Int(1), m.Int(2))
		}},
		{"terminator not last", "is not last", func(m *ir.Module, b *ir.Builder, f *ir.Func) {
			b.Ret(nil)
			b.Ret(nil)
		}},
		{"use before def", "before its definition", func(m *ir.Module, b *ir.Builder, f *ir.Func) {
			x := b.Bin(ir.OpAdd, m.Int(1), m.Int(2))
			y := b.Bin(ir.OpAdd, x, m.Int(2))
			f.Blocks[0].Insts[0], f.Blocks[0].Insts[1] = y, x
			b.Ret(nil)
		}},
		{"return mismatch", "return value does not match", func(m *ir.Module, b *ir.Builder, f *ir.Func) {
			f.Ret = ts(m).F32
			b.Ret(m.Int(1))
		}},
		{"bad load type", "has type", func(m *ir.Module, b *ir.Builder, f *ir.Func) {
			a := b.Alloca(ts(m).F32, "a")
			l := b.Load(a)
			l.Ty = ts(m).I32
			b.Ret(nil)
		}},
		{"alloca outside entry", "alloca outside the entry block", func(m *ir.Module, b *ir.Builder, f *ir.Func) {
			n := b.NewBlock("n")
			b.Br(n)
			b.SetBlock(n)
			b.Alloca(ts(m).F32, "a")
			b.Ret(nil)
		}},
		{"phi preds", "phi", func(m *ir.Module, b *ir.Builder, f *ir.Func) {
			n := b.NewBlock("n")
			b.Br(n)
			b.SetBlock(n)
			b.Phi(ts(m).I32, []*ir.Block{n}, []ir.Value{m.Int(1)})
			b.Ret(nil)
		}},
		{"branch to entry", "branch to the entry block", func(m *ir.Module, b *ir.Builder, f *ir.Func) {
			b.Br(f.Blocks[0])
		}},
		{"loop continue not back", "continue block", func(m *ir.Module, b *ir.Builder, f *ir.Func) {
			h, mg, c := b.NewBlock("h"), b.NewBlock("m"), b.NewBlock("c")
			b.Br(h)
			b.SetBlock(h)
			b.Loop(mg, c, ir.HintNone)
			b.Br(c)
			b.SetBlock(c)
			b.Br(mg)
			b.SetBlock(mg)
			b.Ret(nil)
		}},
		{"foreign operand", "another function", func(m *ir.Module, b *ir.Builder, f *ir.Func) {
			g := m.AddFunc("g", ts(m).Void)
			b2 := ir.NewBuilder(m)
			b2.SetFunc(g)
			b2.SetBlock(g.NewBlock("e"))
			x := b2.Bin(ir.OpAdd, m.Int(1), m.Int(1))
			b2.Ret(nil)
			b.Bin(ir.OpAdd, x, x)
			b.Ret(nil)
		}},
		{"recursion", "recursive call", func(m *ir.Module, b *ir.Builder, f *ir.Func) {
			b.Call(f)
			b.Ret(nil)
		}},
		{"nil operand", "nil", func(m *ir.Module, b *ir.Builder, f *ir.Func) {
			var c *ir.Const
			b.Inst(ir.OpNeg, 0, nil, nil, c)
			b.Ret(nil)
		}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			m := ir.NewModule()
			f := m.AddFunc("f", m.Types.Void)
			b := ir.NewBuilder(m)
			b.SetFunc(f)
			b.SetBlock(f.NewBlock("entry"))
			c.build(m, b, f)
			err := ir.Verify(m)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("want error containing %q, got %v", c.want, err)
			}
		})
	}
}

func TestVerifyGlobalsAndLayout(t *testing.T) {
	m := ir.NewModule()
	ts := m.Types
	bad := ts.Struct("B", []ir.Member{{Name: "a", Type: ts.Vector(ts.F32, 4), Offset: 0}, {Name: "b", Type: ts.F32, Offset: 8}}, true, 16)
	g := m.AddGlobal("b", ir.SpaceUniform, bad)
	g.Set, g.Binding = 0, 0
	plain := m.AddGlobal("p", ir.SpacePrivate, ts.Struct("P", []ir.Member{{Name: "a", Type: ts.F32, Offset: 0}}, true, 4))
	_ = plain
	m.AddGlobal("loose", ir.SpaceStorage, ts.F32)
	err := ir.Verify(m)
	if err == nil {
		t.Fatal("want errors")
	}
	for _, want := range []string{"overlaps", "cannot have an explicit layout", "must hold a struct", "set and a binding"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("missing %q in\n%v", want, err)
		}
	}
}

func TestVerifyLimitsAndBoundedWork(t *testing.T) {
	// A long straight-line chain of blocks with many uses must verify in linear time (constant-time dominance).
	m := ir.NewModule()
	f := m.AddFunc("f", m.Types.Void)
	b := ir.NewBuilder(m)
	b.SetFunc(f)
	b.SetBlock(f.NewBlock("e"))
	x := b.Bin(ir.OpAdd, m.Int(1), m.Int(2))
	const n = 20000
	for i := 0; i < n; i++ {
		nb := b.NewBlock("b")
		b.Br(nb)
		b.SetBlock(nb)
		x = b.Bin(ir.OpAdd, x, m.Int(1))
	}
	b.Ret(nil)
	if err := ir.Verify(m); err != nil {
		t.Fatal(err)
	}
	err := ir.VerifyWith(m, ir.Limits{MaxInsts: 100})
	if !errors.Is(err, ir.ErrTooLarge) {
		t.Fatalf("want ErrTooLarge, got %v", err)
	}
	// errors are capped
	m2 := ir.NewModule()
	f2 := m2.AddFunc("f", m2.Types.Void)
	b2 := ir.NewBuilder(m2)
	b2.SetFunc(f2)
	b2.SetBlock(f2.NewBlock("e"))
	for i := 0; i < 1000; i++ {
		b2.Bin(ir.OpAdd, m2.Int(1), m2.Float(1))
	}
	b2.Ret(nil)
	var ve *ir.VerifyError
	if err := ir.Verify(m2); !errors.As(err, &ve) || len(ve.Errors) != 100 || !ve.Truncated {
		t.Fatalf("errors not capped: %v", err)
	}
}

func TestTypeDepthIsBounded(t *testing.T) {
	ts := ir.NewTypes()
	ty := ts.F32
	for i := 0; i < ir.MaxTypeDepth+10; i++ {
		ty = ts.Array(ty, 2, 0)
	}
	if ty == ts.Invalid || ty.String() == "" {
		// bounded: eventually Invalid
	}
	if ty != ts.Invalid {
		t.Fatalf("type nesting beyond MaxTypeDepth must be refused")
	}
}

func TestParseErrors(t *testing.T) {
	for _, src := range []string{
		"func @f() -> void {\nbb0:\n  frobnicate\n}\n",
		"func @f() -> void {\nbb0:\n  ret\n",
		"var @g nowhere f32\n",
		"struct @S { a: vec(f32,9) }\n",
		"func @f() -> void {\n  ret\n}\n",
		"func @f() -> void {\nbb0:\n  %0 = add %7, %7 : i32\n  ret\n}\n",
		"var @g private array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(array(f32,2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2),2)\n",
	} {
		_, err := ir.Parse([]byte(src))
		var pe *ir.ParseError
		if !errors.As(err, &pe) || pe.Line == 0 {
			t.Errorf("Parse(%.40q) = %v, want a positioned ParseError", src, err)
		}
	}
}

func TestErrorsCarrySourcePositions(t *testing.T) {
	m := ir.NewModule()
	f := m.AddFunc("f", m.Types.Void)
	b := ir.NewBuilder(m)
	b.SetFunc(f)
	b.SetBlock(f.NewBlock("entry"))
	b.Pos = ir.Pos{File: "k.hlsl", Line: 7, Col: 3}
	b.Bin(ir.OpAdd, m.Int(1), m.Float(1))
	b.Ret(nil)
	var ve *ir.VerifyError
	err := ir.Verify(m)
	if !errors.As(err, &ve) || len(ve.Errors) != 1 || !strings.HasPrefix(ve.Errors[0].Error(), "k.hlsl:7:3: @f bb0 #0: ") {
		t.Fatalf("got %v", err)
	}
}

func TestJoinInlineSiteIsBounded(t *testing.T) {
	var chain *ir.InlineSite
	for i := 0; i < 10*ir.MaxInlineChain; i++ {
		chain = ir.JoinInlineSite(chain, &ir.InlineSite{Func: "f"})
		n := 0
		for s := chain; s != nil; s = s.Outer {
			n++
		}
		if n > ir.MaxInlineChain {
			t.Fatalf("step %d: chain of %d sites", i, n)
		}
	}
	inner := &ir.InlineSite{Func: "inner", Outer: &ir.InlineSite{Func: "mid"}}
	got := ir.JoinInlineSite(inner, &ir.InlineSite{Func: "outer"})
	if got.Func != "inner" || got.Outer.Func != "mid" || got.Outer.Outer.Func != "outer" || got.Outer.Outer.Outer != nil {
		t.Fatalf("short chains are joined in order, got %+v", got)
	}
	if inner.Outer.Outer != nil {
		t.Fatal("the input chain was modified")
	}
}
