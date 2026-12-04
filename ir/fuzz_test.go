package ir_test

import (
	"math/rand/v2"
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/spirv"
)

// fuzzBase builds a module that exercises most instruction shapes, to mutate.
func fuzzBase(t testing.TB) *ir.Module {
	m := ir.NewModule()
	ts := m.Types
	st := ts.Struct("S", []ir.Member{{Name: "a", Type: ts.F32, Offset: 0}, {Name: "m", Type: ts.Matrix(ts.F32, 3, 3), Offset: 16, MatrixStride: 16}}, true, 64)
	cb := m.AddGlobal("cb", ir.SpaceUniform, st)
	cb.Set, cb.Binding = 0, 0
	buf := m.AddGlobal("buf", ir.SpaceStorage, ts.Struct("B", []ir.Member{{Name: "d", Type: ts.Array(ts.U32, 0, 4), Offset: 0}}, true, 0))
	buf.Set, buf.Binding = 0, 1
	tex := m.AddGlobal("tex", ir.SpaceUniformConstant, ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.Dim2D}))
	tex.Set, tex.Binding = 1, 0
	smp := m.AddGlobal("smp", ir.SpaceUniformConstant, ts.Sampler(false))
	smp.Set, smp.Binding = 1, 1
	sh := m.AddGlobal("sh", ir.SpaceWorkgroup, ts.Array(ts.U32, 8, 0))
	gid := m.AddGlobal("gid", ir.SpaceInput, ts.Vector(ts.U32, 3))
	gid.BuiltIn = ir.BuiltInGlobalInvocationID
	spec := m.AddSpec(1, "N", ts.U32, 3)
	h := m.AddFunc("helper", ts.F32, &ir.Param{Name: "x", Ty: ts.F32})
	b := ir.NewBuilder(m)
	b.SetFunc(h)
	b.SetBlock(h.NewBlock("e"))
	b.Ret(b.Intrinsic(ir.IntrSqrt, h.Params[0]))
	f := m.AddFunc("main", ts.Void)
	b.SetFunc(f)
	entry, head, check, body := b.NewBlock("entry"), b.NewBlock("head"), b.NewBlock("check"), b.NewBlock("body")
	then, selm, cont, exit := b.NewBlock("then"), b.NewBlock("selm"), b.NewBlock("cont"), b.NewBlock("exit")
	b.SetBlock(entry)
	g := b.Extract(b.Load(gid), 0)
	i := b.Alloca(ts.U32, "i")
	b.Store(i, m.Uint(0))
	b.Br(head)
	b.SetBlock(head)
	b.Loop(exit, cont, ir.HintNone)
	b.Br(check)
	b.SetBlock(check)
	iv := b.Load(i)
	c := b.Bin(ir.OpLt, iv, spec)
	b.CondBr(c, body, exit)
	b.SetBlock(body)
	b.Selection(selm, ir.HintNone)
	b.CondBr(b.Bin(ir.OpEq, b.Bin(ir.OpAnd, iv, m.Uint(1)), m.Uint(0)), then, selm)
	b.SetBlock(then)
	b.Br(selm)
	b.SetBlock(selm)
	b.Br(cont)
	b.SetBlock(cont)
	b.Store(i, b.Bin(ir.OpAdd, b.Load(i), m.Uint(1)))
	b.Br(head)
	b.SetBlock(exit)
	b.Store(b.Chain(sh, g), b.Load(i))
	fv := b.Call(h, b.Load(b.Chain(cb, m.Int(0))))
	s := b.Inst(ir.OpTexSample, 0, nil, nil, tex, smp, b.Construct(ts.Vector(ts.F32, 2), fv, fv))
	b.Store(b.Chain(buf, m.Int(0), g), b.Convert(ts.U32, b.Extract(s, 0)))
	b.Barrier(ir.BarrierGroupSync)
	b.Atomic(ir.AtomicAdd, b.Chain(buf, m.Int(0), m.Int(1)), g)
	b.Ret(nil)
	m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{8, 1, 1}
	return m
}

func fuzzMutate(m *ir.Module, r *rand.Rand, n int) {
	ts := m.Types
	types := []*ir.Type{ts.Void, ts.Bool, ts.I32, ts.U32, ts.F32, ts.F16, ts.F64, ts.Vector(ts.F32, 4), ts.Vector(ts.U32, 3),
		ts.Matrix(ts.F32, 3, 3), ts.Pointer(ir.SpaceFunction, ts.F32), ts.Array(ts.F32, 4, 0), ts.Sampler(true), ts.Invalid}
	var insts []*ir.Inst
	var blocks []*ir.Block
	var funcs []*ir.Func
	for _, f := range m.Funcs {
		funcs = append(funcs, f)
		for _, b := range f.Blocks {
			blocks = append(blocks, b)
			insts = append(insts, b.Insts...)
		}
	}
	var vals []ir.Value
	for _, in := range insts {
		vals = append(vals, in)
	}
	for _, g := range m.Globals {
		vals = append(vals, g)
	}
	for _, s := range m.Specs {
		vals = append(vals, s)
	}
	for _, f := range funcs {
		for _, p := range f.Params {
			vals = append(vals, p)
		}
	}
	vals = append(vals, m.Int(1), m.Uint(2), m.Float(3), m.Bool(true), m.Null(types[7]), m.Undef(ts.U32), nil, (*ir.Const)(nil))
	for k := 0; k < n; k++ {
		in := insts[r.IntN(len(insts))]
		switch r.IntN(14) {
		case 0:
			in.Op = ir.Op(r.IntN(80))
		case 1:
			in.Kind = uint8(r.IntN(40))
		case 2:
			in.Ty = types[r.IntN(len(types))]
		case 3:
			if len(in.Args) > 0 {
				in.Args[r.IntN(len(in.Args))] = vals[r.IntN(len(vals))]
			}
		case 4:
			in.Args = append(in.Args, vals[r.IntN(len(vals))])
		case 5:
			if len(in.Args) > 0 {
				in.Args = in.Args[:len(in.Args)-1]
			}
		case 6:
			if len(in.Targets) > 0 {
				in.Targets[r.IntN(len(in.Targets))] = blocks[r.IntN(len(blocks))]
			}
		case 7:
			in.Imm = append(in.Imm, int64(r.IntN(9))-2)
		case 8:
			b := blocks[r.IntN(len(blocks))]
			b.Structure = ir.Structure(r.IntN(4))
			b.Merge = blocks[r.IntN(len(blocks))]
			b.Continue = blocks[r.IntN(len(blocks))]
		case 9:
			b := blocks[r.IntN(len(blocks))]
			if len(b.Insts) > 1 {
				j := r.IntN(len(b.Insts))
				b.Insts = append(b.Insts[:j:j], b.Insts[j+1:]...)
			}
		case 10:
			b := blocks[r.IntN(len(blocks))]
			if len(b.Insts) > 0 {
				b.Insts = append(b.Insts, b.Insts[r.IntN(len(b.Insts))])
			}
		case 11:
			g := m.Globals[r.IntN(len(m.Globals))]
			g.Set, g.Binding, g.Location = r.IntN(3)-1, r.IntN(3)-1, r.IntN(3)-1
		case 12:
			in.Precise, in.NonUniform = r.IntN(2) == 0, r.IntN(2) == 0
		case 13:
			if len(in.Args) > 1 {
				a, b := r.IntN(len(in.Args)), r.IntN(len(in.Args))
				in.Args[a], in.Args[b] = in.Args[b], in.Args[a]
			}
		}
	}
}

// fuzzCheck runs every consumer of a module that must never panic, whatever the module holds.
func fuzzCheck(t *testing.T, m *ir.Module) {
	_ = ir.Print(m)
	if err := ir.Verify(m); err != nil {
		return
	}
	// A verified module prints, parses back to the same text, and either emits or is refused cleanly.
	text := ir.Print(m)
	m2, err := ir.Parse([]byte(text))
	if err != nil {
		t.Fatalf("verified module does not parse back: %v\n%s", err, text)
	}
	if text2 := ir.Print(m2); text2 != text {
		t.Fatalf("round trip changed the text:\n%s\n---\n%s", text, text2)
	}
	if err := ir.Verify(m2); err != nil {
		t.Fatalf("parsed module fails verification: %v", err)
	}
	_, _ = spirv.Emit(m, spirv.Options{})
}

func FuzzVerify(f *testing.F) {
	f.Add(uint64(1), uint64(2), uint8(0))
	f.Add(uint64(3), uint64(5), uint8(1))
	f.Add(uint64(99), uint64(7), uint8(4))
	f.Fuzz(func(t *testing.T, s1, s2 uint64, n uint8) {
		m := fuzzBase(t)
		fuzzMutate(m, rand.New(rand.NewPCG(s1, s2)), int(n%16))
		fuzzCheck(t, m)
	})
}

func FuzzParse(f *testing.F) {
	f.Add([]byte(ir.Print(fuzzBase(f))))
	f.Add([]byte(ir.Print(irSample(f))))
	f.Add([]byte("func @f() -> void {\nbb0:\n  ret\n}\nentry compute @f = @f size=1,1,1\n"))
	f.Fuzz(func(t *testing.T, data []byte) {
		m, err := ir.Parse(data)
		if err != nil {
			return
		}
		fuzzCheck(t, m)
	})
}
