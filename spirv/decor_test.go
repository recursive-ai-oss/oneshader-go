package spirv_test

import (
	"encoding/binary"
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/spirv"
)

// A minimum-precision member and a value computed from it carry RelaxedPrecision, and a value loaded through a
// non-uniform descriptor index carries NonUniform on the index, the chain and the load (DXC's decorations for
// the same HLSL, which Vulkan's descriptor indexing rules ask for).
func init() {
	modCases = append(modCases, modCase{"relaxed_nonuniform", func(x *tb) *ir.Module {
		ts := x.ts
		el := x.lay("Elem", 8, ir.Member{Name: "a", Type: ts.F32, Offset: 0, Relaxed: true}, ir.Member{Name: "b", Type: ts.F32, Offset: 4})
		in := x.buf("in", 0, 0, el, 8)
		out := x.buf("out", 0, 1, ts.F32, 4)
		img := ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.Dim2D})
		heap := x.m.AddGlobal("heap", ir.SpaceUniformConstant, ts.Array(img, 0, 0))
		heap.Set, heap.Binding = 1, 0
		samps := x.m.AddGlobal("samps", ir.SpaceUniformConstant, ts.Array(ts.Sampler(false), 4, 0))
		samps.Set, samps.Binding = 1, 1
		gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
		f := x.fn("main", ts.Void)
		b := x.b
		g := b.Extract(b.Load(gid), 0)
		a := b.Load(b.Chain(in, x.i(0), x.i(0), x.i(0)))
		a.Relaxed = true
		s := b.Bin(ir.OpAdd, a, x.f(1))
		s.Relaxed = true
		ch := b.Chain(heap, g)
		ch.NonUniform = true
		sp := b.Chain(samps, x.i(1))
		uv := b.Construct(x.vec(ts.F32, 2), s, x.f(0.5))
		col := b.Inst(ir.OpTexSampleLevel, 0, nil, nil, ch, sp, uv, x.f(0))
		b.Store(b.Chain(out, x.i(0), x.i(0)), b.Extract(col, 0))
		b.Ret(nil)
		x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
		return x.done()
	}})
}

// decorations lists the (target id, decoration) pairs of OpDecorate and (type, member, decoration) triples of
// OpMemberDecorate in a module.
func decorations(bin []byte) (dec map[[2]uint32]int, mem map[[3]uint32]int) {
	dec, mem = map[[2]uint32]int{}, map[[3]uint32]int{}
	w := func(i int) uint32 { return binary.LittleEndian.Uint32(bin[4*i:]) }
	for i := 5; i < len(bin)/4; {
		n := int(w(i) >> 16)
		if n == 0 {
			break
		}
		switch w(i) & 0xffff {
		case 71: // OpDecorate
			dec[[2]uint32{w(i + 1), w(i + 2)}]++
		case 72: // OpMemberDecorate
			mem[[3]uint32{w(i + 1), w(i + 2), w(i + 3)}]++
		}
		i += n
	}
	return
}

func TestRelaxedAndNonUniformDecorations(t *testing.T) {
	var build func(*tb) *ir.Module
	for _, c := range modCases {
		if c.name == "relaxed_nonuniform" {
			build = c.build
		}
	}
	bin, err := spirv.Emit(build(newTB(t)), spirv.Options{Version: spirv.V15})
	if err != nil {
		t.Fatal(err)
	}
	dec, mem := decorations(bin)
	count := func(d uint32) (n int) {
		for k, c := range dec {
			if k[1] == d {
				n += c
			}
		}
		return
	}
	// Two relaxed values (the load and the add); the member a (index 0) of the element struct.
	if got := count(0); got != 2 {
		t.Errorf("RelaxedPrecision decorations on values: %d, want 2", got)
	}
	members := 0
	for k := range mem {
		if k[1] == 0 && k[2] == 0 {
			members++
		}
	}
	if members != 1 {
		t.Errorf("RelaxedPrecision member decorations: %d, want 1", members)
	}
	// The index (the extracted id), the access chain, the loaded image and the combined sampled image.
	if got := count(5300); got != 4 {
		t.Errorf("NonUniform decorations: %d, want 4", got)
	}
}
