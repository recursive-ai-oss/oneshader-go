package ir_test

import (
	"bytes"
	"errors"
	"math/rand/v2"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/ir"
)

func encodeSamples(t testing.TB) map[string]*ir.Module {
	out := map[string]*ir.Module{"ps": psModule(t), "base": fuzzBase(t)}
	// Mutated modules that still verify cover odd shapes; the seeds are fixed so the set is stable.
	n := 0
	for s := uint64(1); s < 400 && n < 12; s++ {
		m := fuzzBase(t)
		fuzzMutate(m, rand.New(rand.NewPCG(s, s*7)), 1+int(s%5))
		if ir.Verify(m) == nil {
			out["mut"+string(rune('a'+n))] = m
			n++
		}
	}
	return out
}

func TestEncodeRoundTrip(t *testing.T) {
	for name, m := range encodeSamples(t) {
		for _, strip := range []bool{false, true} {
			b, err := ir.EncodeWith(m, ir.EncodeOptions{StripDebug: strip})
			if err != nil {
				t.Fatalf("%s: encode: %v", name, err)
			}
			b2, _ := ir.EncodeWith(m, ir.EncodeOptions{StripDebug: strip})
			if !bytes.Equal(b, b2) {
				t.Fatalf("%s: encoding is not deterministic", name)
			}
			d, err := ir.Decode(b)
			if err != nil {
				t.Fatalf("%s: decode: %v", name, err)
			}
			if !strip && ir.Print(d) != ir.Print(m) {
				t.Fatalf("%s: print differs after round trip:\n%s\n---\n%s", name, ir.Print(m), ir.Print(d))
			}
			if strip && ir.Print(d) != ir.Print(stripped(t, m)) {
				t.Fatalf("%s: stripped print differs", name)
			}
			b3, err := ir.EncodeWith(d, ir.EncodeOptions{StripDebug: strip})
			if err != nil || !bytes.Equal(b, b3) {
				t.Fatalf("%s: decode then encode changed the bytes (err %v)", name, err)
			}
		}
	}
}

// stripped returns m as a decoded stripped module would print: the only thing Print shows that strip
// removes is nothing, so a plain decode of the stripped bytes is the reference.
func stripped(t *testing.T, m *ir.Module) *ir.Module {
	b, _ := ir.EncodeWith(m, ir.EncodeOptions{StripDebug: true})
	d, err := ir.Decode(b)
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func TestEncodeKeepsDebugInfo(t *testing.T) {
	m := psModule(t)
	b, _ := ir.Encode(m)
	d, err := ir.Decode(b)
	if err != nil {
		t.Fatal(err)
	}
	for fi, f := range m.Funcs {
		for bi, blk := range f.Blocks {
			for ii, in := range blk.Insts {
				o := d.Funcs[fi].Blocks[bi].Insts[ii]
				if o.Name != in.Name || o.Pos != in.Pos || o.Precise != in.Precise || o.NonUniform != in.NonUniform || o.Op != in.Op {
					t.Fatalf("instruction %d.%d.%d differs: %+v vs %+v", fi, bi, ii, in, o)
				}
			}
		}
	}
	s, _ := ir.EncodeWith(m, ir.EncodeOptions{StripDebug: true})
	if len(s) >= len(b) {
		t.Fatalf("stripping did not shrink the module: %d >= %d", len(s), len(b))
	}
}

func TestEncodeRefusesInvalid(t *testing.T) {
	m := psModule(t)
	m.Funcs[0].Blocks[0].Insts = nil
	if _, err := ir.Encode(m); err == nil {
		t.Fatal("encoded an invalid module")
	}
}

func TestDecodeRejects(t *testing.T) {
	good, _ := ir.Encode(psModule(t))
	if _, err := ir.Decode(nil); !errors.Is(err, ir.ErrFormat) {
		t.Fatalf("empty input: %v", err)
	}
	bad := append([]byte(nil), good...)
	bad[4] = 9
	if _, err := ir.Decode(bad); !errors.Is(err, ir.ErrVersion) {
		t.Fatalf("version: %v", err)
	}
	if _, err := ir.Decode(append(append([]byte(nil), good...), 0)); !errors.Is(err, ir.ErrFormat) {
		t.Fatalf("trailing byte: %v", err)
	}
	// every truncation must fail cleanly
	for n := 0; n < len(good); n++ {
		if _, err := ir.Decode(good[:n]); err == nil {
			t.Fatalf("truncation to %d bytes decoded", n)
		}
	}
	// a count that claims far more than the input holds must not allocate
	huge := []byte("OSIR\x01\x01\xff\xff\xff\xff\x0f")
	if _, err := ir.Decode(huge); !errors.Is(err, ir.ErrFormat) {
		t.Fatalf("huge count: %v", err)
	}
	// instruction limit
	if _, err := ir.DecodeWith(good, ir.Limits{MaxInsts: 3}); err == nil {
		t.Fatal("limit not applied")
	}
}

func TestDecodeSingleByteFlipsNeverPanic(t *testing.T) {
	good, _ := ir.Encode(fuzzBase(t))
	for i := range good {
		for _, x := range []byte{0x01, 0x80, 0xff} {
			b := append([]byte(nil), good...)
			b[i] ^= x
			m, err := ir.Decode(b)
			if err == nil {
				if _, err := ir.Encode(m); err != nil {
					t.Fatalf("decoded module does not encode: %v", err)
				}
			}
		}
	}
}

func FuzzDecode(f *testing.F) {
	for _, m := range encodeSamples(f) {
		b, _ := ir.Encode(m)
		f.Add(b)
		s, _ := ir.EncodeWith(m, ir.EncodeOptions{StripDebug: true})
		f.Add(s)
		break
	}
	b, _ := ir.Encode(psModule(f))
	f.Add(b)
	f.Fuzz(func(t *testing.T, data []byte) {
		m, err := ir.DecodeWith(data, ir.Limits{MaxInsts: 1 << 16, MaxBlocks: 1 << 12})
		if err != nil {
			return
		}
		b1, err := ir.Encode(m)
		if err != nil {
			t.Fatalf("decoded module does not encode: %v", err)
		}
		m2, err := ir.Decode(b1)
		if err != nil {
			t.Fatalf("re-encoded module does not decode: %v", err)
		}
		if ir.Print(m2) != ir.Print(m) {
			t.Fatal("print changed after a second round trip")
		}
		if b2, _ := ir.Encode(m2); !bytes.Equal(b1, b2) {
			t.Fatal("encoding is not a fixed point")
		}
	})
}

func BenchmarkEncode(b *testing.B) {
	m := fuzzBase(b)
	b.ReportAllocs()
	var n int
	for b.Loop() {
		out, _ := ir.Encode(m)
		n = len(out)
	}
	b.SetBytes(int64(n))
}

func BenchmarkDecode(b *testing.B) {
	data, _ := ir.Encode(fuzzBase(b))
	b.ReportAllocs()
	b.SetBytes(int64(len(data)))
	for b.Loop() {
		if _, err := ir.Decode(data); err != nil {
			b.Fatal(err)
		}
	}
}

// psModule is a fragment shader with a laid-out constant buffer, a texture sample, source positions and
// names.
func psModule(t testing.TB) *ir.Module {
	m := ir.NewModule()
	ts := m.Types
	st := ts.Struct("S", []ir.Member{{Name: "a", Type: ts.F32, Offset: 0}, {Name: "b", Type: ts.Vector(ts.F32, 3), Offset: 16}}, true, 32)
	cb := m.AddGlobal("cb", ir.SpaceUniform, st)
	cb.Set, cb.Binding = 2, 3
	tex := m.AddGlobal("tex", ir.SpaceUniformConstant, ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.Dim2D, Format: ""}))
	tex.Set, tex.Binding = 0, 0
	smp := m.AddGlobal("smp", ir.SpaceUniformConstant, ts.Sampler(false))
	smp.Set, smp.Binding = 0, 1
	uv := m.AddGlobal("uv", ir.SpaceInput, ts.Vector(ts.F32, 2))
	uv.Location, uv.Flat = 0, true
	col := m.AddGlobal("col", ir.SpaceOutput, ts.Vector(ts.F32, 4))
	col.Location = 0
	col.Init = m.Null(ts.Vector(ts.F32, 4))
	m.AddSpec(7, "K", ts.I32, 5)
	f := m.AddFunc("ps", ts.Void)
	b := ir.NewBuilder(m)
	b.SetFunc(f)
	b.SetBlock(f.NewBlock("entry"))
	b.Pos = ir.Pos{File: "a.hlsl", Line: 3, Col: 9}
	uvv := b.Load(uv)
	uvv.Name = "uv"
	s := b.Inst(ir.OpTexSample, 0, nil, []int64{1, 1}, tex, smp, uvv)
	x := b.Extract(b.Load(cb), 0)
	b.Pos = ir.Pos{File: "a.hlsl", Line: 4, Col: 1}
	scaled := b.Bin(ir.OpMul, s, x)
	scaled.Precise = true
	b.Store(col, scaled)
	b.Ret(nil)
	if b.Err() != nil {
		t.Fatal(b.Err())
	}
	f.Pos = ir.Pos{File: "a.hlsl", Line: 2, Col: 1}
	m.AddEntry("ps", ir.StageFragment, f).EarlyFragmentTests = true
	return m
}

func TestRelaxedFlagRoundTrips(t *testing.T) {
	m := psModule(t)
	n := 0
	for _, f := range m.Funcs {
		for _, b := range f.Blocks {
			for _, in := range b.Insts {
				if in.HasValue() && in.Ty.Kind == ir.KFloat && in.Ty.Width == 32 && n < 2 {
					in.Relaxed = true
					n++
				}
			}
		}
	}
	if n == 0 {
		t.Skip("no 32-bit float value in the sample")
	}
	want := ir.Print(m)
	if strings.Count(want, " relaxed") != n {
		t.Fatalf("printed text lacks the flag:\n%s", want)
	}
	b, err := ir.EncodeWith(m, ir.EncodeOptions{StripDebug: true})
	if err != nil {
		t.Fatal(err)
	}
	d, err := ir.Decode(b)
	if err != nil {
		t.Fatal(err)
	}
	if got := ir.Print(d); strings.Count(got, " relaxed") != n {
		t.Fatalf("the binary form dropped the flag: %d of %d", strings.Count(got, " relaxed"), n)
	}
	p, err := ir.Parse([]byte(want))
	if err != nil || ir.Print(p) != want {
		t.Fatalf("the text form does not round-trip: %v", err)
	}
}
