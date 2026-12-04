package spirv_test

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/spirv"
)

func words(b []byte) []uint32 {
	w := make([]uint32, len(b)/4)
	for i := range w {
		w[i] = binary.LittleEndian.Uint32(b[4*i:])
	}
	return w
}

// instructions returns the opcodes of the module in order.
func opcodes(b []byte) []uint32 {
	w := words(b)[5:]
	var out []uint32
	for len(w) > 0 {
		n := int(w[0] >> 16)
		if n == 0 || n > len(w) {
			return out
		}
		out = append(out, w[0]&0xffff)
		w = w[n:]
	}
	return out
}

func twoEntries(t testing.TB) *ir.Module {
	x := newTB(t)
	ts := x.ts
	out := x.buf("out", 0, 0, ts.F32, 4)
	a := x.fn("a", ts.Void)
	x.b.Store(x.b.Chain(out, x.i(0), x.i(0)), x.f(1))
	x.b.Ret(nil)
	b := x.fn("b", ts.Void)
	x.b.Store(x.b.Chain(out, x.i(0), x.i(1)), x.f(2))
	x.b.Ret(nil)
	x.m.AddEntry("a", ir.StageCompute, a).WorkgroupSize = [3]int{1, 1, 1}
	x.m.AddEntry("b", ir.StageCompute, b).WorkgroupSize = [3]int{4, 2, 1}
	return x.done()
}

func TestHeaderAndVersions(t *testing.T) {
	m := twoEntries(t)
	for _, v := range []spirv.Version{spirv.V13, spirv.V14, spirv.V15, spirv.V16} {
		bin, err := spvEmitOf(m, spirv.Options{Version: v}, "a")
		if err != nil {
			t.Fatal(err)
		}
		w := words(bin)
		if w[0] != 0x07230203 || w[1] != uint32(v) || w[4] != 0 || w[3] == 0 {
			t.Errorf("version %#x: bad header %#x", uint32(v), w[:5])
		}
	}
	for _, bad := range []spirv.Version{1, 0x00010200, 0x00010700, 0x00010501} {
		if _, err := spirv.Emit(m, spirv.Options{Version: bad}); err == nil {
			t.Errorf("version %#x accepted", uint32(bad))
		}
	}
}

func TestEntryPointSelection(t *testing.T) {
	m := twoEntries(t)
	all, err := spirv.Emit(m, spirv.Options{})
	if err != nil {
		t.Fatal(err)
	}
	only, err := spirv.Emit(m, spirv.Options{EntryPoint: "b"})
	if err != nil {
		t.Fatal(err)
	}
	count := func(b []byte, op uint32) int {
		n := 0
		for _, o := range opcodes(b) {
			if o == op {
				n++
			}
		}
		return n
	}
	// An empty EntryPoint emits every entry point, each in a module of its own.
	if len(all.Entries) != 2 || all.Entries[0].Name != "a" || all.Entries[1].Name != "b" || len(only.Entries) != 1 {
		t.Fatalf("entries: all %d, only %d", len(all.Entries), len(only.Entries))
	}
	for _, e := range all.Entries {
		if count(e.Code, 15) != 1 {
			t.Errorf("%s: OpEntryPoint count %d, want 1", e.Name, count(e.Code, 15))
		}
		validate(t, e.Code, spirv.V15)
	}
	if !bytes.Equal(only.Entries[0].Code, all.Entries[1].Code) || only.Entries[0].Name != "b" {
		t.Errorf("selecting b gives a different module than b among all")
	}
	if !bytes.Contains(only.Entries[0].Code, []byte("b\x00")) {
		t.Errorf("selected module lacks entry name")
	}
	if _, err := spirv.Emit(m, spirv.Options{EntryPoint: "nope"}); err == nil || !strings.Contains(err.Error(), "nope") {
		t.Errorf("unknown entry point: %v", err)
	}
}

func TestDropNamesChangesOnlyNames(t *testing.T) {
	m := twoEntries(t)
	plain, _ := spvEmitOf(m, spirv.Options{DropNames: true}, "a")
	named, err := spvEmitOf(m, spirv.Options{}, "a")
	if err != nil {
		t.Fatal(err)
	}
	if len(named) <= len(plain) || bytes.Contains(plain, []byte("out_t")) || !bytes.Contains(named, []byte("out_t")) {
		t.Errorf("names: dropped %d bytes, kept %d", len(plain), len(named))
	}
}

func TestInterfaceListGrowsWithVersion(t *testing.T) {
	// Before SPIR-V 1.4 an entry point's interface lists inputs and outputs only; from 1.4 every global.
	x := newTB(t)
	ts := x.ts
	out := x.buf("out", 0, 0, ts.F32, 4)
	gid := x.builtin("gid", ir.SpaceInput, x.vec(ts.U32, 3), ir.BuiltInGlobalInvocationID)
	f := x.fn("main", ts.Void)
	g := x.b.Extract(x.b.Load(gid), 0)
	x.b.Store(x.b.Chain(out, x.i(0), g), x.f(1))
	x.b.Ret(nil)
	x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
	m := x.done()
	iface := func(v spirv.Version) int {
		bin, err := spvEmit(m, spirv.Options{Version: v})
		if err != nil {
			t.Fatal(err)
		}
		w := words(bin)[5:]
		for len(w) > 0 {
			n := int(w[0] >> 16)
			if w[0]&0xffff == 15 {
				// model, id, name ("main" + NUL = 2 words), interface...
				return n - 1 - 2 - 2
			}
			w = w[n:]
		}
		return -1
	}
	if a, b := iface(spirv.V13), iface(spirv.V14); a != 1 || b != 2 {
		t.Errorf("interface sizes: 1.3 has %d (want 1), 1.4 has %d (want 2)", a, b)
	}
}

func TestRefusals(t *testing.T) {
	x := newTB(t)
	ts := x.ts
	sub := x.m.AddGlobal("in", ir.SpaceUniformConstant, ts.Image(ir.ImageDesc{Sampled: ts.F32, Dim: ir.DimSubpass}))
	sub.Set, sub.Binding = 0, 0
	f := x.fn("ps", ts.Void)
	x.b.Inst(ir.OpTexQueryLevels, 0, nil, nil, sub)
	x.b.Ret(nil)
	x.m.AddEntry("ps", ir.StageFragment, f)
	_, err := spirv.Emit(x.done(), spirv.Options{})
	if !errors.Is(err, spirv.ErrUnsupported) {
		t.Fatalf("want ErrUnsupported, got %v", err)
	}
	var se *spirv.Error
	if !errors.As(err, &se) || se.Func != "ps" && se.Func != "" {
		t.Errorf("error type: %#v", err)
	}
}

func TestVerifyFailureIsReturned(t *testing.T) {
	m := ir.NewModule()
	f := m.AddFunc("main", m.Types.Void)
	f.NewBlock("entry") // empty block: not a valid module
	m.AddEntry("main", ir.StageCompute, f)
	_, err := spirv.Emit(m, spirv.Options{})
	var ve *ir.VerifyError
	if !errors.As(err, &ve) {
		t.Fatalf("want *ir.VerifyError, got %v", err)
	}
	if _, err := spirv.Emit(nil, spirv.Options{}); err == nil {
		t.Fatal("nil module accepted")
	}
	if _, err := spirv.Emit(ir.NewModule(), spirv.Options{}); err == nil {
		t.Fatal("module without entry points accepted")
	}
}

func TestAggregateCopyIsBounded(t *testing.T) {
	// A laid-out array of 4096 structs copied member by member would emit hundreds of thousands of
	// instructions; the emitter refuses past a budget instead of growing without bound.
	x := newTB(t)
	ts := x.ts
	v4 := x.vec(ts.F32, 4)
	el := x.lay("E", 64, ir.Member{Name: "a", Type: v4, Offset: 0}, ir.Member{Name: "b", Type: v4, Offset: 16},
		ir.Member{Name: "c", Type: v4, Offset: 32}, ir.Member{Name: "d", Type: v4, Offset: 48})
	big := x.lay("Big", 64*4096, ir.Member{Name: "list", Type: ts.Array(el, 4096, 64), Offset: 0})
	cb := x.m.AddGlobal("cb", ir.SpaceUniform, big)
	cb.Set, cb.Binding = 0, 0
	f := x.fn("main", ts.Void)
	x.b.Load(cb)
	x.b.Ret(nil)
	x.m.AddEntry("main", ir.StageCompute, f).WorkgroupSize = [3]int{1, 1, 1}
	_, err := spirv.Emit(x.done(), spirv.Options{})
	if !errors.Is(err, spirv.ErrUnsupported) {
		t.Fatalf("want a refusal, got %v", err)
	}
}

func TestLargeModuleValidates(t *testing.T) {
	m := largeModule(t, 60, 120)
	bin, err := spvEmit(m, spirv.Options{})
	if err != nil {
		t.Fatal(err)
	}
	validate(t, bin, spirv.V15)
	again, _ := spvEmit(m, spirv.Options{})
	if !bytes.Equal(bin, again) {
		t.Fatal("not deterministic")
	}
}

// spvEmit emits a module with one entry point and returns its code.
func spvEmit(m *ir.Module, opt spirv.Options) ([]byte, error) {
	res, err := spirv.Emit(m, opt)
	if err != nil {
		return nil, err
	}
	if len(res.Entries) != 1 {
		return nil, fmt.Errorf("%d entry points, want 1", len(res.Entries))
	}
	return res.Entries[0].Code, nil
}

// spvEmitOf emits the named entry point of a module and returns its code.
func spvEmitOf(m *ir.Module, opt spirv.Options, entry string) ([]byte, error) {
	opt.EntryPoint = entry
	return spvEmit(m, opt)
}
