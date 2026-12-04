package opt_test

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"reflect"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/ir/opt"
	"recursiveai.org/go/oneshader/spirv"
)

const hdr = `struct @B# layout size=0 { d: array(u32,0,stride=4) @0 }
var @buf storage @B# set=0 binding=0
`

const tail = `entry compute @main = @main size=1,1,1
`

var inputs = []map[string][]uint64{
	{"buf": {1, 2, 3, 4}},
	{"buf": {7, 0, 9, 11}},
	{"buf": {0xffffffff, 5, 2, 1}},
	{"buf": {100, 3, 0, 8}},
	{"buf": {0, 0, 0, 0}},
	{"buf": {5, 12, 6, 2}},
}

func parse(t testing.TB, src string) *ir.Module {
	t.Helper()
	m, err := ir.Parse([]byte(src))
	if err != nil {
		t.Fatalf("parse: %v\n%s", err, src)
	}
	if err := ir.Verify(m); err != nil {
		t.Fatalf("input does not verify: %v\n%s", err, src)
	}
	return m
}

// validateSPIRV emits the module and runs spirv-val when $SPIRV_VAL names it.
func validateSPIRV(t testing.TB, m *ir.Module) {
	t.Helper()
	bin, err := spirv.Emit(m, spirv.Options{})
	if err != nil {
		t.Fatalf("emit: %v\n%s", err, ir.Print(m))
	}
	val := os.Getenv("SPIRV_VAL")
	if val == "" {
		return
	}
	for _, e := range bin.Entries {
		cmd := exec.Command(val, "--target-env", "vulkan1.2", "-")
		cmd.Stdin = bytes.NewReader(e.Code)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("spirv-val: %v\n%s\n%s", err, out, ir.Print(m))
		}
	}
}

// equivalent optimizes the program at the given level and checks that every input gives the same
// buffers as the original. It returns the optimized module for structural checks.
func equivalent(t *testing.T, src string, o opt.Options) *ir.Module {
	t.Helper()
	o.VerifyEachPass = true
	orig := parse(t, src)
	m := parse(t, src)
	if _, err := opt.Run(m, o); err != nil {
		t.Fatalf("opt: %v\n%s", err, ir.Print(m))
	}
	validateSPIRV(t, m)
	for i, in := range inputs {
		want, err := runModule(orig, in)
		if err != nil {
			t.Fatalf("original, input %d: %v", i, err)
		}
		got, err := runModule(m, in)
		if err != nil {
			t.Fatalf("optimized, input %d: %v\n%s", i, err, ir.Print(m))
		}
		if !reflect.DeepEqual(want, got) {
			t.Fatalf("input %d: optimized module computes different buffers\nwant %v\n got %v\n%s", i, want["buf"][:8], got["buf"][:8], ir.Print(m))
		}
	}
	// a second run changes nothing: the result is stable
	text := ir.Print(m)
	m2, err := ir.Parse([]byte(text))
	if err != nil {
		t.Fatalf("optimized module does not parse: %v", err)
	}
	if _, err := opt.Run(m2, o); err != nil {
		t.Fatal(err)
	}
	if got := ir.Print(m2); got != text {
		t.Fatalf("running twice changed the module:\n%s\n---\n%s", text, got)
	}
	return m
}

func count(m *ir.Module, op ir.Op) int {
	n := 0
	for _, f := range m.Funcs {
		for _, b := range f.Blocks {
			for _, in := range b.Insts {
				if in.Op == op {
					n++
				}
			}
		}
	}
	return n
}

func wrap(body string) string {
	return hdr + "func @main() -> void {\n" + body + "}\n" + tail
}

const loopAccumulate = `bb0: ; entry
  %0 = alloca : ptr(function,u32) ; i
  %1 = alloca : ptr(function,u32) ; acc
  %2 = chain @buf, 0:i32, 0:i32 : ptr(storage,u32)
  %3 = load %2 : u32
  store %0, 0:u32
  store %1, %3
  br -> bb1
bb1: loop merge=bb5 continue=bb4 ; head
  br -> bb2
bb2: ; check
  %4 = load %0 : u32
  %5 = lt %4, 5:u32 : bool
  condbr %5 -> bb3, bb5
bb3: ; body
  %6 = load %1 : u32
  %7 = load %0 : u32
  %8 = add %6, %7 : u32
  store %1, %8
  br -> bb4
bb4: ; cont
  %9 = load %0 : u32
  %10 = add %9, 1:u32 : u32
  store %0, %10
  br -> bb1
bb5: ; exit
  %11 = load %1 : u32
  %12 = chain @buf, 0:i32, 1:i32 : ptr(storage,u32)
  store %12, %11
  ret
`

func TestMem2RegLoop(t *testing.T) {
	m := equivalent(t, wrap(loopAccumulate), opt.Options{})
	if n := count(m, ir.OpAlloca); n != 0 {
		t.Errorf("%d allocas left", n)
	}
	if n := count(m, ir.OpPhi); n != 2 {
		t.Errorf("want 2 phis, got %d\n%s", n, ir.Print(m))
	}
	if n := count(m, ir.OpStore); n != 1 {
		t.Errorf("want only the buffer store, got %d stores", n)
	}
}

const aggregates = `bb0: ; entry
  %0 = alloca : ptr(function,@P) ; p
  %1 = alloca : ptr(function,array(u32,3)) ; arr
  %2 = alloca : ptr(function,vec(u32,4)) ; v
  %3 = chain @buf, 0:i32, 0:i32 : ptr(storage,u32)
  %4 = load %3 : u32
  %5 = chain %0, 0:i32 : ptr(function,u32)
  store %5, %4
  %6 = chain %0, 1:i32 : ptr(function,u32)
  %7 = add %4, 10:u32 : u32
  store %6, %7
  %8 = chain %1, 0:i32 : ptr(function,u32)
  store %8, %7
  %9 = chain %1, 2:i32 : ptr(function,u32)
  %10 = mul %4, 3:u32 : u32
  store %9, %10
  %11 = chain %1, 1:i32 : ptr(function,u32)
  store %11, 5:u32
  %12 = construct %4, %4, %4, %4 : vec(u32,4)
  store %2, %12
  %13 = chain %2, 2:i32 : ptr(function,u32)
  store %13, %7
  %14 = chain @buf, 0:i32, 1:i32 : ptr(storage,u32)
  %15 = load %14 : u32
  %16 = and %15, 3:u32 : u32
  %17 = chain %2, %16 : ptr(function,u32)
  store %17, 77:u32
  %18 = load %0 : @P
  %19 = extract [1] %18 : u32
  %20 = load %1 : array(u32,3)
  %21 = extract [2] %20 : u32
  %22 = load %2 : vec(u32,4)
  %23 = extract [0] %22 : u32
  %24 = extract [2] %22 : u32
  %25 = extract [3] %22 : u32
  %26 = chain @buf, 0:i32, 4:i32 : ptr(storage,u32)
  store %26, %19
  %27 = chain @buf, 0:i32, 5:i32 : ptr(storage,u32)
  store %27, %21
  %28 = chain @buf, 0:i32, 6:i32 : ptr(storage,u32)
  store %28, %23
  %29 = chain @buf, 0:i32, 7:i32 : ptr(storage,u32)
  %30 = add %24, %25 : u32
  store %29, %30
  %31 = load %11 : u32
  %32 = chain @buf, 0:i32, 8:i32 : ptr(storage,u32)
  store %32, %31
  ret
`

func TestSROAAndPartialVectorWrites(t *testing.T) {
	src := "struct @P { a: u32, b: u32 }\n" + wrap(aggregates)
	m := equivalent(t, src, opt.Options{})
	if n := count(m, ir.OpAlloca); n != 0 {
		t.Errorf("%d allocas left\n%s", n, ir.Print(m))
	}
	if n := count(m, ir.OpLoad); n != 2 {
		t.Errorf("want the two buffer reads, got %d", n)
	}
}

func TestBasicLevelKeepsCallsAndStillPromotes(t *testing.T) {
	src := hdr + `func @f(%a0: u32) -> u32 {
bb0:
  %0 = add %a0, 1:u32 : u32
  ret %0
}
func @main() -> void {
` + loopAccumulate + "}\n" + tail
	m := equivalent(t, src, opt.Options{Level: opt.Basic})
	if count(m, ir.OpAlloca) != 0 {
		t.Error("Basic did not promote")
	}
	if len(m.Funcs) != 2 {
		t.Error("Basic dropped a function")
	}
	m = equivalent(t, src, opt.Options{Level: opt.Off})
	if count(m, ir.OpAlloca) != 2 {
		t.Error("Off changed the module")
	}
	_ = fmt.Sprint
	_ = strings.Contains
}

// A split aggregate must leave the function: kept, it is split again every round and a function of a few
// instructions grew to thousands.
func TestSROARemovesWhatItSplits(t *testing.T) {
	src := "struct @A { x: u32, y: u32 }\nstruct @B { a: @A, b: @A }\nstruct @C { b: @B, c: @B }\n" + wrap(`bb0: ; entry
  %0 = alloca : ptr(function,@C) ; c
  %1 = alloca : ptr(function,@B) ; unused
  ret
`)
	m := parse(t, src)
	opt.RunPass("sroa", m)
	if err := ir.Verify(m); err != nil {
		t.Fatal(err)
	}
	// C splits into two B, each into two A, each into two u32; a B that was never used splits the same way.
	if n := count(m, ir.OpAlloca); n > 16 {
		t.Errorf("%d allocas after sroa, want at most 16\n%s", n, ir.Print(m))
	}
	for _, f := range m.Funcs {
		for _, in := range f.Blocks[0].Insts {
			if in.Op == ir.OpAlloca && in.Ty.Elem.Kind == ir.KStruct {
				t.Errorf("a struct alloca %q survived sroa", in.Name)
			}
		}
	}
}
