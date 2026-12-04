package opt_test

import (
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/ir/opt"
)

// helpers shared by the inline programs: results are stored to buf[4..].
const funcSq = `func @sq(%a0: u32) -> u32 {
bb0:
  %0 = mul %a0, %a0 : u32
  %1 = add %0, 1:u32 : u32
  ret %1
}
`

const funcPick = `func @pick(%a0: u32) -> u32 {
bb0: select merge=bb3
  %0 = lt %a0, 5:u32 : bool
  condbr %0 -> bb1, bb2
bb1:
  %1 = mul %a0, 2:u32 : u32
  ret %1
bb2:
  %2 = add %a0, 100:u32 : u32
  ret %2
bb3:
  unreachable
}
`

// find: the first i below 8 with i*i >= a, or 99; the return sits inside a loop.
const funcFind = `func @find(%a0: u32) -> u32 {
bb0:
  %0 = alloca : ptr(function,u32) ; i
  store %0, 0:u32
  br -> bb1
bb1: loop merge=bb6 continue=bb5
  br -> bb2
bb2:
  %1 = load %0 : u32
  %2 = lt %1, 8:u32 : bool
  condbr %2 -> bb3, bb6
bb3: select merge=bb4
  %3 = load %0 : u32
  %4 = mul %3, %3 : u32
  %5 = ge %4, %a0 : bool
  condbr %5 -> bb7, bb4
bb4:
  br -> bb5
bb5:
  %7 = load %0 : u32
  %8 = add %7, 1:u32 : u32
  store %0, %8
  br -> bb1
bb6:
  ret 99:u32
bb7:
  %6 = load %0 : u32
  ret %6
}
`

// nested: a loop over i with a switch inside; the switch returns for one case, and the function returns
// 1000 + acc when the loop ends.
const funcNested = `func @nested(%a0: u32) -> u32 {
bb0:
  %0 = alloca : ptr(function,u32) ; i
  %1 = alloca : ptr(function,u32) ; acc
  store %0, 0:u32
  store %1, 0:u32
  br -> bb1
bb1: loop merge=bb10 continue=bb9
  br -> bb2
bb2:
  %2 = load %0 : u32
  %3 = lt %2, 6:u32 : bool
  condbr %3 -> bb3, bb10
bb3: select merge=bb8
  %4 = load %0 : u32
  %5 = and %4, 3:u32 : u32
  switch [0,1] %5 -> bb8, bb4, bb7
bb4: select merge=bb6
  %6 = load %0 : u32
  %7 = add %6, %a0 : u32
  %8 = ge %7, 14:u32 : bool
  condbr %8 -> bb5, bb6
bb5:
  %9 = load %0 : u32
  %10 = add %9, 500:u32 : u32
  ret %10
bb6:
  br -> bb8
bb7:
  %11 = load %1 : u32
  %12 = add %11, 3:u32 : u32
  store %1, %12
  br -> bb8
bb8:
  br -> bb9
bb9:
  %13 = load %0 : u32
  %14 = add %13, 1:u32 : u32
  store %0, %14
  br -> bb1
bb10:
  %15 = load %1 : u32
  %16 = add %15, 1000:u32 : u32
  ret %16
}
`

const callMain = `bb0:
  %0 = chain @buf, 0:i32, 0:i32 : ptr(storage,u32)
  %1 = load %0 : u32
  %2 = chain @buf, 0:i32, 1:i32 : ptr(storage,u32)
  %3 = load %2 : u32
  %4 = call @sq %1 : u32
  %5 = call @pick %1 : u32
  %6 = call @pick %3 : u32
  %7 = call @find %1 : u32
  %8 = call @find %3 : u32
  %9 = call @nested %1 : u32
  %10 = call @nested %3 : u32
  %11 = chain @buf, 0:i32, 4:i32 : ptr(storage,u32)
  store %11, %4
  %12 = chain @buf, 0:i32, 5:i32 : ptr(storage,u32)
  store %12, %5
  %13 = chain @buf, 0:i32, 6:i32 : ptr(storage,u32)
  store %13, %6
  %14 = chain @buf, 0:i32, 7:i32 : ptr(storage,u32)
  store %14, %7
  %15 = chain @buf, 0:i32, 8:i32 : ptr(storage,u32)
  store %15, %8
  %16 = chain @buf, 0:i32, 9:i32 : ptr(storage,u32)
  store %16, %9
  %17 = chain @buf, 0:i32, 10:i32 : ptr(storage,u32)
  store %17, %10
  ret
`

func TestInlineKinds(t *testing.T) {
	src := hdr + funcSq + funcPick + funcFind + funcNested + "func @main() -> void {\n" + callMain + "}\n" + tail
	m := equivalent(t, src, opt.Options{})
	if n := count(m, ir.OpCall); n != 0 {
		t.Errorf("%d calls left", n)
	}
	if len(m.Funcs) != 1 {
		t.Errorf("%d functions left, want only main", len(m.Funcs))
	}
}

// Calls in loops, in a loop's continue block, in a selection header and nested through another function.
func TestInlineInsideConstructs(t *testing.T) {
	src := hdr + funcSq + funcPick + funcFind + `func @twice(%a0: u32) -> u32 {
bb0:
  %0 = call @pick %a0 : u32
  %1 = call @find %0 : u32
  %2 = call @sq %1 : u32
  ret %2
}
func @main() -> void {
bb0:
  %0 = alloca : ptr(function,u32) ; i
  %1 = alloca : ptr(function,u32) ; acc
  %20 = chain @buf, 0:i32, 0:i32 : ptr(storage,u32)
  %21 = load %20 : u32
  store %0, 0:u32
  store %1, 0:u32
  br -> bb1
bb1: loop merge=bb7 continue=bb6
  br -> bb2
bb2:
  %2 = load %0 : u32
  %3 = lt %2, 4:u32 : bool
  condbr %3 -> bb3, bb7
bb3: select merge=bb5
  %4 = load %0 : u32
  %5 = add %4, %21 : u32
  %6 = call @twice %5 : u32
  %7 = gt %6, 20:u32 : bool
  condbr %7 -> bb4, bb5
bb4:
  %8 = load %1 : u32
  %9 = add %8, %6 : u32
  store %1, %9
  br -> bb5
bb5:
  br -> bb6
bb6:
  %10 = load %0 : u32
  %11 = call @sq %10 : u32
  %12 = add %11, 1:u32 : u32
  %13 = call @pick %12 : u32
  %14 = sub %13, %12 : u32
  %15 = load %1 : u32
  %16 = add %15, %14 : u32
  store %1, %16
  %17 = add %10, 1:u32 : u32
  store %0, %17
  br -> bb1
bb7:
  %18 = load %1 : u32
  %19 = chain @buf, 0:i32, 4:i32 : ptr(storage,u32)
  store %19, %18
  ret
}
` + tail
	m := equivalent(t, src, opt.Options{})
	if n := count(m, ir.OpCall); n != 0 {
		t.Errorf("%d calls left\n%s", n, ir.Print(m))
	}
}

func TestInlineRespectsLimits(t *testing.T) {
	src := hdr + funcSq + "func @main() -> void {\n" + `bb0:
  %0 = chain @buf, 0:i32, 0:i32 : ptr(storage,u32)
  %1 = load %0 : u32
  %2 = call @sq %1 : u32
  %3 = chain @buf, 0:i32, 4:i32 : ptr(storage,u32)
  store %3, %2
  ret
}
` + tail
	m := equivalent(t, src, opt.Options{MaxInlineInsts: 1})
	if count(m, ir.OpCall) != 1 || len(m.Funcs) != 2 {
		t.Errorf("callee over the limit was inlined:\n%s", ir.Print(m))
	}
}
