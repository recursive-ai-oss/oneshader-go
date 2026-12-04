package wgsl_test

import (
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/wgsl"
)

// doWhileContinueIR is a do-while whose body ends in "if (...) continue;": the continue jumps to the block that tests the
// loop condition, which the fall-through path reaches too.
const doWhileContinueIR = `; oneshader ir 1
struct @In_buffer# layout size=0 { data: array(u32,0,stride=4) @0 }
struct @Out_buffer# layout size=0 { data: array(u32,0,stride=4) @0 }
var @In storage @In_buffer# set=0 binding=0 nonwritable
var @Out storage @Out_buffer# set=0 binding=1
var @CSMain.id input vec(u32,3) builtin=globalinvocationid
func @CSMain(%a0: vec(u32,3)) -> void {
bb0: ; entry
  %0 = alloca : ptr(function,vec(u32,3)) ; id
  store %0, %a0
  %1 = load %0 : vec(u32,3)
  %2 = extract [0] %1 : u32
  %3 = chain @In, 0:i32, %2 : ptr(storage,u32)
  %4 = load %3 : u32
  %5 = call @DoWhileContinue %4 : u32
  %6 = load %0 : vec(u32,3)
  %7 = extract [0] %6 : u32
  %8 = chain @Out, 0:i32, %7 : ptr(storage,u32)
  store %8, %5
  ret
}
func @main.CSMain() -> void {
bb0: ; entry
  %0 = load @CSMain.id : vec(u32,3)
  call @CSMain %0 : void
  ret
}
func @DoWhileContinue(%a0: u32) -> u32 {
bb0: ; entry
  %0 = alloca : ptr(function,u32) ; x
  %1 = alloca : ptr(function,u32) ; n
  %2 = alloca : ptr(function,u32) ; sum
  store %0, %a0
  store %1, 0:u32
  store %2, 0:u32
  br -> bb1
bb1: loop merge=bb6 continue=bb7 ; loop
  br -> bb2
bb2: select merge=bb3 ; body
  %3 = load %1 : u32
  %4 = add %3, 1:u32 : u32
  store %1, %4
  %5 = load %1 : u32
  %6 = and %5, 1:u32 : u32
  %7 = ne %6, 0:u32 : bool
  condbr %7 -> bb4, bb3
bb3: ; endif
  %8 = load %2 : u32
  %9 = load %1 : u32
  %10 = add %8, %9 : u32
  store %2, %10
  br -> bb5
bb4: ; then
  br -> bb5
bb5: ; cond
  %11 = load %1 : u32
  %12 = load %0 : u32
  %13 = rem %12, 13:u32 : u32
  %14 = add %13, 1:u32 : u32
  %15 = lt %11, %14 : bool
  condbr %15 -> bb7, bb6
bb6: ; endloop
  %16 = load %2 : u32
  ret %16
bb7: ; cont
  br -> bb1
bb8: ; dead
  br -> bb3
bb9: ; dead
  ret undef:u32
}
entry compute @CSMain = @main.CSMain size=16,1,1
`

// WGSL's "break if" runs after every continue, so a loop test that is also the target of a jump from inside the body
// (HLSL's continue in a do-while) cannot move into the continuing block: the jumping path would read a stale value.
func TestDoWhileContinueKeepsTestInBody(t *testing.T) {
	m, err := ir.Parse([]byte(doWhileContinueIR))
	if err != nil {
		t.Fatal(err)
	}
	res, err := wgsl.Emit(m, wgsl.Options{})
	if err != nil {
		t.Fatal(err)
	}
	if text := string(res.Text); strings.Contains(text, "break if") {
		t.Fatalf("the shared loop test became a break if:\n%s", text)
	}
}
