package opt_test

import (
	"fmt"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/ir/opt"
)

// storeConst writes the value (an operand text) to buf[idx].
func put(idx int, val string) string {
	return fmt.Sprintf("  %%p%d = chain @buf, 0:i32, %d:i32 : ptr(storage,u32)\n  store %%p%d, %s\n", idx, idx, idx, val)
}

func arithCount(m *ir.Module) int {
	n := 0
	for _, op := range []ir.Op{ir.OpAdd, ir.OpSub, ir.OpMul, ir.OpDiv, ir.OpRem, ir.OpAnd, ir.OpOr, ir.OpXor, ir.OpShl, ir.OpShr,
		ir.OpNot, ir.OpNeg, ir.OpEq, ir.OpNe, ir.OpLt, ir.OpLe, ir.OpGt, ir.OpGe, ir.OpSelect, ir.OpConvert} {
		n += count(m, op)
	}
	return n
}

func numbered(body string) string {
	// give each "%pN" style temporary a distinct numeric id so the text parses: the parser takes any
	// distinct integers
	var sb strings.Builder
	next := 1000
	ids := map[string]int{}
	for _, f := range strings.Fields(body) {
		_ = f
	}
	for i := 0; i < len(body); i++ {
		if body[i] == '%' && i+1 < len(body) && body[i+1] == 'p' {
			j := i + 2
			for j < len(body) && body[j] >= '0' && body[j] <= '9' {
				j++
			}
			name := body[i:j]
			id, ok := ids[name]
			if !ok {
				id = next
				next++
				ids[name] = id
			}
			fmt.Fprintf(&sb, "%%%d", id)
			i = j - 1
			continue
		}
		sb.WriteByte(body[i])
	}
	return sb.String()
}

func TestFoldIntegersAndFloats(t *testing.T) {
	var sb strings.Builder
	sb.WriteString("bb0:\n")
	vals := []string{
		"%0", "%1", "%2", "%3", "%4", "%5", "%6", "%7", "%8", "%9", "%10", "%11", "%12", "%13",
	}
	sb.WriteString(`  %0 = add 4294967295:u32, 1:u32 : u32
  %1 = mul 65536:u32, 65536:u32 : u32
  %2 = shl 1:u32, 31:u32 : u32
  %3 = sub 0:u32, 1:u32 : u32
  %4 = div -7:i32, 2:i32 : i32
  %5 = rem -7:i32, 2:i32 : i32
  %6 = shr -8:i32, 1:i32 : i32
  %7 = convert %6 : u32
  %8 = add 0x3f800000:f32, 0x40000000:f32 : f32
  %9 = convert %8 : u32
  %10 = lt 3:u32, 5:u32 : bool
  %11 = select %10, 11:u32, 22:u32 : u32
  %12 = convert %5 : u32
  %13 = convert %4 : u32
`)
	idx := 0
	for i, v := range vals {
		if i == 4 || i == 5 || i == 6 || i == 8 || i == 10 {
			continue // not u32
		}
		sb.WriteString(put(idx, v))
		idx++
	}
	sb.WriteString("  ret\n")
	m := equivalent(t, wrap(numbered(sb.String())), opt.Options{})
	if n := arithCount(m); n != 0 {
		t.Errorf("%d arithmetic instructions left:\n%s", n, ir.Print(m))
	}
}

func TestFoldLeavesWhatTheGPUDecides(t *testing.T) {
	src := wrap(`bb0:
  %0 = div 1:u32, 0:u32 : u32
  %1 = div -2147483648:i32, -1:i32 : i32
  %2 = div 0x00000000:f32, 0x00000000:f32 : f32
  %3 = div 0x3f800000:f32, 0x00000000:f32 : f32
  %4 = mul 0x0da24260:f32, 0x0da24260:f32 : f32
  %5 = mul 0x7f7fc99e:f32, 0x41200000:f32 : f32
  %6 = convert 0x4f800000:f32 : u32
  %7 = shl 1:u32, 33:u32 : u32
  %8 = rem 5:u32, 0:u32 : u32
  %9 = add spec(1), 1:u32 : u32
  %10 = convert %1 : u32
  %11 = bitcast %2 : u32
  %12 = bitcast %3 : u32
  %13 = bitcast %4 : u32
  %14 = bitcast %5 : u32
` + put(0, "%0") + put(1, "%10") + put(2, "%11") + put(3, "%12") + put(4, "%13") + put(5, "%14") + put(6, "%6") + put(7, "%7") + put(8, "%8") + put(9, "%9") + "  ret\n")
	src = numbered(src)
	src = strings.Replace(src, "var @buf", "spec 1 @N : u32 = 0x3\nvar @buf", 1)
	m := parse(t, src)
	if _, err := opt.Run(m, opt.Options{VerifyEachPass: true}); err != nil {
		t.Fatal(err)
	}
	validateSPIRV(t, m)
	want := map[ir.Op]int{ir.OpDiv: 4, ir.OpRem: 1, ir.OpMul: 2, ir.OpShl: 1, ir.OpAdd: 1}
	for op, n := range want {
		if got := count(m, op); got != n {
			t.Errorf("%s: %d left, want %d\n%s", op, got, n, ir.Print(m))
		}
	}
	if n := count(m, ir.OpConvert); n != 2 {
		t.Errorf("want the out-of-range float conversion and the result of the INT_MIN division kept, got %d converts", n)
	}
}

func TestAlgebraicIdentitiesAndPrecise(t *testing.T) {
	src := wrap(`bb0:
  %0 = chain @buf, 0:i32, 0:i32 : ptr(storage,u32)
  %1 = load %0 : u32
  %2 = add %1, 0:u32 : u32
  %3 = mul %2, 1:u32 : u32
  %4 = or %3, 0:u32 : u32
  %5 = and %4, 4294967295:u32 : u32
  %6 = xor %5, 0:u32 : u32
  %7 = sub %6, 0:u32 : u32
  %8 = mul %1, 0:u32 : u32
  %9 = add %7, %8 : u32
  %10 = mul %9, 3:u32 : u32
  %11 = add %10, 1:u32 : u32
  %12 = convert %1 : f32
  %13 = mul %12, 0x3f800000:f32 : f32
  %14 = mul %12, 0x3f800000:f32 : f32 precise
  %15 = add %13, %14 : f32
  %16 = convert %15 : u32
  %17 = add %11, %16 : u32
` + put(1, "%17") + "  ret\n")
	src = strings.ReplaceAll(src, "%p1", "%100")
	m := equivalent(t, src, opt.Options{})
	if got := count(m, ir.OpMul); got != 2 { // x*3 and the precise x*1.0
		t.Errorf("want 2 multiplies, got %d\n%s", got, ir.Print(m))
	}
	for _, op := range []ir.Op{ir.OpOr, ir.OpXor, ir.OpAnd, ir.OpSub} {
		if count(m, op) != 0 {
			t.Errorf("%s was not simplified\n%s", op, ir.Print(m))
		}
	}
}

func TestControlFlowSimplification(t *testing.T) {
	// a constant if, a constant switch, an unsigned loop that never runs, while(true) with a break
	src := wrap(`bb0: ; entry
  %0 = alloca : ptr(function,u32) ; r
  %1 = alloca : ptr(function,u32) ; i
  %2 = chain @buf, 0:i32, 0:i32 : ptr(storage,u32)
  %3 = load %2 : u32
  store %0, %3
  br -> bb1
bb1: select merge=bb4
  condbr true:bool -> bb2, bb3
bb2:
  %4 = load %0 : u32
  %5 = add %4, 10:u32 : u32
  store %0, %5
  br -> bb4
bb3:
  %6 = load %0 : u32
  %7 = add %6, 20:u32 : u32
  store %0, %7
  br -> bb4
bb4: select merge=bb7
  switch [1,2] 2:u32 -> bb7, bb5, bb6
bb5:
  store %0, 111:u32
  br -> bb7
bb6:
  %8 = load %0 : u32
  %9 = mul %8, 2:u32 : u32
  store %0, %9
  br -> bb7
bb7:
  store %1, 0:u32
  br -> bb8
bb8: loop merge=bb12 continue=bb11
  br -> bb9
bb9:
  %10 = load %1 : u32
  %11 = lt %10, 0:u32 : bool
  condbr %11 -> bb10, bb12
bb10:
  %12 = load %0 : u32
  %13 = add %12, 1000:u32 : u32
  store %0, %13
  br -> bb11
bb11:
  %14 = load %1 : u32
  %15 = add %14, 1:u32 : u32
  store %1, %15
  br -> bb8
bb12:
  br -> bb13
bb13: loop merge=bb17 continue=bb16
  br -> bb14
bb14:
  %16 = load %1 : u32
  %17 = ge %16, 3:u32 : bool
  condbr %17 -> bb17, bb15
bb15:
  br -> bb16
bb16:
  %18 = load %1 : u32
  %19 = add %18, 1:u32 : u32
  store %1, %19
  br -> bb13
bb17:
  %20 = load %0 : u32
  %21 = load %1 : u32
  %22 = add %20, %21 : u32
  %23 = chain @buf, 0:i32, 1:i32 : ptr(storage,u32)
  store %23, %22
  ret
`)
	m := equivalent(t, src, opt.Options{})
	if n := count(m, ir.OpSwitch); n != 0 {
		t.Errorf("constant switch kept\n%s", ir.Print(m))
	}
	// the first loop never runs: its body's addition of 1000 is gone
	if strings.Contains(ir.Print(m), "1000:u32") {
		t.Errorf("loop that never runs kept its body\n%s", ir.Print(m))
	}
	if n := count(m, ir.OpAlloca); n != 0 {
		t.Errorf("%d allocas left", n)
	}
}

func TestCSEAndDCE(t *testing.T) {
	src := wrap(`bb0:
  %0 = chain @buf, 0:i32, 0:i32 : ptr(storage,u32)
  %1 = load %0 : u32
  %2 = mul %1, 3:u32 : u32
  %3 = add %2, 1:u32 : u32
  %4 = mul %1, 3:u32 : u32
  %5 = add %4, 1:u32 : u32
  %6 = xor %5, %3 : u32
  %7 = add %6, %3 : u32
  %8 = mul %1, %1 : u32
  %9 = alloca : ptr(function,u32) ; dead
  store %9, %8
  %10 = div %1, 7:u32 : u32
` + put(1, "%7") + "  ret\n")
	src = strings.ReplaceAll(src, "%p1", "%100")
	m := equivalent(t, src, opt.Options{})
	if got := count(m, ir.OpMul); got != 1 {
		t.Errorf("want one multiply, got %d\n%s", got, ir.Print(m))
	}
	if count(m, ir.OpAlloca) != 0 || count(m, ir.OpDiv) != 0 {
		t.Errorf("dead code kept\n%s", ir.Print(m))
	}
	// the stores to the buffer stay
	if got := count(m, ir.OpStore); got != 1 {
		t.Errorf("want 1 store, got %d", got)
	}
}
