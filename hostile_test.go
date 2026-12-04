package oneshader

import (
	"fmt"
	"recursiveai.org/go/oneshader/diag"
	"runtime"
	"strings"
	"testing"
	"time"
)

// hostileCompile compiles src with a deadline, so a pathological quadratic fails instead of hanging.
func hostileCompile(t *testing.T, src string, limit time.Duration) *Result {
	t.Helper()
	type out struct {
		res *Result
		err error
	}
	done := make(chan out, 1)
	go func() {
		r, err := Compile([]byte(src), WithTargets(TargetSPIRV))
		done <- out{r, err}
	}()
	select {
	case o := <-done:
		if o.res == nil {
			t.Fatalf("no result: %v", o.err)
		}
		return o.res
	case <-time.After(limit):
		t.Fatalf("compile took longer than %v", limit)
	}
	return nil
}

const hostileEntry = "[shader(\"compute\")] [numthreads(1, 1, 1)] void CSMain() { int x = 0;\n"

// Twenty thousand instances of one template used to name each new function by scanning every earlier one.
func TestCompileManyTemplateInstances(t *testing.T) {
	if testing.Short() {
		t.Skip("large input")
	}
	var b strings.Builder
	b.WriteString("template<int N> int f() { return N; }\n" + hostileEntry)
	for i := 0; i < 20000; i++ {
		fmt.Fprintf(&b, "x += f<%d>();\n", i)
	}
	b.WriteString("}\n")
	if res := hostileCompile(t, b.String(), 30*time.Second); !res.Success() {
		t.Fatalf("diagnostics: %v", res.Diagnostics)
	}
}

func TestCompileEmptyCharacterLiteral(t *testing.T) {
	res := hostileCompile(t, "int a;\nint c = '';\nint b;\n", time.Minute)
	if res.Success() || res.Diagnostics[0].Code != diag.CodeEmptyChar || res.Diagnostics[0].Span.Line != 2 || res.Diagnostics[0].Span.Column != 9 {
		t.Fatalf("got %v", res.Diagnostics)
	}
}

func TestCompileStructMemberNotYetDefined(t *testing.T) {
	res := hostileCompile(t, "struct A;\nstruct B { A a; };\nstruct A { B b; };\n", time.Minute)
	if res.Success() {
		t.Fatal("a member of a struct that is only declared must be an error")
	}
}

func TestCompileArrayElementTotal(t *testing.T) {
	res := hostileCompile(t, "groupshared float a[65536][65536][65536];\n"+hostileEntry+"a[0][0][0] = 1; }\n", time.Minute)
	if res.Success() {
		t.Fatal("an array past the element limit must be an error")
	}
}

// A chain of twenty thousand functions each calling the previous one is inlined within a module-wide
// budget; copying each body into the next used gigabytes.
func TestCompileLongCallChain(t *testing.T) {
	if testing.Short() {
		t.Skip("large input")
	}
	var b strings.Builder
	b.WriteString("int f0(int a) { return a; }\n")
	for i := 1; i < 20000; i++ {
		fmt.Fprintf(&b, "int f%d(int a) { return f%d(a) + 1; }\n", i, i-1)
	}
	b.WriteString("[shader(\"compute\")] [numthreads(1, 1, 1)] void CSMain() { int x = f19999(0); }\n")
	var before, after runtimeMem
	before.read()
	res := hostileCompile(t, b.String(), time.Minute)
	after.read()
	if !res.Success() {
		t.Fatalf("diagnostics: %v", res.Diagnostics[:1])
	}
	if after.total-before.total > 1500<<20 {
		t.Fatalf("allocated %d MiB", (after.total-before.total)>>20)
	}
}

// runtimeMem reads the bytes the process has allocated so far.
type runtimeMem struct{ total uint64 }

func (m *runtimeMem) read() {
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	m.total = ms.TotalAlloc
}
