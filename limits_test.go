package oneshader

import (
	"fmt"
	"recursiveai.org/go/oneshader/diag"
	"strings"
	"testing"
)

func limitCodes(res *Result, code Code) []Diagnostic {
	var out []Diagnostic
	for _, d := range res.Diagnostics {
		if d.Code == code {
			out = append(out, d)
		}
	}
	return out
}

func TestLimitMaxTemplateInstantiations(t *testing.T) {
	var b strings.Builder
	b.WriteString("template<int N> int f() { return N; }\n" + hostileEntry)
	for i := 0; i < 50; i++ {
		fmt.Fprintf(&b, "x += f<%d>();\n", i)
	}
	b.WriteString("}\n")
	if _, err := Compile([]byte(b.String()), WithLimits(Limits{MaxTemplateInstantiations: 50})); err != nil {
		t.Fatalf("exactly at the limit: %v", err)
	}
	res, err := Compile([]byte(b.String()), WithLimits(Limits{MaxTemplateInstantiations: 49}))
	if err == nil || len(limitCodes(res, diag.CodeLimit)) == 0 {
		t.Fatalf("one over the limit: err=%v diags=%v", err, res.Diagnostics)
	}
	if !strings.Contains(res.Diagnostics[0].Message, "MaxTemplateInstantiations") {
		t.Fatalf("the message should name the limit: %v", res.Diagnostics[0])
	}
}

func TestLimitMaxTemplateStructInstantiations(t *testing.T) {
	var b strings.Builder
	b.WriteString("template<int N> struct S { int v; };\n" + hostileEntry)
	for i := 0; i < 20; i++ {
		fmt.Fprintf(&b, "S<%d> s%d; x += s%d.v;\n", i, i, i)
	}
	b.WriteString("}\n")
	res, err := Compile([]byte(b.String()), WithLimits(Limits{MaxTemplateInstantiations: 10}))
	if err == nil || len(limitCodes(res, diag.CodeLimit)) == 0 {
		t.Fatalf("err=%v diags=%v", err, res.Diagnostics)
	}
}

func TestLimitMaxArrayBytes(t *testing.T) {
	src := "groupshared float4 a[100];\nstatic float4 b[100];\n" + ctxSimple
	if _, err := Compile([]byte(src), WithLimits(Limits{MaxArrayBytes: 1600})); err != nil {
		t.Fatalf("exactly at the limit: %v", err)
	}
	res, err := Compile([]byte(src), WithLimits(Limits{MaxArrayBytes: 1599}))
	if err == nil || len(limitCodes(res, diag.CodeLimit)) != 2 {
		t.Fatalf("an array over the limit: err=%v diags=%v", err, res.Diagnostics)
	}
	// Dimensions multiply: the check is on the whole array, and so is a struct holding it.
	res, err = Compile([]byte("struct S { float a[40][10]; int b; };\n"+ctxSimple), WithLimits(Limits{MaxArrayBytes: 1000}))
	if err == nil || len(limitCodes(res, diag.CodeLimit)) == 0 {
		t.Fatalf("a struct over the limit: err=%v diags=%v", err, res.Diagnostics)
	}
	// The default is 1 GiB: a 2 GiB array is refused without any option.
	res, err = Compile([]byte("static float a[1024][1024][512];\n" + ctxSimple))
	if err == nil || len(limitCodes(res, diag.CodeLimit)) == 0 {
		t.Fatalf("default limit: err=%v", err)
	}
}

func TestLimitMaxIRInstructions(t *testing.T) {
	src := ctxBigSource(2000)
	if _, err := Compile(src, WithTargets(TargetSPIRV), WithLimits(Limits{MaxIRInstructions: 1 << 20})); err != nil {
		t.Fatal(err)
	}
	res, err := Compile(src, WithTargets(TargetSPIRV), WithLimits(Limits{MaxIRInstructions: 5000}))
	if err == nil {
		t.Fatal("expected the instruction limit")
	}
	if got := limitCodes(res, diag.CodeLimit); len(got) != 1 || !strings.Contains(got[0].Message, "MaxIRInstructions") {
		t.Fatalf("diagnostics: %v", res.Diagnostics)
	}
	if len(res.Blobs) != 0 {
		t.Fatal("blobs after a refused compile")
	}
}

func TestSharedMemoryLimitAndWarnings(t *testing.T) {
	mk := func(floats int) []byte {
		return []byte(fmt.Sprintf("groupshared float t[%d];\n[shader(\"compute\")] [numthreads(1, 1, 1)] void CSMain() { t[0] = 1; }\n", floats))
	}
	// 4096 floats = 16384 bytes: at WebGPU's guarantee, no warning anywhere.
	res, err := Compile(mk(4096), WithTargets(TargetWGSL, TargetMSL))
	if err != nil || len(limitCodes(res, diag.CodeSharedMemory)) != 0 {
		t.Fatalf("at 16384 bytes: err=%v diags=%v", err, res.Diagnostics)
	}
	// 8192 floats = 32768 bytes: over WebGPU's, at Metal's.
	res, err = Compile(mk(8192), WithTargets(TargetWGSL, TargetMSL))
	w := limitCodes(res, diag.CodeSharedMemory)
	if err != nil || len(w) != 1 || w[0].Severity != SeverityWarning || !strings.Contains(w[0].Message, "WebGPU") {
		t.Fatalf("at 32768 bytes: err=%v diags=%v", err, res.Diagnostics)
	}
	// Over Metal's too: both warnings; with only SPIR-V selected, none.
	res, _ = Compile(mk(8193), WithTargets(TargetWGSL, TargetMSL))
	if n := len(limitCodes(res, diag.CodeSharedMemory)); n != 2 {
		t.Fatalf("over both: %d warnings: %v", n, res.Diagnostics)
	}
	res, err = Compile(mk(8193), WithTargets(TargetSPIRV))
	if err != nil || len(limitCodes(res, diag.CodeSharedMemory)) != 0 {
		t.Fatalf("SPIR-V only: err=%v diags=%v", err, res.Diagnostics)
	}
	// 256 KiB is the most; one float more is an error on every target.
	if _, err = Compile(mk(65536), WithTargets(TargetSPIRV)); err != nil {
		t.Fatalf("exactly 256 KiB: %v", err)
	}
	res, err = Compile([]byte("groupshared float t[65536];\ngroupshared float u[1];\n[shader(\"compute\")] [numthreads(1, 1, 1)] void CSMain() { t[0] = u[0]; }\n"), WithTargets(TargetSPIRV))
	if err == nil || len(limitCodes(res, diag.CodeLimit)) != 1 {
		t.Fatalf("over 256 KiB: err=%v diags=%v", err, res.Diagnostics)
	}
}
