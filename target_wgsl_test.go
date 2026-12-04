package oneshader_test

import (
	"strings"
	"testing"

	"recursiveai.org/go/oneshader"
)

const wgslSrc = `RWStructuredBuffer<float> Out : register(u1, space2);
[shader("compute")] [numthreads(8, 1, 1)] void CSMain(uint3 id : SV_DispatchThreadID) { Out[id.x] = id.x * 2.0f; }`

func TestWGSLTargetBlobAndSlots(t *testing.T) {
	res, _ := oneshader.Compile([]byte(wgslSrc), oneshader.WithTargets(oneshader.TargetSPIRV, oneshader.TargetWGSL))
	if !res.Success() {
		t.Fatal(res.Diagnostics)
	}
	var wg, sp int
	for _, b := range res.Blobs {
		switch b.Target {
		case oneshader.TargetWGSL:
			wg++
			if !strings.Contains(string(b.Data), "@compute @workgroup_size(8, 1, 1)") || !strings.Contains(string(b.Data), "@group(2) @binding(1)") {
				t.Fatalf("unexpected WGSL:\n%s", b.Data)
			}
		case oneshader.TargetSPIRV:
			sp++
		}
	}
	if wg != 1 || sp != 1 {
		t.Fatalf("blobs: %d WGSL, %d SPIR-V", wg, sp)
	}
	sl := res.Reflection.Resources[0].Slots
	if len(sl) != 2 || sl[0].Target != oneshader.TargetSPIRV || sl[1].Target != oneshader.TargetWGSL || sl[1].Set != 2 || sl[1].Binding != 1 {
		t.Fatalf("slots %+v", sl)
	}
}

func TestWGSLKeepNames(t *testing.T) {
	a, _ := oneshader.Compile([]byte(wgslSrc), oneshader.WithTargets(oneshader.TargetWGSL))
	b, _ := oneshader.Compile([]byte(wgslSrc), oneshader.WithTargets(oneshader.TargetWGSL), oneshader.WithKeepNames(false))
	if !strings.Contains(string(a.Blobs[0].Data), "var<storage, read_write> Out") || strings.Contains(string(b.Blobs[0].Data), "Out:") {
		t.Fatalf("names: kept\n%s\ndropped\n%s", a.Blobs[0].Data, b.Blobs[0].Data)
	}
}

func TestWGSLRefusalIsReported(t *testing.T) {
	res, _ := oneshader.Compile([]byte(`RWStructuredBuffer<double> Out : register(u0);
[shader("compute")] [numthreads(1,1,1)] void CSMain() { Out[0] = 1.0; }`), oneshader.WithTargets(oneshader.TargetWGSL))
	if res.Success() {
		t.Fatal("double compiled for WGSL")
	}
	found := false
	for _, d := range res.Diagnostics {
		found = found || d.Code == "OSH5202"
	}
	if !found {
		t.Fatal(res.Diagnostics)
	}
}
