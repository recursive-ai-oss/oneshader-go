package oneshader_test

import (
	"bytes"
	"sync"
	"testing"

	"recursiveai.org/go/oneshader"
	"recursiveai.org/go/oneshader/dxil"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/msl"
	"recursiveai.org/go/oneshader/spirv"
	"recursiveai.org/go/oneshader/wgsl"
)

const backendShader = `
RWStructuredBuffer<float4> Data : register(u0);
cbuffer P : register(b1) { float4 Scale; };
[shader("compute")] [numthreads(8, 1, 1)] void CS(uint3 id : SV_DispatchThreadID) { Data[id.x] = Data[id.x] * Scale; }
`

// Every backend reads its module and nothing else: Emit leaves the module as it was, and several Emit calls
// may share one module (run under -race to see the second half of that claim).
func TestBackendsDoNotModifyTheModule(t *testing.T) {
	res, err := oneshader.Compile([]byte(backendShader), oneshader.WithName("b.hlsl"), oneshader.WithTargets(oneshader.TargetIR))
	if err != nil {
		t.Fatal(err)
	}
	blob, _ := res.Find("CS", oneshader.TargetIR)
	m, err := ir.Decode(blob.Data)
	if err != nil {
		t.Fatal(err)
	}
	before, _ := ir.Encode(m)
	emitters := map[string]func() error{
		"spirv": func() error { _, err := spirv.Emit(m, spirv.Options{}); return err },
		"msl":   func() error { _, err := msl.Emit(m, msl.Options{}); return err },
		"wgsl":  func() error { _, err := wgsl.Emit(m, wgsl.Options{}); return err },
		"dxil":  func() error { _, err := dxil.Emit(m, dxil.Options{}); return err },
	}
	for name, emit := range emitters {
		var wg sync.WaitGroup
		errs := make([]error, 4)
		for i := range errs {
			wg.Add(1)
			go func() { defer wg.Done(); errs[i] = emit() }()
		}
		wg.Wait()
		for _, err := range errs {
			if err != nil {
				t.Errorf("%s: %v", name, err)
			}
		}
		if after, _ := ir.Encode(m); !bytes.Equal(before, after) {
			t.Errorf("%s.Emit changed the module", name)
		}
	}
}

func TestMSLSlotByName(t *testing.T) {
	res, err := oneshader.Compile([]byte(backendShader), oneshader.WithName("b.hlsl"), oneshader.WithTargets(oneshader.TargetIR))
	if err != nil {
		t.Fatal(err)
	}
	blob, _ := res.Find("CS", oneshader.TargetIR)
	m, err := ir.Decode(blob.Data)
	if err != nil {
		t.Fatal(err)
	}
	out, err := msl.Emit(m, msl.Options{})
	if err != nil {
		t.Fatal(err)
	}
	s := out.SlotByName("Data")
	if s == nil || s != out.SlotOf(s.Global) || out.SlotByName("nope") != nil {
		t.Fatalf("SlotByName(Data) = %+v", s)
	}
}
