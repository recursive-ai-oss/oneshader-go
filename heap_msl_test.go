package oneshader_test

import (
	"testing"

	"recursiveai.org/go/oneshader"
)

// The resource and sampler heaps report where Metal binds their argument buffers.
func TestHeapReflectionHasMetalSlots(t *testing.T) {
	res, _ := oneshader.Compile([]byte(`
RWStructuredBuffer<float4> Results : register(u0);
[shader("compute")] [numthreads(1, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    Texture2D<float4> image = ResourceDescriptorHeap[id.x];
    StructuredBuffer<uint> table = ResourceDescriptorHeap[2];
    SamplerState s = SamplerDescriptorHeap[0];
    Results[id.x] = image.SampleLevel(s, float2(0.5, 0.5), 0) + float4(table[0], 0, 0, 0);
}`), oneshader.WithName("h.hlsl"), oneshader.WithTargets(oneshader.TargetSPIRV, oneshader.TargetMSL))
	if res == nil || !res.Success() || res.Reflection == nil {
		t.Fatalf("compile failed: %+v", res)
	}
	seen := map[string]uint32{}
	for _, r := range res.Reflection.Resources {
		if r.Heap == oneshader.HeapNone {
			continue
		}
		found := false
		for _, s := range r.Slots {
			if s.Target == oneshader.TargetMSL {
				found = true
				seen[r.Name] = s.Binding
			}
		}
		if !found {
			t.Errorf("heap %s has no Metal slot: %+v", r.Name, r.Slots)
		}
	}
	if len(seen) != 2 || seen["ResourceDescriptorHeap"] == seen["SamplerDescriptorHeap"] {
		t.Errorf("heap slots %v: want two distinct indexes", seen)
	}
}
