package msl_test

import (
	"strings"
	"testing"

	"recursiveai.org/go/oneshader"
)

// Every element type read from the resource heap uses the one Metal buffer the host binds for the heap.
func TestDescriptorHeapIsOneBuffer(t *testing.T) {
	res, _ := oneshader.Compile([]byte(`
RWStructuredBuffer<float4> Results : register(u0);
[shader("compute")] [numthreads(1, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    Texture2D<float4> image = ResourceDescriptorHeap[id.x];
    StructuredBuffer<uint> table = ResourceDescriptorHeap[2];
    SamplerState s = SamplerDescriptorHeap[0];
    Results[id.x] = image.SampleLevel(s, float2(0.5, 0.5), 0) + float4(table[0], 0, 0, 0);
}`), oneshader.WithName("h.hlsl"), oneshader.WithTargets(oneshader.TargetMSL),
		oneshader.WithEntryPoints(oneshader.EntryRequest{Name: "CSMain", Stage: oneshader.StageCompute}))
	if res == nil || !res.Success() || len(res.Blobs) == 0 {
		t.Fatalf("compile failed: %+v", res)
	}
	text := string(res.Blobs[0].Data)
	if n := strings.Count(text, "[[buffer(1)]]"); n != 1 {
		t.Errorf("%d parameters at the resource heap's buffer index, want 1:\n%s", n, text)
	}
	if !strings.Contains(text, "reinterpret_cast<") {
		t.Errorf("the second element type is not a view of the heap buffer:\n%s", text)
	}
}
