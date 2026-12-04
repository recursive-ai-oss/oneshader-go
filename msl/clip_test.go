package msl_test

import (
	"strings"
	"testing"

	"recursiveai.org/go/oneshader"
)

// MSL spells clip distances as a C array after the attribute: float name [[clip_distance]] [N].
func TestClipDistanceIsACArray(t *testing.T) {
	res, _ := oneshader.Compile([]byte(`
struct VSOut { float4 pos : SV_Position; float2 clip : SV_ClipDistance; };
[shader("vertex")]
VSOut VSMain(float4 p : POSITION) { VSOut o; o.pos = p; o.clip = float2(p.x, p.y); return o; }`),
		oneshader.WithName("v.hlsl"), oneshader.WithTargets(oneshader.TargetMSL),
		oneshader.WithEntryPoints(oneshader.EntryRequest{Name: "VSMain", Stage: oneshader.StageVertex}))
	if res == nil || !res.Success() || len(res.Blobs) == 0 {
		t.Fatalf("compile failed: %+v", res)
	}
	text := string(res.Blobs[0].Data)
	if !strings.Contains(text, "[[clip_distance]] [2];") || strings.Contains(text, "array<float, 2> clip") {
		t.Errorf("clip distances are not a C array member:\n%s", text)
	}
	if !strings.Contains(text, "[0] = ") || !strings.Contains(text, "[1] = ") {
		t.Errorf("the elements are not copied one by one:\n%s", text)
	}
}
