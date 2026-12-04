package oneshader

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

const reflectionTestShader = `
cbuffer C : register(b0) { float4x4 m; float3 a; float b; float w[2]; };
struct E { float4 v; uint k; };
Texture2D<float4> Tex : register(t1);
SamplerState Smp : register(s2);
RWStructuredBuffer<E> Out : register(u3);
[[vk::push_constant]] ConstantBuffer<E> P;
[shader("compute")] [numthreads(8, 2, 1)]
void CS(uint3 id : SV_DispatchThreadID) { E e; e.v = Tex.SampleLevel(Smp, float2(0, 0), 0) * m[0][0] + float4(a, b + w[1]); e.k = P.k; Out[id.x] = e; }
`

func TestReflectionJSONRoundTrip(t *testing.T) {
	res, err := Compile([]byte(reflectionTestShader), WithName("t.hlsl"), WithTargets(TargetSPIRV, TargetWGSL))
	if err != nil {
		t.Fatal(err)
	}
	doc := reflectionJSON(res.Reflection)
	back, err := parseReflectionJSON(doc)
	if err != nil {
		t.Fatal(err)
	}
	if again := reflectionJSON(back); !bytes.Equal(again, doc) {
		t.Fatalf("parsing and writing again changes the document:\n%s\n%s", doc, again)
	}
	if len(back.Resources) != len(res.Reflection.Resources) || back.EntryPoints[0].WorkgroupSize != [3]uint32{8, 2, 1} {
		t.Errorf("parsed reflection differs: %+v", back.EntryPoints)
	}
	if !bytes.Equal(reflectionJSON(res.Reflection), doc) {
		t.Error("the document is not deterministic")
	}
}

func TestParseReflectionRejects(t *testing.T) {
	for name, doc := range map[string]string{
		"not json":    "{",
		"version":     `{"schemaVersion": 2}`,
		"target":      `{"schemaVersion": 1, "targets": ["Dxil"]}`,
		"stage":       `{"schemaVersion": 1, "entryPoints": [{"name": "x", "stage": "Geometry"}]}`,
		"deep layout": `{"schemaVersion": 1, "resources": [{"name": "r", "kind": "ConstantBuffer", "layout": ` + strings.Repeat(`{"kind": "Array", "element": `, 70) + `{"kind": "Scalar"}` + strings.Repeat("}", 70) + `}]}`,
	} {
		if _, err := parseReflectionJSON([]byte(doc)); !errors.Is(err, ErrReflectionFormat) {
			t.Errorf("%s: %v", name, err)
		}
	}
}
