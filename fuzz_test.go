package oneshader

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"testing/fstest"
)

// Valid shaders as seeds reach lowering and every backend; the byte mutations then run through the whole
// compiler, not just the front end.
var fuzzCompileSeeds = []string{
	"#include \"h.h\"\nfloat4 main(float4 p : POSITION) : SV_Position { return p * K; }\n",
	"#define M(x) x x\nM(M(M(M(1))))\n",
	"struct S { float a; ",
	"[[vk::constant_id(1)]] const int N = 4; static const int D = N * 2;\nRWStructuredBuffer<uint> O;\n" +
		"[numthreads(8,1,1)] void CSMain(uint3 id : SV_DispatchThreadID) { static uint n = 3; min16int m = 40000; O[id.x] = (uint)(D + n + m) + (1ull << id.x); }\n",
	"Texture2D<float4> T : register(t0); SamplerState S : register(s1); RWTexture2D<float4> U : register(u2);\n" +
		"float4 PSMain(float4 p : SV_Position, float2 uv : TEXCOORD0) : SV_Target { U[uint2(p.xy)] = T.Sample(S, uv); return T.SampleGrad(S, uv, ddx(uv), ddy(uv)); }\n",
	"groupshared float g[64]; RWByteAddressBuffer B;\n[numthreads(64,1,1)] void CSMain(uint i : SV_GroupIndex) { g[i] = floor((double)i); GroupMemoryBarrierWithGroupSync(); uint o; B.InterlockedAdd(0, WaveActiveSum(i), o); B.Store(4, asuint(g[i ^ 1])); }\n",
}

func FuzzCompile(f *testing.F) {
	for _, s := range fuzzCompileSeeds {
		f.Add([]byte(s))
	}
	if files, _ := filepath.Glob(filepath.Join("examples", "*", "*.hlsl")); len(files) > 0 {
		for _, p := range files {
			if b, err := os.ReadFile(p); err == nil && len(b) < 16<<10 {
				f.Add(b)
			}
		}
	}
	fsys := fstest.MapFS{"h.h": {Data: []byte("#define K 2\n#include \"h.h\"\n")}}
	lim := Limits{MaxIncludeDepth: 4, MaxExpansionSteps: 20000, MaxOutputTokens: 20000, MaxMacroNesting: 8, MaxNesting: 16, MaxErrors: 10}
	f.Fuzz(func(t *testing.T, src []byte) {
		res, err := Compile(src, WithIncludeFS(fsys), WithLimits(lim), WithTargets(TargetSPIRV, TargetMSL, TargetWGSL, TargetDXIL))
		if res == nil {
			t.Fatal("nil result")
		}
		var de *DiagnosticsError
		if err != nil && !errors.As(err, &de) {
			t.Fatalf("unexpected error type %T", err)
		}
		if (err == nil) != res.Success() {
			t.Fatal("error and Success disagree")
		}
	})
}
