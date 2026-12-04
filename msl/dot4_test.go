package msl_test

import (
	"strings"
	"testing"

	"recursiveai.org/go/oneshader"
)

func compileMSL(t *testing.T, src string, entry string) string {
	t.Helper()
	res, _ := oneshader.Compile([]byte(src), oneshader.WithName("t.hlsl"), oneshader.WithTargets(oneshader.TargetMSL),
		oneshader.WithEntryPoints(oneshader.EntryRequest{Name: entry, Stage: oneshader.StageCompute}))
	if res == nil || !res.Success() || len(res.Blobs) == 0 {
		t.Fatalf("compile failed: %+v", res)
	}
	return string(res.Blobs[0].Data)
}

// MSL's dot takes floating-point vectors only: the packed 8-bit dot products are written as four products.
func TestPackedDotAvoidsIntegerDot(t *testing.T) {
	text := compileMSL(t, `
RWStructuredBuffer<uint> Out;
[shader("compute")] [numthreads(1, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    Out[0] = dot4add_u8packed(Out[1], Out[2], Out[3]);
    Out[4] = (uint)dot4add_i8packed(Out[1], Out[2], (int)Out[3]);
}`, "CSMain")
	if strings.Contains(text, "dot(") {
		t.Errorf("an integer dot call is left:\n%s", text)
	}
	if !strings.Contains(text, "as_type<uchar4>") || !strings.Contains(text, ".w * ") {
		t.Errorf("the product sum is missing:\n%s", text)
	}
}
