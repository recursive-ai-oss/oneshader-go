package msl_test

import (
	"strings"
	"testing"
)

// HLSL's frac(x) is x - floor(x) (NaN for infinity) and tanh saturates at +-1; Metal's fract and tanh differ at
// infinity, so the backend spells them out.
func TestFracAndTanhAtInfinity(t *testing.T) {
	text := compileMSL(t, `
RWStructuredBuffer<float> Out : register(u0);
[shader("compute")] [numthreads(1, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    Out[0] = frac(Out[1]);
    Out[2] = tanh(Out[3]);
}`, "CSMain")
	if strings.Contains(text, "fract(") {
		t.Errorf("Metal's fract is used:\n%s", text)
	}
	if !strings.Contains(text, "floor(") || !strings.Contains(text, "copysign(float(1)") {
		t.Errorf("frac or tanh is not spelled out:\n%s", text)
	}
}
