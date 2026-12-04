package msl_test

import (
	"strings"
	"testing"
)

// A thread sees its own write to a read-write texture in a later read only after a fence.
func TestReadWriteTextureWriteIsFenced(t *testing.T) {
	text := compileMSL(t, `
RWBuffer<uint> RU : register(u0);
RWStructuredBuffer<uint> Out : register(u1);
[shader("compute")] [numthreads(16, 1, 1)]
void CSMain(uint t : SV_GroupIndex)
{
    RU[t] = RU[t] * 3u + t;
    Out[t] = RU[t];
}`, "CSMain")
	w, f := strings.Index(text, "RU.write("), strings.Index(text, "RU.fence();")
	if w < 0 || f < w {
		t.Errorf("no fence after the write:\n%s", text)
	}
}
