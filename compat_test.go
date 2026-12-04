package oneshader

import (
	"errors"
	"strings"
	"testing"
)

func compileRefl(t *testing.T, src string) *Reflection {
	t.Helper()
	res, err := Compile([]byte(src), WithTargets(TargetSPIRV))
	if err != nil {
		t.Fatal(err)
	}
	return res.Reflection
}

const compatBase = `struct Frame { float4x4 ViewProj; float4 Tint; uint Mode; };
ConstantBuffer<Frame> F : register(b0);
RWStructuredBuffer<uint> Out : register(u1);
[shader("compute")] [numthreads(8, 1, 1)] void CSMain(uint3 id : SV_DispatchThreadID) { Out[id.x] = F.Mode; }
`

func TestCompatible(t *testing.T) {
	old := compileRefl(t, compatBase)
	if err := Compatible(old, compileRefl(t, strings.Replace(compatBase, "F.Mode", "F.Mode + 1", 1))); err != nil {
		t.Fatalf("a body edit is compatible: %v", err)
	}
	cases := []struct {
		name, from, to string
		kind           DifferenceKind
		has            []string
	}{
		{"workgroup", "numthreads(8,", "numthreads(16,", DiffWorkgroupSize, []string{"CSMain", "8", "16"}},
		{"offset", "float4 Tint;", "float4 Pad; float4 Tint;", DiffBufferLayout, []string{"Tint", "moved"}},
		{"binding moved", "RWStructuredBuffer<uint> Out : register(u1);", "RWStructuredBuffer<uint> Out : register(u2);", DiffResource, []string{"Out"}},
	}
	for _, c := range cases {
		src := strings.Replace(strings.Replace(compatBase, "numthreads(8, 1, 1)", "numthreads(8,1,1)", 1), c.from, c.to, 1)
		err := Compatible(old, compileRefl(t, src))
		var ie *IncompatibleError
		if !errors.Is(err, ErrIncompatible) || !errors.As(err, &ie) {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		ok := false
		for _, d := range ie.Differences {
			if d.Kind == c.kind {
				all := true
				for _, s := range c.has {
					all = all && strings.Contains(d.Message, s)
				}
				ok = ok || all
			}
		}
		if !ok {
			t.Errorf("%s: no %v difference with %v in %v", c.name, c.kind, c.has, ie.Differences)
		}
	}
	if Compatible(nil, old) == nil {
		t.Error("nil is an error")
	}
}
