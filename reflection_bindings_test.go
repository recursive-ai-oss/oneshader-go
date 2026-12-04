package oneshader

import "testing"

func slotsOf(t *testing.T, src string) map[string][2]uint32 {
	t.Helper()
	res, err := Compile([]byte(src), WithTargets(TargetSPIRV))
	if err != nil || !res.Success() {
		t.Fatalf("compile: %v %v", err, res.Diagnostics)
	}
	m := map[string][2]uint32{}
	for _, r := range res.Reflection.Resources {
		m[r.Name] = [2]uint32{r.Slots[0].Set, r.Slots[0].Binding}
		if len(r.CounterSlots) > 0 {
			m[r.Name+"#counter"] = [2]uint32{r.CounterSlots[0].Set, r.CounterSlots[0].Binding}
		}
	}
	return m
}

const cs = `[shader("compute")] [numthreads(1, 1, 1)] void CSMain(uint3 id : SV_DispatchThreadID) `

// Resources without a register take the lowest binding of set 0 no explicit binding uses, in declaration order.
func TestFreeBindingsSkipTaken(t *testing.T) {
	got := slotsOf(t, `
[[vk::binding(1, 0)]] Texture2D A;
Texture2D B;
Texture2D C : register(t2);
Texture2D D;
cbuffer K { float4 k; };
RWStructuredBuffer<float4> O : register(u5);
`+cs+`{ O[0] = A.Load(int3(0,0,0)) + B.Load(int3(0,0,0)) + C.Load(int3(0,0,0)) + D.Load(int3(0,0,0)) + k; }`)
	want := map[string][2]uint32{"B": {0, 0}, "A": {0, 1}, "C": {0, 2}, "D": {0, 3}, "K": {0, 4}, "O": {0, 5}}
	for n, w := range want {
		if got[n] != w {
			t.Errorf("%s at %v, want %v", n, got[n], w)
		}
	}
}

// Uniform globals outside a cbuffer form one constant buffer called Globals; static and groupshared ones do not.
func TestImplicitGlobalsBuffer(t *testing.T) {
	res, err := Compile([]byte(`
float4 Tint;
float Scale;
static float Hidden = 3;
groupshared float Shared[4];
RWStructuredBuffer<float4> O : register(u2);
`+cs+`{ Shared[0] = Hidden; O[0] = Tint * Scale + Shared[0]; }`), WithTargets(TargetSPIRV))
	if err != nil || !res.Success() {
		t.Fatalf("compile: %v %v", err, res)
	}
	var g *Resource
	for i := range res.Reflection.Resources {
		if res.Reflection.Resources[i].Name == "Globals" {
			g = &res.Reflection.Resources[i]
		}
	}
	if g == nil || g.Kind != KindConstantBuffer || g.Layout == nil || len(g.Layout.Members) != 2 || g.Layout.Size != 32 {
		t.Fatalf("Globals = %+v", g)
	}
	if g.Slots[0].Binding != 0 {
		t.Errorf("Globals binding %d, want 0", g.Slots[0].Binding)
	}
}

// A counter lives in its buffer's set; without [[vk::counter_binding]] it takes the lowest binding of that set nothing else uses.
func TestCounterBindings(t *testing.T) {
	got := slotsOf(t, `
[[vk::binding(2, 3)]] [[vk::counter_binding(6)]] AppendStructuredBuffer<float4> A;
[[vk::binding(4, 3)]] ConsumeStructuredBuffer<float4> C;
`+cs+`{ A.Append(C.Consume()); }`)
	if got["A#counter"] != [2]uint32{3, 6} {
		t.Errorf("A counter at %v, want {3 6}", got["A#counter"])
	}
	if got["C#counter"] != [2]uint32{3, 0} {
		t.Errorf("C counter at %v, want {3 0}", got["C#counter"])
	}
}
