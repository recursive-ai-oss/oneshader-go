package oneshader_test

import (
	"strings"
	"testing"

	"recursiveai.org/go/oneshader"
)

const bitFieldSource = `
struct Packed { uint a : 3; uint b : 29; int c : 5; float f; uint64_t d : 40; };
RWStructuredBuffer<Packed> Data : register(u0);
tbuffer T : register(t1) { float4 tint; uint n; };
[shader("compute")] [numthreads(1, 1, 1)] void CS() {
    Packed p = Data[0];
    p.a = 9; p.c -= 20; p.b++;
    Data[1] = p;
    Packed z = (Packed)0;
    z.c = -1;
    Data[2] = z;
    Data[3].a = tint.x + n;
}
`

// Bit-fields of one type share a unit: the reflection shows the unit, named after its first bit-field, and the
// structured-buffer element is 8 + 4 + 8 bytes with the 64-bit unit aligned to 8; a tbuffer is a read-only storage buffer.
func TestBitFieldLayoutAndTBuffer(t *testing.T) {
	res, err := oneshader.Compile([]byte(bitFieldSource), oneshader.WithName("bits.hlsl"),
		oneshader.WithTargets(oneshader.TargetSPIRV, oneshader.TargetMSL))
	if err != nil {
		t.Fatal(err)
	}
	r := res.Reflection
	var data, tb *oneshader.Resource
	for i := range r.Resources {
		switch r.Resources[i].Name {
		case "Data":
			data = &r.Resources[i]
		case "T":
			tb = &r.Resources[i]
		}
	}
	if data == nil || tb == nil {
		t.Fatalf("resources: %+v", r.Resources)
	}
	if tb.Kind != oneshader.KindReadOnlyStorageBuffer {
		t.Errorf("tbuffer kind %v", tb.Kind)
	}
	var got []string
	for _, m := range data.Layout.Members {
		got = append(got, m.Name)
	}
	if strings.Join(got, ",") != "a,c,f,d" {
		t.Errorf("members %v, want one unit per run of bit-fields: a,c,f,d", got)
	}
}

func TestBitFieldErrors(t *testing.T) {
	for _, c := range []struct{ decl, want string }{
		{"uint a : 0;", "width 0"},
		{"uint a : 33;", "width 33"},
		{"float a : 3;", "integer type"},
	} {
		_, err := oneshader.Compile([]byte("struct S { "+c.decl+" };\nRWStructuredBuffer<S> B;\n[shader(\"compute\")] [numthreads(1,1,1)] void CS() { B[0].a = 1; }"),
			oneshader.WithName("e.hlsl"), oneshader.WithTargets(oneshader.TargetSPIRV))
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want a message with %q", c.decl, err, c.want)
		}
	}
}
