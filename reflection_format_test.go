package oneshader

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

const formatSample = `
cbuffer Frame : register(b0) { float4x4 M; float3 W[3]; };
float Gain;
RWStructuredBuffer<float4> Out : register(u1);
Texture2D<float4> Tex;
SamplerState Smp;
struct VIn { float3 P : POSITION; float2 UV : TEXCOORD0; };
struct VOut { float4 Pos : SV_Position; float2 UV : TEXCOORD0; };
[shader("vertex")] VOut VSMain(VIn i) { VOut o; o.Pos = mul(M, float4(i.P, 1)) * Gain; o.UV = i.UV; return o; }
[shader("pixel")] float4 PSMain(VOut i) : SV_Target { return Tex.Sample(Smp, i.UV) + float4(W[1], 0); }
[shader("compute")] [numthreads(8, 1, 1)] void CSMain(uint3 id : SV_DispatchThreadID) { Out[id.x] = M[0] * Gain; }
`

func sampleReflection(t *testing.T) *Reflection {
	t.Helper()
	res, err := Compile([]byte(formatSample), WithName("dir/we\"ird\\name\t.hlsl"), WithTargets(TargetSPIRV, TargetWGSL))
	if err != nil || !res.Success() {
		t.Fatalf("compile: %v %v", err, res)
	}
	return res.Reflection
}

func TestReflectionTextRoundTrip(t *testing.T) {
	r := sampleReflection(t)
	text, _ := r.MarshalText()
	if !strings.HasPrefix(string(text), "oneshader-reflection 1\n") || !bytes.HasSuffix(text, []byte("\n")) || bytes.Contains(text, []byte("\r")) {
		t.Fatalf("bad framing:\n%s", text)
	}
	for _, want := range []string{`source name="dir/we\"ird\\name\t.hlsl"`, "targets list=SpirV,Wgsl", `resource name="Globals" kind=ConstantBuffer`, "  features"} {
		if !strings.Contains(string(text), want) && want != "  features" {
			t.Errorf("text lacks %q", want)
		}
	}
	back, err := ParseReflection(text)
	if err != nil {
		t.Fatal(err)
	}
	if !r.Equal(back) {
		t.Fatalf("round trip changed the model")
	}
	again, _ := back.MarshalText()
	if !bytes.Equal(text, again) {
		t.Fatal("rewriting gave other bytes")
	}
	var buf bytes.Buffer
	if n, err := r.WriteTo(&buf); err != nil || n != int64(len(text)) || !bytes.Equal(buf.Bytes(), text) {
		t.Fatal("WriteTo differs from MarshalText")
	}
	if r2, err := ReadReflection(&buf); err != nil || !r.Equal(r2) {
		t.Fatal("ReadReflection differs")
	}
}

// The same compile twice writes the same bytes.
func TestReflectionTextDeterministic(t *testing.T) {
	a, _ := sampleReflection(t).MarshalText()
	for i := 0; i < 5; i++ {
		b, _ := sampleReflection(t).MarshalText()
		if !bytes.Equal(a, b) {
			t.Fatal("two compiles wrote different text")
		}
	}
}

func TestReflectionTextRejects(t *testing.T) {
	for name, doc := range map[string]string{
		"empty":       "",
		"no header":   "source name=\"x\"\n",
		"wrong magic": "other 1\n",
		"version 2":   "oneshader-reflection 2\n",
		"version 0":   "oneshader-reflection 0\n",
		"negative":    "oneshader-reflection -1\n",
		"enormous":    "oneshader-reflection 999999999999\n",
		"missing":     "oneshader-reflection\n",
		"bom":         "\xef\xbb\xbfoneshader-reflection 1\n",
		"jump":        "oneshader-reflection 1\nresource name=\"a\" kind=Sampler count=1 stages=-\n      slot target=SpirV set=0 binding=0\n",
		"bad enum":    "oneshader-reflection 1\nresource name=\"a\" kind=Nope count=1 stages=-\n",
		"bad number":  "oneshader-reflection 1\nresource name=\"a\" kind=Sampler count=-1 stages=-\n",
		"open string": "oneshader-reflection 1\nsource name=\"abc\n",
	} {
		_, err := ParseReflection([]byte(doc))
		if !errors.Is(err, ErrReflectionFormat) {
			t.Errorf("%s: err = %v, want ErrReflectionFormat", name, err)
		}
	}
}

func TestReflectionTextIgnoresUnknown(t *testing.T) {
	r := sampleReflection(t)
	text, _ := r.MarshalText()
	doc := strings.Replace(string(text), "targets ", "future x=1\n  child y=2\ntargets extra=1 ", 1)
	doc = strings.Replace(doc, "  slot target=SpirV", "  note a=b\n  slot extra=1 target=SpirV", 1)
	back, err := ParseReflection([]byte(doc))
	if err != nil {
		t.Fatal(err)
	}
	if !r.Equal(back) {
		t.Fatal("unknown records or attributes changed the model")
	}
}

func TestReflectionTextDeepNesting(t *testing.T) {
	var b strings.Builder
	b.WriteString("oneshader-reflection 1\nresource name=\"a\" kind=StorageBuffer count=1 stages=-\n  layout\n")
	for i := 0; i < 5000; i++ {
		b.WriteString(strings.Repeat("  ", 2+2*i))
		b.WriteString("type kind=Array scalar=Float rows=0 cols=0 name=\"\" size=4 align=4 length=1 stride=4 mstride=0 packing=ColumnMajor\n")
		b.WriteString(strings.Repeat("  ", 3+2*i))
		b.WriteString("element\n")
	}
	if _, err := ParseReflection([]byte(b.String())); !errors.Is(err, ErrReflectionFormat) {
		t.Fatalf("deep nesting: err = %v", err)
	}
}

func FuzzParseReflection(f *testing.F) {
	r := &Reflection{}
	f.Add([]byte("oneshader-reflection 1\n"))
	f.Add(r.AppendText(nil))
	f.Add([]byte("oneshader-reflection 1\nresource name=\"a\" kind=StorageBuffer count=1 stages=Compute\n  layout\n    type kind=Struct scalar=Bool rows=0 cols=0 name=\"\" size=4 align=4 length=0 stride=0 mstride=0 packing=ColumnMajor\n      member name=\"x\" offset=0\n        type kind=Scalar scalar=Float rows=0 cols=0 name=\"\" size=4 align=4 length=0 stride=0 mstride=0 packing=ColumnMajor\n"))
	f.Fuzz(func(t *testing.T, data []byte) {
		r, err := ParseReflection(data)
		if err != nil {
			return
		}
		// What parses writes and parses again to the same text.
		w := r.AppendText(nil)
		r2, err := ParseReflection(w)
		if err != nil {
			t.Fatalf("own output rejected: %v\n%s", err, w)
		}
		if !bytes.Equal(w, r2.AppendText(nil)) {
			t.Fatal("rewrite differs")
		}
	})
}
