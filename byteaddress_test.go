package oneshader_test

import (
	"bytes"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader"
)

// Load<T> and Store<T> on a byte-address buffer take a struct, matrices and arrays, as DXC does, on every target whose
// types allow the elements (WGSL has no 64-bit integers, so the 64-bit struct stops there with its own code).
const byteAddressAggregates = `
struct Inner { float a; uint2 b; };
struct Rec { float3 v; float s; float2x3 cm; float arr[3]; Inner n; bool flag; int4 q; };
ByteAddressBuffer Src : register(t0);
RWByteAddressBuffer Dst : register(u1);
[shader("compute")] [numthreads(2, 1, 1)] void CS(uint t : SV_GroupIndex) {
    Rec r = Src.Load<Rec>(t * 128);
    float3x3 m = Src.Load<float3x3>(t * 128 + 16);
    r.v += 1.0; r.arr[1] = r.arr[0] + r.arr[2]; r.flag = !r.flag; r.n.b = r.n.b.yx;
    Dst.Store<Rec>(t * 128, r);
    Dst.Store<float3x3>(t * 128 + 100, m);
}
`

const byteAddressWide = `
struct Mixed { uint tag; uint64_t wide; };
ByteAddressBuffer Src : register(t0);
RWByteAddressBuffer Dst : register(u1);
[shader("compute")] [numthreads(1, 1, 1)] void CS() {
    Mixed m = Src.Load<Mixed>(32);
    m.wide = m.wide * 3ull + 1ull;
    Dst.Store<Mixed>(64, m);
    Dst.Store<uint64_t2>(0, Src.Load<uint64_t2>(16));
}
`

// baFirstError is the first error diagnostic of a compile, wherever it is reported.
func baFirstError(res *oneshader.Result) (d oneshader.Diagnostic) {
	if res != nil {
		for _, d := range res.Diagnostics {
			if d.Severity == oneshader.SeverityError {
				return d
			}
		}
	}
	return d
}

func TestByteAddressAggregates(t *testing.T) {
	all := []oneshader.Target{oneshader.TargetSPIRV, oneshader.TargetMSL, oneshader.TargetWGSL, oneshader.TargetDXIL}
	res, err := oneshader.Compile([]byte(byteAddressAggregates), oneshader.WithName("agg.hlsl"), oneshader.WithTargets(all...))
	if err != nil || !res.Success() {
		t.Fatalf("compile: %v %v", err, res.Errors())
	}
	again, _ := oneshader.Compile([]byte(byteAddressAggregates), oneshader.WithName("agg.hlsl"), oneshader.WithTargets(all...))
	for _, tg := range all {
		a, ok := res.Find("CS", tg)
		b, ok2 := again.Find("CS", tg)
		if !ok || !ok2 || len(a.Data) == 0 || !bytes.Equal(a.Data, b.Data) {
			t.Errorf("%v: missing or not repeatable", tg)
		}
	}
}

func TestByteAddressWideStruct(t *testing.T) {
	for _, tg := range []oneshader.Target{oneshader.TargetSPIRV, oneshader.TargetMSL, oneshader.TargetDXIL} {
		res, err := oneshader.Compile([]byte(byteAddressWide), oneshader.WithName("wide.hlsl"), oneshader.WithTargets(tg))
		if err != nil || !res.Success() {
			t.Errorf("%v: %v %v", tg, err, res.Errors())
		}
	}
	res, _ := oneshader.Compile([]byte(byteAddressWide), oneshader.WithName("wide.hlsl"), oneshader.WithTargets(oneshader.TargetWGSL))
	if d := baFirstError(res); d.Code != "OSH5202" {
		t.Errorf("wgsl: want OSH5202, got %v", d)
	}
}

// A type that would unroll into thousands of loads is refused with advice rather than growing the module.
func TestByteAddressLoadLimit(t *testing.T) {
	src := `ByteAddressBuffer B : register(t0); RWByteAddressBuffer O : register(u1);
struct Big { float a[5000]; };
[shader("compute")] [numthreads(1,1,1)] void CS() { Big b = B.Load<Big>(0); O.Store(0, asuint(b.a[4999])); }`
	res, _ := oneshader.Compile([]byte(src), oneshader.WithName("big.hlsl"), oneshader.WithTargets(oneshader.TargetSPIRV))
	if res.Success() {
		t.Fatal("a 5000-scalar Load<T> compiled")
	}
	if d := baFirstError(res); d.Code != "OSH5002" || !strings.Contains(d.Message, "at most 4096") {
		t.Fatalf("got %v", d)
	}
}
