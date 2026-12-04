package oneshader_test

import (
	"fmt"
	"strings"

	"recursiveai.org/go/oneshader"
)

// Compile HLSL to Metal Shading Language and read back the function Metal sees.
func ExampleWithTargets_msl() {
	src := `
RWStructuredBuffer<uint> Out : register(u0);
[shader("compute")] [numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) { Out[id.x] = id.x * 2; }
`
	res, err := oneshader.Compile([]byte(src), oneshader.WithTargets(oneshader.TargetMSL))
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, b := range res.Blobs {
		text := string(b.Data)
		fmt.Println(b.Entry, b.Stage, b.Target)
		fmt.Println(strings.Contains(text, "kernel void "+oneshader.MSLFunctionName(b.Entry)+"("))
		fmt.Println(strings.Contains(text, "device Out_buffer_mem& Out [[buffer(0)]]"))
	}
	// Output:
	// CSMain Compute msl
	// true
	// true
}

// Compile to WGSL: the text goes to a WebGPU shader module.
func ExampleWithTargets_wgsl() {
	src := `
RWStructuredBuffer<uint> Out : register(u0);
[shader("compute")] [numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) { Out[id.x] = id.x * 2; }
`
	res, err := oneshader.Compile([]byte(src), oneshader.WithTargets(oneshader.TargetWGSL))
	if err != nil {
		fmt.Println(err)
		return
	}
	text := string(res.Blobs[0].Data)
	fmt.Println(res.Blobs[0].Target)
	fmt.Println(strings.Contains(text, "@compute @workgroup_size(64, 1, 1)"))
	// Output:
	// wgsl
	// true
}

// Compile to DXIL: a container for Direct3D 12, one per entry point.
func ExampleWithTargets_dxil() {
	src := `
RWStructuredBuffer<uint> Out : register(u0);
[shader("compute")] [numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) { Out[id.x] = id.x * 2; }
`
	res, err := oneshader.Compile([]byte(src), oneshader.WithTargets(oneshader.TargetDXIL), oneshader.WithDXILShaderModel(6))
	if err != nil {
		fmt.Println(err)
		return
	}
	b := res.Blobs[0]
	fmt.Println(b.Entry, b.Target, string(b.Data[:4]))
	// Output:
	// CSMain dxil DXBC
}

// Name the entry points to compile instead of marking them with [shader(...)].
func ExampleWithEntryPoints() {
	src := `
RWStructuredBuffer<uint> Out : register(u0);
[numthreads(8, 1, 1)]
void Fill(uint3 id : SV_DispatchThreadID) { Out[id.x] = 1; }
`
	res, err := oneshader.Compile([]byte(src),
		oneshader.WithTargets(oneshader.TargetSPIRV),
		oneshader.WithEntryPoints(oneshader.EntryRequest{Name: "Fill", Stage: oneshader.StageCompute}))
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, e := range res.Reflection.EntryPoints {
		fmt.Println(e.Name, e.Stage, e.WorkgroupSize)
	}
	// Output:
	// Fill Compute [8 1 1]
}

// Turn the optimizer off, for a shader that is easier to read next to its source.
func ExampleWithOptimize() {
	src := `
RWStructuredBuffer<uint> Out : register(u0);
[shader("compute")] [numthreads(1, 1, 1)]
void CSMain() { uint a = 1; Out[0] = a + 2; }
`
	size := func(on bool) int {
		res, err := oneshader.Compile([]byte(src), oneshader.WithTargets(oneshader.TargetSPIRV), oneshader.WithOptimize(on))
		if err != nil {
			panic(err)
		}
		return len(res.Blobs[0].Data)
	}
	fmt.Println(size(true) < size(false))
	// Output:
	// true
}
