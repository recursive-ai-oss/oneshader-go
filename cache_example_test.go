package oneshader_test

import (
	"context"
	"errors"
	"fmt"
	"testing/fstest"

	"recursiveai.org/go/oneshader"
)

func ExampleCompatible() {
	const base = `cbuffer Frame : register(b0) { float4 Tint; float Time; };
RWStructuredBuffer<float> Out : register(u1);
[shader("compute")] [numthreads(8, 1, 1)] void CSMain(uint3 id : SV_DispatchThreadID) { Out[id.x] = Time; }
`
	edited := `cbuffer Frame : register(b0) { float4 Tint; float4 Extra; float Time; };
RWStructuredBuffer<float> Out : register(u1);
[shader("compute")] [numthreads(8, 1, 1)] void CSMain(uint3 id : SV_DispatchThreadID) { Out[id.x] = Time; }
`
	compile := func(src string) *oneshader.Reflection {
		res, _ := oneshader.Compile([]byte(src), oneshader.WithTargets(oneshader.TargetSPIRV))
		return res.Reflection
	}
	old := compile(base)
	fmt.Println(oneshader.Compatible(old, compile(base+"// a comment\n")))
	err := oneshader.Compatible(old, compile(edited))
	var inc *oneshader.IncompatibleError
	if errors.As(err, &inc) {
		fmt.Println(errors.Is(err, oneshader.ErrIncompatible), inc.Differences[0].Kind)
	}
	// Output:
	// <nil>
	// true BufferLayout
}

func ExampleCache() {
	files := fstest.MapFS{
		"main.hlsl": {Data: []byte("#include \"a.hlsli\"\nRWStructuredBuffer<uint> Out : register(u0);\n[shader(\"compute\")] [numthreads(1, 1, 1)] void CSMain() { Out[0] = A; }\n")},
		"a.hlsli":   {Data: []byte("static const uint A = 1u;\n")},
	}
	cache, _ := oneshader.NewCache(oneshader.DefaultCacheEntries)
	ctx := context.Background()
	compile := func() *oneshader.Result {
		res, _ := cache.CompileFS(ctx, files, "main.hlsl", oneshader.WithTargets(oneshader.TargetSPIRV))
		return res
	}
	first := compile()
	fmt.Println("same result again:", compile() == first)
	files["a.hlsli"] = &fstest.MapFile{Data: []byte("static const uint A = 2u;\n")} // an edit to an include
	fmt.Println("after the include changed:", compile() == first)
	fmt.Printf("%+v\n", cache.Stats())
	// Output:
	// same result again: true
	// after the include changed: false
	// {Hits:1 Misses:2}
}
