package gen_test

import (
	"fmt"

	"recursiveai.org/go/oneshader"
	"recursiveai.org/go/oneshader/gen"
)

// Files returns what the oneshader command writes next to the HLSL file: the Go source, its compile-time layout
// checks and the compiled blobs the source embeds. The same compile result and options always give the same bytes.
func ExampleFiles() {
	src := []byte(`cbuffer Params { float4 Scale; };
RWStructuredBuffer<float4> Data;
[shader("compute")] [numthreads(64, 1, 1)] void Scale4(uint3 id : SV_DispatchThreadID) { Data[id.x] *= Scale; }`)
	res, err := oneshader.Compile(src, oneshader.WithName("scale.hlsl"), oneshader.WithTargets(oneshader.TargetSPIRV))
	if err != nil {
		fmt.Println(err)
		return
	}
	files, err := gen.Files(res, gen.Options{Package: "shaders"})
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, f := range files {
		fmt.Println(f.Name)
	}
	// Output:
	// scale_shader.go
	// scale_shader_layout.go
	// scale_reflection.json
	// scale_Scale4.spv
}
