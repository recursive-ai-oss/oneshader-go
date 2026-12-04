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
