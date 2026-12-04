package oneshader_test

import (
	"bytes"
	"fmt"

	"recursiveai.org/go/oneshader"
)

// A pixel shader that leaves out SV_Position gets different registers for its interpolants than the vertex shader
// writes them in, which Direct3D 12 refuses to link. WithDXILPixelPosition lists the position first in its input
// signature so the stages agree; the default writes what DXC does.
func ExampleWithDXILPixelPosition() {
	const src = `
struct VO { float4 pos : SV_Position; float4 color : COLOR0; };
[shader("vertex")] VO VSMain(float4 p : POSITION, float4 c : COLOR0) { VO o; o.pos = p; o.color = c; return o; }
[shader("pixel")] float4 PSMain(float4 color : COLOR0) : SV_Target { return color; }
`
	pixel := func(opts ...oneshader.Option) []byte {
		opts = append(opts, oneshader.WithName("link.hlsl"), oneshader.WithTargets(oneshader.TargetDXIL))
		res, err := oneshader.Compile([]byte(src), opts...)
		if err != nil {
			panic(err)
		}
		b, _ := res.Find("PSMain", oneshader.TargetDXIL)
		return b.Data
	}
	fmt.Println("same container:", bytes.Equal(pixel(), pixel(oneshader.WithDXILPixelPosition(true))))
	// Output: same container: false
}
