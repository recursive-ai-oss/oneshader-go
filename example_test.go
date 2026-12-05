package oneshader_test

import (
	"errors"
	"fmt"
	"testing/fstest"

	"recursiveai.org/go/oneshader"
)

func ExampleCompile() {
	src := []byte("float4 main(float4 p : POSITION) : SV_Position { return p; }")
	res, err := oneshader.Compile(src)
	fmt.Println(err, res.Success())
	// Output: <nil> true
}

func ExampleCompile_errors() {
	_, err := oneshader.Compile([]byte("void f() { int x = ; }"), oneshader.WithName("shader.hlsl"))
	var de *oneshader.DiagnosticsError
	if errors.As(err, &de) {
		fmt.Println(de.Diagnostics[0])
	}
	// Output: shader.hlsl(1,20): error OSH0201: expected an expression here, found ';'
}

func ExampleWithIncludeFS() {
	fsys := fstest.MapFS{"lib/consts.hlsli": {Data: []byte("#define SIZE 8\n")}}
	res, err := oneshader.Compile([]byte("#include \"consts.hlsli\"\nstatic const int n = SIZE;\n"),
		oneshader.WithIncludeFS(fsys, "lib"))
	fmt.Println(err, res.Files)
	// Output: <nil> [main.hlsl lib/consts.hlsli]
}

func ExampleWithDefine() {
	res, _ := oneshader.Compile([]byte("#ifdef FAST\nint fast;\n#else\nint = ;\n#endif\n"), oneshader.WithDefine("FAST", "1"))
	fmt.Println(res.Success())
	// Output: true
}

func ExampleWithLimits() {
	_, err := oneshader.Compile([]byte("int x = ((((((1))))));"), oneshader.WithLimits(oneshader.Limits{MaxNesting: 3}))
	fmt.Println(errors.Is(err, oneshader.ErrLimit))
	// Output: true
}

// ExampleCompile_targets is the README's "Compile a shader" snippet.
func ExampleCompile_targets() {
	src := []byte(`[shader("vertex")] float4 VSMain(float4 p : POSITION) : SV_Position { return p; }`)
	res, err := oneshader.Compile(src,
		oneshader.WithName("sprite.hlsl"),
		oneshader.WithTargets(oneshader.TargetSPIRV, oneshader.TargetMSL))
	if err != nil {
		var derr *oneshader.DiagnosticsError
		if errors.As(err, &derr) {
			for _, d := range derr.Diagnostics {
				fmt.Println(d) // sprite.hlsl(12,5): error OSH0301: ... what to do about it
			}
		}
		return
	}
	for _, d := range res.Diagnostics { // a successful compile can still carry warnings
		if d.Severity == oneshader.SeverityWarning {
			fmt.Println(d)
		}
	}
	for _, b := range res.Blobs { // one per entry point and target, in source order
		fmt.Println(b.Entry, b.Stage, b.Target, len(b.Data) > 0)
	}
	refl := res.Reflection // resources, push constants, stage variables, byte layouts
	fmt.Println(len(refl.EntryPoints), len(refl.Resources))
	// Output:
	// VSMain Vertex spirv true
	// VSMain Vertex msl true
	// 1 0
}
