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
	fmt.Println(err, len(res.Unit.Decls), res.Success())
	// Output: <nil> 1 true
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
	res, _ := oneshader.Compile([]byte("#ifdef FAST\nint fast;\n#endif\n"), oneshader.WithFlag("FAST"))
	fmt.Println(len(res.Unit.Decls))
	// Output: 1
}

func ExampleWithLimits() {
	_, err := oneshader.Compile([]byte("int x = ((((((1))))));"), oneshader.WithLimits(oneshader.Limits{MaxNesting: 3}))
	fmt.Println(errors.Is(err, oneshader.ErrLimit))
	// Output: true
}
