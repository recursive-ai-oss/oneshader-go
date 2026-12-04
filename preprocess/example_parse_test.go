package preprocess_test

import (
	"fmt"

	"recursiveai.org/go/oneshader/preprocess"
	"recursiveai.org/go/oneshader/syntax"
)

// The low-level front end: the preprocessor's tokens go to the parser, and each reports its own diagnostics.
func ExamplePreprocess_parse() {
	src := []byte("#define N 4\nstruct S { float a[N]; };\nvoid f() { int x = ; }\n")
	pre := preprocess.Preprocess("a.hlsl", src, &preprocess.Options{SPIRVMinor: preprocess.NoSPIRV})
	unit := syntax.Parse(pre.Tokens, nil)
	fmt.Println(len(pre.Diagnostics), "preprocessor diagnostics,", len(unit.Decls), "declarations")
	for _, d := range unit.Diagnostics {
		fmt.Println(d)
	}
	// Output:
	// 0 preprocessor diagnostics, 2 declarations
	// a.hlsl(3,20): error OSH0201: expected an expression here, found ';'
}
