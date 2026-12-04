package preprocess_test

import (
	"fmt"

	"recursiveai.org/go/oneshader/preprocess"
	"recursiveai.org/go/oneshader/syntax"
)

func ExamplePreprocess() {
	src := []byte("#define SQ(x) ((x)*(x))\n#if defined(FAST)\nfloat a = SQ(2);\n#endif\n")
	opts := &preprocess.Options{Defines: []preprocess.Define{{Name: "FAST"}}}
	res := preprocess.Preprocess("a.hlsl", src, opts)
	fmt.Print(syntax.ToText(res.Tokens))
	// Output: float a = ((2)*(2));
}
