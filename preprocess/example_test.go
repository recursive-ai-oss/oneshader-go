package preprocess_test

import (
	"fmt"

	"recursiveai.org/go/oneshader/preprocess"
)

func ExamplePreprocess() {
	src := []byte("#define SQ(x) ((x)*(x))\n#if defined(FAST)\nfloat a = SQ(2);\n#endif\n")
	opts := &preprocess.Options{Defines: []preprocess.Define{{Name: "FAST"}}}
	res := preprocess.Preprocess("a.hlsl", src, opts, nil)
	fmt.Print(preprocess.ToText(res.Tokens))
	// Output: float a = ((2)*(2));
}
