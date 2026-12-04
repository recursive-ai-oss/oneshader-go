package diag_test

import (
	"fmt"

	"recursiveai.org/go/oneshader/diag"
)

// A Bag collects diagnostics, drops repeats and stops growing after its error cap.
func ExampleBag() {
	bag := diag.NewBag(2)
	at := diag.Span{File: "a.hlsl", Line: 3, Column: 5}
	bag.Add(diag.Diagnostic{Severity: diag.Error, Code: "OSH0100", Message: "unexpected token", Span: at})
	bag.Add(diag.Diagnostic{Severity: diag.Error, Code: "OSH0100", Message: "unexpected token", Span: at}) // a repeat
	bag.Add(diag.Diagnostic{Severity: diag.Warning, Code: "OSH0200", Message: "unused variable"})
	for _, d := range bag.Items {
		fmt.Println(d)
	}
	fmt.Println(bag.Errors(), bag.HasErrors(), bag.Full())
	// Output:
	// a.hlsl(3,5): error OSH0100: unexpected token
	// OneShader: warning OSH0200: unused variable
	// 1 true false
}
