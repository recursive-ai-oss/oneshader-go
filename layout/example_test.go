package layout_test

import (
	"fmt"

	"recursiveai.org/go/oneshader/layout"
)

// A constant buffer holding float3 Position; float Scale; float4x4 World, laid out by the vector-relaxed
// rules every target shares.
func ExampleCompute() {
	f := layout.Scalar(layout.Float)
	s := layout.NewStruct("Object", []layout.Field{
		{Name: "Position", Type: layout.Vector(f, 3)},
		{Name: "Scale", Type: f},
		{Name: "World", Type: layout.Matrix(f, 4, 4)},
	})
	l, err := layout.Compute(s, layout.RulesConstant, layout.Options{})
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, m := range l.Members {
		fmt.Printf("%s at %d\n", m.Name, m.Offset)
	}
	fmt.Println("size", l.Size)
	// Output:
	// Position at 0
	// Scale at 12
	// World at 16
	// size 80
}
