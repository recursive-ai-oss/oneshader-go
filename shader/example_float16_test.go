package shader_test

import (
	"fmt"

	"recursiveai.org/go/oneshader/shader"
)

func ExampleFloat16From() {
	h := shader.Float16From(1.5)
	fmt.Printf("%#04x %v\n", uint16(h), h.Float32())
	// Output: 0x3e00 1.5
}

func ExampleFloat16_Float32() {
	fmt.Println(shader.Float16(0x7bff).Float32())
	// Output: 65504
}
