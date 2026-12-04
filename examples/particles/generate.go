// Package particles shows the Go bindings oneshader generates: structs laid out to the shader's byte layout,
// binding constants and the compiled entry points. Run "go generate" to rewrite the generated files.
package particles

//go:generate go run ../../cmd/oneshader gen -pkg particles -targets spirv,wgsl particles.hlsl sprite.hlsl
