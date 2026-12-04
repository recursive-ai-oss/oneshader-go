// Package particles shows the Go bindings oneshader generates: structs laid out to the shader's byte layout,
// binding variables and the compiled entry points. A generated test checks the layout (-layout-checks test), so
// this package imports no unsafe; the default writes compile-time checks instead. Run "go generate" to rewrite the
// generated files.
package particles

//go:generate go run ../../cmd/oneshader gen -pkg particles -targets spirv,wgsl -layout-checks test particles.hlsl sprite.hlsl
