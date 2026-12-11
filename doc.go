// Package oneshader is a shader compiler for Go, written in Go. Modern HLSL (Shader Model 6 style) goes in; SPIR-V,
// Metal Shading Language, WGSL and DXIL come out, each with reflection, and the oneshader command generates Go
// structs laid out to match the shaders. It needs no DXC and no cgo, and compiles about 2.9 times faster than DXC
// on the benchmark corpus in the repository's docs.
//
// The happy path is Compile (CompileFile and CompileFS for files, and a CompileContext twin of each for
// cancellation), configured with options. WithTargets picks the outputs; each entry point gives one Blob
// per target, and Result.Reflection describes the shader's interface:
//
//	res, err := oneshader.Compile(src,
//		oneshader.WithName("sprite.hlsl"),
//		oneshader.WithIncludeFS(shaderFiles, "common"),
//		oneshader.WithTargets(oneshader.TargetSPIRV, oneshader.TargetMSL))
//	if err != nil {
//		for _, d := range res.Diagnostics {
//			fmt.Println(d) // sprite.hlsl(12,5): error OSH0201: expected an expression here, found ';'
//		}
//		return err
//	}
//	spirv, _ := res.Find("PSMain", oneshader.TargetSPIRV)
//
// Diagnostics carry a stable OSHnnnn code, a location and advice on the fix. Output is deterministic: the
// same source and options give the same bytes. Compile keeps no state between calls and may run on many
// goroutines at once; a Cache remembers results for tools that recompile on every file change, and
// Compatible tells whether a recompiled shader still fits code built against the old one (hot reload).
//
// HLSL source is untrusted input. Include depth and count, macro expansion, nesting, template
// instantiations, array and struct sizes, the size of the lowered program and the number of errors are all
// bounded by Limits (WithLimits), and a compile that crosses a bound is an error, never a crash or an
// unbounded allocation; errors.Is(err, ErrLimit) matches it.
//
// For Go programs the usual route is the oneshader command, run from go:generate: it compiles *.hlsl at
// build time and writes Go structs laid out to the shader's byte layout, binding values and the
// compiled blobs (package gen, and shader for the types the generated code uses). The packages below this
// one are the low level the happy path is built on: preprocess and syntax (the preprocessor, lexer, parser
// and syntax tree), layout (HLSL types and the one byte layout every target shares), ir and ir/opt (the
// intermediate representation, its verifier and the optimizer), spirv, msl, wgsl and dxil (the backends),
// and pipeline (descriptor, argument and bind group layouts for a renderer).
package oneshader
