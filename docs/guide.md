# oneshader: guide

A pure-Go compiler for modern HLSL (Shader Model 6 style): vertex, pixel and compute shaders in; SPIR-V, Metal Shading Language, WGSL and DXIL out, each with reflection, and Go bindings generated from the shaders. Module `recursiveai.org/go/oneshader`. No cgo and no dependencies: every package builds with `CGO_ENABLED=0` on Go 1.24 or later.

Status: v1.0.0 is released. Add it with `go get recursiveai.org/go/oneshader@latest`.

## Install

```
go get recursiveai.org/go/oneshader
go install recursiveai.org/go/oneshader/cmd/oneshader@latest
```

## Compile a shader

```go
src := []byte(`[shader("vertex")] float4 VSMain(float4 p : POSITION) : SV_Position { return p; }`)
res, err := oneshader.Compile(src,
	oneshader.WithName("sprite.hlsl"),
	oneshader.WithTargets(oneshader.TargetSPIRV, oneshader.TargetMSL))
if err != nil {
	var derr *oneshader.DiagnosticsError
	if errors.As(err, &derr) {
		for _, d := range derr.Diagnostics {
			fmt.Println(d) // sprite.hlsl(12,5): error OSH0301: ... what to do about it
		}
	}
	return
}
for _, d := range res.Diagnostics { // a successful compile can still carry warnings
	if d.Severity == oneshader.SeverityWarning {
		fmt.Println(d)
	}
}
for _, b := range res.Blobs { // one per entry point and target, in source order
	fmt.Println(b.Entry, b.Stage, b.Target, len(b.Data) > 0)
}
refl := res.Reflection // resources, push constants, stage variables, byte layouts
fmt.Println(len(refl.EntryPoints), len(refl.Resources))
```

Compile errors come back as `err`, a `*DiagnosticsError` holding the error diagnostics; warnings stay in `res.Diagnostics`.

Entry points are found by `[shader("vertex"|"pixel"|"compute")]`, or named with `WithEntryPoints`. `CompileFile` and `CompileFileContext` read a file and resolve `#include` from its folder; `WithIncludeFS`, `WithIncludeDirs` and `WithIncludeResolver` say where includes come from. A `Cache` keeps compiles for hot reload.

## Two API layers

**The happy path** is `Compile` with its options, `Result` and `Reflection`, and the `oneshader` command below. It is built on the low level, not beside it.

**The low level** is every stage as its own package, so a tool can start or stop anywhere:

- `preprocess`, `syntax`: the preprocessor with its include resolvers, the lexer, parser and syntax tree.
- `layout`: buffer layouts, DXC's Vulkan defaults, one byte layout per buffer on every target.
- `ir`: the shader IR (builder, verifier, text and binary forms); `ir/opt`: its optimizer.
- `spirv`, `msl`, `wgsl`, `dxil`: the backends, each taking an `ir.Module`.
- `pipeline`, `shader`: compiled shaders as a GPU layer consumes them: descriptor set layouts, Metal argument indices, bind group layouts, vertex input. A program that only loads compiled shaders imports these and never the compiler.
- `diag`: diagnostics and their stable `OSHnnnn` codes. `gen`, `cmd/oneshader`: binding generation and the command.

## Generated Go bindings

The `oneshader` command, run from `//go:generate`, compiles `*.hlsl` files at build time. It fails with `file:line:col` diagnostics, and writes Go structs laid out to the shaders' byte layout (with compile-time size and offset checks), per-resource binding values, and the compiled blobs embedded with `//go:embed`. Output is deterministic.

```go
//go:generate go run recursiveai.org/go/oneshader/cmd/oneshader gen -targets spirv,msl,wgsl sprite.hlsl
```

`oneshader gen -h` lists the flags: `-pkg`, `-targets`, `-entries`, `-D`, `-I`, `-16bit`, `-optimize`, `-layout-checks compile|test|none` (`test` keeps `unsafe` out of the generated package), `-debug`, `-axes` and `-variant` for shader variants, `-o`. A file argument may be a pattern such as `shaders/**/*.hlsl`. `examples/particles` shows the generated package.

Layout checks: by default (`-layout-checks compile`) `gen` writes `<name>_shader_layout.go`, a file of constant assertions on `unsafe.Sizeof` and `unsafe.Offsetof` for every generated struct and field. They use no pointers and cost nothing at run time; a Go type whose size or field offsets differ from the shader's buffer layout fails `go build`. That file is why the generated package imports `unsafe`. With `-layout-checks test`, `gen` writes `<name>_shader_test.go` instead, a test that checks the same sizes and offsets through `reflect`, so the package imports no `unsafe` and a mismatch is caught by `go test`; `-layout-checks none` writes no checks.

Without `gen`, the command is a DXC-compatible compiler: `oneshader -T cs_6_6 -E CSMain -spirv -Fo out.spv file.hlsl`, with `--target spirv|msl|wgsl|dxil|ir` and `--reflect file.json`.

## Targets

| Target | Output | Notes |
|---|---|---|
| `TargetSPIRV` | SPIR-V for Vulkan 1.2 or 1.3 | the default |
| `TargetMSL` | Metal Shading Language 2.4 and later (3.1 for bfloat and some atomics) | |
| `TargetWGSL` | WGSL | what WebGPU cannot express (binding arrays, `precise`, clip distances) is a diagnostic or a warning |
| `TargetDXIL` | DXIL containers, shader model 6.0 to 6.8 | one container per entry point; the DXC validator (`dxv`) accepts them |

Every blob, and the reflection beside it, is byte-identical for the same input and options.

## Validation

Every SPIR-V module is checked with `spirv-val`, WGSL with naga, and MSL is compiled with Apple's `metal` compiler; DXIL is accepted by the DXC validator. Execution parity is checked on GPUs against the SPIR-V DXC produces for the same shaders. Behaviour is held equal to OneShader for C# by a shared conformance suite that both libraries run.
