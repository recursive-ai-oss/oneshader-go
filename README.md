# oneshader-go

A pure-Go compiler for modern HLSL (Shader Model 6 style): vertex, pixel and compute shaders in; SPIR-V, Metal Shading Language, WGSL and DXIL out, each with reflection. Module `recursiveai.org/go/oneshader`. No cgo.

Status: in development.

```go
res, err := oneshader.Compile(src,
	oneshader.WithName("sprite.hlsl"),
	oneshader.WithTargets(oneshader.TargetSPIRV, oneshader.TargetMSL))
```

## Generated Go bindings

The `oneshader` command, run from `//go:generate`, compiles `*.hlsl` files at build time. It fails with `file:line:col` diagnostics, and writes Go structs laid out to the shaders' byte layout (with compile-time size and offset checks), per-resource binding values, and the compiled blobs embedded with `//go:embed`. Output is deterministic.

```go
//go:generate go run recursiveai.org/go/oneshader/cmd/oneshader gen -targets spirv,msl,wgsl sprite.hlsl
```

`examples/particles` shows the generated package.

## Packages

- `oneshader`: compile, options, diagnostics, reflection.
- `oneshader/preprocess`, `oneshader/syntax`: the preprocessor with its include resolvers; the lexer, parser and syntax tree.
- `oneshader/layout`: buffer layouts.
- `oneshader/ir`: the shader IR (builder, verifier, text and binary forms) and `oneshader/ir/opt`, its optimizer.
- `oneshader/spirv`, `oneshader/msl`, `oneshader/wgsl`, `oneshader/dxil`: the backends.
- `oneshader/gen`, `cmd/oneshader`: binding generation and the command.
- `oneshader/pipeline`, `oneshader/shader`: compiled shaders as a GPU layer consumes them.

## Licence

MIT OR Apache-2.0, © Recursive AI, LLC.
