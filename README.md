# oneshader-go

A pure-Go compiler for modern HLSL. Module `recursiveai.org/go/oneshader`.

Status: in development. The preprocessor, lexer, parser and diagnostics are in place; semantic analysis,
the shader IR and the SPIR-V, MSL and WGSL backends are not.

```go
res, err := oneshader.Compile(src, oneshader.WithDefine("MODE", "2"))
```

`oneshader/preprocess` and `oneshader/syntax` hold the low-level pieces: the preprocessor with its include
resolvers, and the lexer, parser and syntax tree.

Licence: MIT OR Apache-2.0, © Recursive AI, LLC.
