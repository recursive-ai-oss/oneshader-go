# oneshader

[Website](https://recursiveai.org/oneshader/) · [Docs](https://recursiveai.org/oneshader/go/docs/) · [Cookbook](https://recursiveai.org/oneshader/go/cookbook/)

**A shader compiler for Go, written in Go.** Modern HLSL in; SPIR-V, Metal Shading Language, WGSL and DXIL out, each with
reflection, and Go structs generated to match your shaders' byte layout. No DXC, no cgo, no dependencies, and about 2.9x
faster than DXC across 105 entry points, with none slower.

```go
src := []byte(`[shader("vertex")] float4 VSMain(float4 p : POSITION) : SV_Position { return p; }`)
res, err := oneshader.Compile(src,
	oneshader.WithName("sprite.hlsl"),
	oneshader.WithTargets(oneshader.TargetSPIRV, oneshader.TargetMSL))
if err != nil {
	log.Fatal(err) // file:line:col diagnostics with a stable OSHnnnn code and what to do about it
}
for _, b := range res.Blobs { // one per entry point and target
	fmt.Println(b.Entry, b.Stage, b.Target, len(b.Data))
}
refl := res.Reflection // resources, push constants, stage variables, byte layouts
```

```
go get recursiveai.org/go/oneshader
go install recursiveai.org/go/oneshader/cmd/oneshader@latest
```

Go 1.24 or newer.

## Why oneshader

- **Pure Go.** Compile at build time or at run time with `CGO_ENABLED=0`; there is no native compiler to ship.
- **Four targets from one source.** The same HLSL gives Vulkan, Metal, WebGPU and Direct3D 12 shaders, with one byte layout
  for every target.
- **Bindings from `go:generate`.** `oneshader gen` writes Go structs checked against the shader's layout at compile time,
  binding values and the compiled blobs, embedded.
- **Faster than DXC.** 2.92x faster (geometric mean) than DXC 1.9.2609 on 105 entry points compiled to SPIR-V, as separate
  processes; the output is larger, by 8.5% in SPIR-V words ([method and losses](docs/performance.md)).
- **Safe on any input.** HLSL is treated as untrusted: every limit has its own diagnostic, and no input panics or grows
  without bound.

## More

- [Guide](docs/guide.md): the API layers, generated bindings, targets, validation
- [Limits](docs/limits.md)
- [Performance](docs/performance.md)
- API reference: `go doc recursiveai.org/go/oneshader` and [pkg.go.dev](https://pkg.go.dev/recursiveai.org/go/oneshader)

## Licence

MIT OR Apache-2.0, (c) Recursive AI, LLC.
