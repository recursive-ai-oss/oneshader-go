// Package wgsl emits WGSL for WebGPU from the typed IR.
//
// Emit turns one entry point of a verified ir.Module, and everything it reaches, into one WGSL module.
// The same module and options always give the same bytes. Buffers are declared as raw 32-bit words
// (array<vec4<u32>> for uniform buffers, array<u32> for storage buffers) and every access is made at the
// byte offset the reflection reports, so a buffer has the same layout here as in the SPIR-V and MSL output.
// WGSL has no push constants, so a push block becomes a uniform buffer at PushSlot. Group and binding equal
// Vulkan's set and binding.
//
// A construct WGSL cannot express (for example binding arrays, clip and cull distances, or subgroup
// operations in a vertex shader) is refused with an *Error that matches ErrUnsupported and carries one
// OSH5202 diagnostic for each, never a silent miscompile. Entry function names follow EntryFunctionName.
// Result reports the device features the module needs (shader-f16, subgroups).
//
// Most programs reach this package through oneshader.Compile with oneshader.TargetWGSL.
//
// Emit reads the module and changes nothing in it, so one verified module may be emitted by several
// goroutines at once (also by different back ends), as long as nobody modifies it meanwhile. The output
// depends only on the module and the Options.
package wgsl
