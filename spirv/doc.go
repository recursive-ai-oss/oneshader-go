// Package spirv emits SPIR-V for Vulkan from the typed IR.
//
// Emit turns the entry points of a verified ir.Module, and everything they reach, into one SPIR-V module
// (version 1.3 to 1.6, Shader capability, logical addressing). The same module and options always give
// the same bytes: identifiers are allocated in the order constructs are first needed, sections are
// ordered by the SPIR-V logical layout, capabilities and extensions are sorted.
//
// Mapping decisions (the same ones DXC makes for Vulkan, so host code can treat both alike):
//
//   - An HLSL floatRxC matrix is an OpTypeMatrix of R columns of C components, so row i of the HLSL
//     matrix is column i of the SPIR-V matrix and ir.OpMatMul(a, b) is OpMatrixTimesMatrix(b, a). In a
//     laid-out struct a column-major HLSL matrix is decorated RowMajor and a row-major one ColMajor.
//     Matrices with one row or one column have no SPIR-V type: they are vectors or scalars.
//   - Laid-out aggregates (explicit offsets and strides) are distinct SPIR-V types from the plain ones
//     used in registers; loading or storing a whole one converts member by member.
//   - A constant buffer, structured buffer or push-constant struct global becomes a Block struct in the
//     Uniform, StorageBuffer or PushConstant class.
//   - An entry point that uses a cooperative matrix puts the module on the Vulkan memory model; the
//     module has one memory model, so every entry point emitted with it shares it.
//
// Emit reads the module and changes nothing in it, so one verified module may be emitted by several
// goroutines at once (also by different back ends), as long as nobody modifies it meanwhile. The output
// depends only on the module and the Options.
package spirv
