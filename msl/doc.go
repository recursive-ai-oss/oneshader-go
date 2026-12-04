// Package msl emits Metal Shading Language from the typed IR.
//
// Emit turns each entry point of a verified ir.Module, and everything it reaches, into one MSL source
// file (language version 2.4, or 3.1 when a bfloat type is used). The same module and options always give
// the same bytes: names are allocated in the order constructs are first needed and nothing iterates a map.
//
// Mapping decisions:
//
//   - Module-scope variables do not exist in MSL. Stage variables, private variables and groupshared
//     variables become locals of the entry function; a helper that touches one, directly or through its
//     callees, receives it as an extra reference parameter. Resources are entry-function arguments and are
//     passed to helpers the same way.
//   - A HLSL floatRxC matrix is an MSL floatRxC (R columns of C components), so m[i] is row i and
//     ir.OpMatMul(a, b) is b * a. Only float and half matrices exist in MSL.
//   - Buffers keep the byte layout the IR describes. A laid-out struct becomes a "<name>_mem" struct made of
//     packed vectors, padded array elements and explicit uchar padding, with static_asserts of its size
//     and member offsets under ONESHADER_CHECK_LAYOUT; loads and stores convert between that form and the
//     plain value form. bool is a 32-bit uint in buffers.
//   - Buffers, textures and samplers get direct indices, counted per kind in declaration order over the
//     whole module (an array of N takes N). Unbounded arrays are argument buffers of 8-byte descriptors,
//     one buffer index each. A vertex function with attributes reads them from buffer VertexBufferIndex.
//   - Control flow is rebuilt from the IR's merge and continue markers; unmarked branches use
//     post-dominators.
//
// Constructs Metal cannot express are refused with an Error whose Code is one of the Code constants,
// never emitted as wrong code.
//
// Emit reads the module and changes nothing in it, so one verified module may be emitted by several
// goroutines at once (also by different back ends), as long as nobody modifies it meanwhile. The output
// depends only on the module and the Options.
package msl
