// Package ir is the typed intermediate representation between the HLSL front end and the code
// generators.
//
// A Module holds globals, functions and entry points. Functions are control-flow graphs of blocks in
// static single assignment form that keep their structure: a block that starts a selection or a loop
// names its merge (and continue) block, so a back end can write SPIR-V's merge instructions or rebuild
// if/for/switch without a general structurizer. Locals may live in memory (Alloca, Load, Store); phi
// nodes are accepted as well.
//
// Types are interned per module (see Types) and compared by pointer. A buffer layout is part of the type:
// struct members carry byte offsets and arrays carry strides; a laid-out type and its plain twin are
// distinct types (Type.Plain). Values never have a laid-out aggregate type: loads and stores of whole
// aggregates use the plain type.
//
// Verify checks a module and returns positioned errors; it never panics and its work is bounded by the
// module's size. Print writes a stable text form and Parse reads it back, so tests compare dumps.
package ir
