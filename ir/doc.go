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
//
// # Binary form
//
// Encode writes a verified module as a compact byte string and Decode reads it back, verifying the result;
// the form is what oneshader.TargetIR carries. Identical modules give identical bytes, and a decoded
// module encodes to the bytes it came from. Version 2 is laid out as follows (Decode also reads version 1, which lacks the last three fields of a global); "uvarint" is an unsigned
// LEB128 integer of at most 64 bits and "varint" its zigzag signed twin.
//
//   - header: the bytes "OSIR", uvarint version (2), uvarint flags (bit 0: debug info present);
//   - strings: uvarint count, then each as uvarint length and bytes. Index 0 is the empty string and is
//     not stored; strings are numbered in order of first use;
//   - types: uvarint count, then one entry per type after the 14 scalar types every table starts with, in
//     table order. An entry is its Kind then the constructor arguments (element type ids, sizes, struct
//     members with offset, row-major flag and matrix stride, address space, image flags). A type only
//     refers to smaller ids, and the decoder rebuilds the table by calling the constructors in order, so
//     laid-out and plain twins keep their ids;
//   - constants: uvarint count, then kind, type id and bits (scalars) or element indices into earlier
//     entries (composites). Equal constants share one entry;
//   - specialization constants, globals (after the image format: texel component count, semantic name string
//     and semantic index), function headers (name, return type, parameters), function
//     bodies and entry points, each with a uvarint count. A body lists its blocks (name, structure, hint,
//     merge and continue as block index plus one or zero, instruction count) and then every instruction:
//     opcode, sub-opcode, type id, flags (precise, non-uniform, has name, has position), operands, immediates
//     (varint), branch targets (block indices), callee (function index plus one or zero), and the optional
//     name and position. An operand is a uvarint holding index<<3 | tag, with tag 0 constant pool entry,
//     1 specialization constant, 2 parameter, 3 global and 4 instruction (numbered in block order,
//     forward references allowed for phi nodes).
//
// # Compatibility
//
// The binary form is the interchange format between the compiler and the programs that run its output, so
// it is versioned and kept readable: Decode reads every version this library has written (currently 1 and
// 2), a module encoded by one release decodes in every later release, and a version this library does not
// know is ErrVersion. A new version is only ever introduced by a release that still reads the old ones.
// The text form written by Print is for people and tests: it is stable within a release but is not an
// interchange format.
//
// # Errors
//
// Decode returns a *DecodeError, which satisfies errors.Is(err, ErrFormat), or ErrVersion, or the verifier's
// error. Verify returns a *VerifyError that lists every problem it found, in module order, up to a cap
// (Truncated says there were more), and satisfies errors.Is(err, ErrTooLarge) for a module over the Limits.
// Parse returns the first problem as a *ParseError with its line. A Builder records the first error it meets
// (see Builder.Err), ErrBudget when the instruction budget runs out.
//
// Decode treats its input as untrusted: each count is checked against the remaining bytes and the
// Limits before anything is allocated, nothing recurses on the data, and any failure is a *DecodeError
// (errors.Is(err, ErrFormat)), ErrVersion for a newer version, or the verifier's error.
package ir
