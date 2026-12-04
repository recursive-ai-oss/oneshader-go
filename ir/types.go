package ir

import (
	"fmt"
	"strconv"
	"strings"
)

// Kind is the shape of a Type.
type Kind uint8

// Type kinds.
const (
	KVoid Kind = iota
	KBool
	KInt
	KFloat
	KVector
	KMatrix
	KArray
	KStruct
	KPointer
	KImage
	KSampler
	KCoop
)

// Space is a pointer's address space; the values follow the storage classes of Vulkan.
type Space uint8

// Address spaces.
const (
	SpaceFunction Space = iota
	SpacePrivate
	SpaceWorkgroup
	SpaceUniform         // constant buffers
	SpaceStorage         // structured and byte-address buffers
	SpaceUniformConstant // textures, samplers
	SpacePushConstant
	SpaceInput
	SpaceOutput
	numSpaces
)

var spaceNames = [...]string{"function", "private", "workgroup", "uniform", "storage", "handle", "push", "input", "output"}

// String returns the name of the space as the text form spells it.
func (s Space) String() string {
	if int(s) < len(spaceNames) {
		return spaceNames[s]
	}
	return "space" + strconv.Itoa(int(s))
}

// Dim is an image dimensionality.
type Dim uint8

// Image dimensions.
const (
	Dim1D Dim = iota
	Dim2D
	Dim3D
	DimCube
	DimBuffer
	DimSubpass
	numDims
)

var dimNames = [...]string{"1d", "2d", "3d", "cube", "buffer", "subpass"}

// String returns the name of the dim as the text form spells it.
func (d Dim) String() string {
	if int(d) < len(dimNames) {
		return dimNames[d]
	}
	return "dim" + strconv.Itoa(int(d))
}

// CoopUse is the role of a cooperative matrix.
type CoopUse uint8

// Cooperative matrix uses.
const (
	CoopA CoopUse = iota
	CoopB
	CoopAcc
	numCoopUses
)

var coopNames = [...]string{"a", "b", "acc"}

// MaxTypeDepth bounds how deeply types nest; constructors beyond it return a sticky error type, so
// hostile input cannot drive unbounded recursion in later passes.
const MaxTypeDepth = 64

// Member is one struct field. Offset is its byte offset in an explicit layout, -1 when the struct is not
// laid out. RowMajor and MatrixStride describe matrices (or arrays of matrices) in a laid-out struct:
// RowMajor is HLSL's row_major qualifier and MatrixStride the bytes between consecutive HLSL rows.
type Member struct {
	Name         string
	Type         *Type
	Offset       int
	RowMajor     bool
	MatrixStride int
	// Relaxed marks a member HLSL declared with a minimum-precision type (see Inst.Relaxed); only laid-out structs keep it.
	Relaxed bool
}

// Type is an interned IR type. Compare types with ==; they belong to the Types table that made them.
type Type struct {
	tab   *Types
	id    int
	depth int
	plain *Type

	Kind   Kind
	Width  int  // Int, Float: bits (8, 16, 32, 64)
	Signed bool // Int
	BF16   bool // Float: bfloat16 (Width 16)
	Elem   *Type
	N      int // Vector: components; Array: length (0 = runtime sized)
	Rows   int // Matrix, Coop
	Cols   int // Matrix, Coop
	Stride int // Array: bytes between elements, 0 = not laid out
	Name   string
	Fields []Member
	Layout bool  // Struct: explicit offsets
	Size   int   // Struct: byte size of a laid-out struct, 0 otherwise
	Space  Space // Pointer
	Use    CoopUse

	// Image
	Dim     Dim
	Depth   bool
	Arrayed bool
	MS      bool
	Storage bool   // read-write storage image rather than a sampled one
	Format  string // image format name, "" = unknown
	Compare bool   // Sampler: comparison sampler
	laidOut bool   // contains an explicit layout somewhere
	hasCoop bool
}

// ID returns the type's number in its table; it is stable for one table's construction order.
func (t *Type) ID() int { return t.id }

// IsScalar reports whether t is a bool, integer or float.
func (t *Type) IsScalar() bool { return t.Kind == KBool || t.Kind == KInt || t.Kind == KFloat }

// IsFloat reports whether t is a float scalar or a vector or matrix of float.
func (t *Type) IsFloat() bool { return t.ScalarOf().Kind == KFloat }

// IsInt reports whether t is an integer scalar or vector of integers.
func (t *Type) IsInt() bool { return t.ScalarOf().Kind == KInt }

// IsBool reports whether t is a bool scalar or vector of bool.
func (t *Type) IsBool() bool { return t.ScalarOf().Kind == KBool }

// ScalarOf returns the scalar type under a scalar, vector, matrix or cooperative matrix, or t itself.
func (t *Type) ScalarOf() *Type {
	switch t.Kind {
	case KVector, KMatrix, KCoop:
		return t.Elem
	}
	return t
}

// Components returns how many scalars a scalar (1), vector or matrix holds.
func (t *Type) Components() int {
	switch t.Kind {
	case KVector:
		return t.N
	case KMatrix:
		return t.Rows * t.Cols
	}
	return 1
}

// Plain returns t without any explicit layout (offsets, strides). Plain of a plain type is itself.
func (t *Type) Plain() *Type { return t.plain }

// HasLayout reports whether t contains explicit offsets or strides.
func (t *Type) HasLayout() bool { return t.laidOut }

// Types is a per-module intern table. The zero value is not usable; use NewTypes. A Types value is not
// safe for concurrent use.
type Types struct {
	byKey map[string]*Type
	all   []*Type

	Void, Bool          *Type
	I8, I16, I32, I64   *Type
	U8, U16, U32, U64   *Type
	F16, BF16, F32, F64 *Type
	Invalid             *Type
	MaxTypes            int
}

// DefaultMaxTypes bounds how many distinct types one table interns.
const DefaultMaxTypes = 1 << 20

// NewTypes returns an empty table with the scalar types made.
func NewTypes() *Types {
	ts := &Types{byKey: map[string]*Type{}, MaxTypes: DefaultMaxTypes}
	ts.Void = ts.intern("void", &Type{Kind: KVoid})
	ts.Bool = ts.intern("bool", &Type{Kind: KBool})
	ts.I8 = ts.intern("i8", &Type{Kind: KInt, Width: 8, Signed: true})
	ts.I16 = ts.intern("i16", &Type{Kind: KInt, Width: 16, Signed: true})
	ts.I32 = ts.intern("i32", &Type{Kind: KInt, Width: 32, Signed: true})
	ts.I64 = ts.intern("i64", &Type{Kind: KInt, Width: 64, Signed: true})
	ts.U8 = ts.intern("u8", &Type{Kind: KInt, Width: 8})
	ts.U16 = ts.intern("u16", &Type{Kind: KInt, Width: 16})
	ts.U32 = ts.intern("u32", &Type{Kind: KInt, Width: 32})
	ts.U64 = ts.intern("u64", &Type{Kind: KInt, Width: 64})
	ts.F16 = ts.intern("f16", &Type{Kind: KFloat, Width: 16})
	ts.BF16 = ts.intern("bf16", &Type{Kind: KFloat, Width: 16, BF16: true})
	ts.F32 = ts.intern("f32", &Type{Kind: KFloat, Width: 32})
	ts.F64 = ts.intern("f64", &Type{Kind: KFloat, Width: 64})
	ts.Invalid = &Type{tab: ts, id: -1, Kind: KVoid, Name: "<invalid>"}
	ts.Invalid.plain = ts.Invalid
	return ts
}

func (ts *Types) intern(key string, t *Type) *Type {
	if o, ok := ts.byKey[key]; ok {
		return o
	}
	if len(ts.all) >= ts.MaxTypes {
		return ts.Invalid
	}
	t.tab = ts
	t.id = len(ts.all)
	ts.all = append(ts.all, t)
	ts.byKey[key] = t
	if t.plain == nil {
		t.plain = t
	}
	return t
}

// Count returns how many types the table holds.
func (ts *Types) Count() int { return len(ts.all) }

// Owns reports whether t was made by ts.
func (ts *Types) Owns(t *Type) bool { return t != nil && t.tab == ts }

// Int returns the integer type of the width (8, 16, 32 or 64) and signedness, or Invalid.
func (ts *Types) Int(width int, signed bool) *Type {
	switch {
	case width == 8 && signed:
		return ts.I8
	case width == 8:
		return ts.U8
	case width == 16 && signed:
		return ts.I16
	case width == 16:
		return ts.U16
	case width == 32 && signed:
		return ts.I32
	case width == 32:
		return ts.U32
	case width == 64 && signed:
		return ts.I64
	case width == 64:
		return ts.U64
	}
	return ts.Invalid
}

// Float returns the float type of the width (16, 32 or 64), or Invalid.
func (ts *Types) Float(width int) *Type {
	switch width {
	case 16:
		return ts.F16
	case 32:
		return ts.F32
	case 64:
		return ts.F64
	}
	return ts.Invalid
}

func (t *Type) bad() bool { return t == nil || t.id < 0 }

// Vector returns the vector of 2 to 4 scalars, or Invalid.
func (ts *Types) Vector(elem *Type, n int) *Type {
	if elem.bad() || !elem.IsScalar() || n < 2 || n > 4 {
		return ts.Invalid
	}
	return ts.intern("v"+strconv.Itoa(elem.id)+"x"+strconv.Itoa(n), &Type{Kind: KVector, Elem: elem, N: n, depth: 1})
}

// Matrix returns HLSL's floatRxC: rows by cols, each 1 to 4, elem a float scalar, or Invalid.
func (ts *Types) Matrix(elem *Type, rows, cols int) *Type {
	if elem.bad() || elem.Kind != KFloat || rows < 1 || rows > 4 || cols < 1 || cols > 4 {
		return ts.Invalid
	}
	return ts.intern("m"+strconv.Itoa(elem.id)+"x"+strconv.Itoa(rows)+"x"+strconv.Itoa(cols), &Type{Kind: KMatrix, Elem: elem, Rows: rows, Cols: cols, depth: 1})
}

// Array returns an array of elem; n 0 is a runtime-sized array. stride 0 means no explicit layout.
func (ts *Types) Array(elem *Type, n, stride int) *Type {
	if elem.bad() || n < 0 || stride < 0 || elem.Kind == KVoid || elem.Kind == KPointer || elem.depth >= MaxTypeDepth {
		return ts.Invalid
	}
	plainElem := elem.plain
	key := "a" + strconv.Itoa(elem.id) + "x" + strconv.Itoa(n) + "s" + strconv.Itoa(stride)
	if o, ok := ts.byKey[key]; ok {
		return o
	}
	pl := ts.intern("a"+strconv.Itoa(plainElem.id)+"x"+strconv.Itoa(n)+"s0", &Type{Kind: KArray, Elem: plainElem, N: n, depth: plainElem.depth + 1, hasCoop: plainElem.hasCoop})
	if stride == 0 && !elem.laidOut {
		return pl
	}
	t := &Type{Kind: KArray, Elem: elem, N: n, Stride: stride, depth: elem.depth + 1, laidOut: true, plain: pl}
	return ts.intern(key, t)
}

// Struct returns a struct type. With layout, every member needs an Offset and size is the struct's
// byte size; without it offsets are ignored and stored as -1. Names are hints for printing and for
// debug output; they take part in identity so two differently named structs stay distinct.
func (ts *Types) Struct(name string, members []Member, layout bool, size int) *Type {
	if len(members) == 0 && !layout {
		// an empty struct is legal in HLSL; keep it
	}
	depth := 0
	var key strings.Builder
	key.WriteString("s")
	key.WriteString(strconv.Quote(name))
	if layout {
		key.WriteString("L" + strconv.Itoa(size))
	}
	fields := make([]Member, len(members))
	plainFields := make([]Member, len(members))
	laid := layout
	for i, m := range members {
		if m.Type.bad() || m.Type.Kind == KVoid || m.Type.depth >= MaxTypeDepth {
			return ts.Invalid
		}
		if !layout {
			m.Offset, m.MatrixStride, m.RowMajor, m.Relaxed = -1, 0, false, false
			m.Type = m.Type.plain
		}
		fields[i] = m
		if m.Type.laidOut {
			laid = true
		}
		pm := Member{Name: m.Name, Type: m.Type.plain, Offset: -1}
		plainFields[i] = pm
		if m.Type.depth+1 > depth {
			depth = m.Type.depth + 1
		}
		key.WriteString(";")
		key.WriteString(strconv.Quote(m.Name))
		key.WriteString(":" + strconv.Itoa(m.Type.id) + "@" + strconv.Itoa(m.Offset) + "/" + strconv.Itoa(m.MatrixStride))
		if m.RowMajor {
			key.WriteString("R")
		}
		if m.Relaxed {
			key.WriteString("X")
		}
	}
	if o, ok := ts.byKey[key.String()]; ok {
		return o
	}
	var pkey strings.Builder
	pkey.WriteString("s" + strconv.Quote(name))
	for _, m := range plainFields {
		pkey.WriteString(";" + strconv.Quote(m.Name) + ":" + strconv.Itoa(m.Type.id) + "@-1/0")
	}
	pl := ts.intern(pkey.String(), &Type{Kind: KStruct, Name: name, Fields: plainFields, depth: depth})
	if !laid {
		return pl
	}
	t := &Type{Kind: KStruct, Name: name, Fields: fields, Layout: layout, Size: size, depth: depth, laidOut: true, plain: pl}
	if !layout {
		t.Size = 0
	}
	return ts.intern(key.String(), t)
}

// Pointer returns a pointer into an address space. Pointers cannot nest.
func (ts *Types) Pointer(space Space, pointee *Type) *Type {
	if pointee.bad() || pointee.Kind == KPointer || pointee.Kind == KVoid || space >= numSpaces {
		return ts.Invalid
	}
	return ts.intern("p"+strconv.Itoa(int(space))+":"+strconv.Itoa(pointee.id), &Type{Kind: KPointer, Space: space, Elem: pointee, depth: pointee.depth + 1, laidOut: pointee.laidOut})
}

// ImageDesc describes an image type for Image.
type ImageDesc struct {
	Sampled            *Type // scalar type a read yields: f32, i32, u32 (and 16-bit variants)
	Dim                Dim
	Depth, Arrayed, MS bool
	Storage            bool
	Format             string
}

// Image returns an image type.
func (ts *Types) Image(d ImageDesc) *Type {
	if d.Sampled.bad() || !d.Sampled.IsScalar() || d.Sampled.Kind == KBool || d.Dim >= numDims {
		return ts.Invalid
	}
	key := fmt.Sprintf("i%d.%d.%t.%t.%t.%t.%s", d.Sampled.id, d.Dim, d.Depth, d.Arrayed, d.MS, d.Storage, d.Format)
	return ts.intern(key, &Type{Kind: KImage, Elem: d.Sampled, Dim: d.Dim, Depth: d.Depth, Arrayed: d.Arrayed, MS: d.MS, Storage: d.Storage, Format: d.Format, depth: 1})
}

// Sampler returns the sampler type; comparison selects a comparison sampler.
func (ts *Types) Sampler(comparison bool) *Type {
	if comparison {
		return ts.intern("sampler.cmp", &Type{Kind: KSampler, Compare: true})
	}
	return ts.intern("sampler", &Type{Kind: KSampler})
}

// Coop returns a subgroup-scope cooperative matrix of rows by cols elements.
func (ts *Types) Coop(elem *Type, rows, cols int, use CoopUse) *Type {
	if elem.bad() || (elem.Kind != KFloat && elem.Kind != KInt) || rows < 1 || cols < 1 || rows > 1024 || cols > 1024 || use >= numCoopUses {
		return ts.Invalid
	}
	return ts.intern(fmt.Sprintf("c%d.%d.%d.%d", elem.id, rows, cols, use), &Type{Kind: KCoop, Elem: elem, Rows: rows, Cols: cols, Use: use, depth: 1, hasCoop: true})
}

// String prints the type in the text form Parse reads. Struct types print by name only ("@Name"); the
// printer of a module adds their definitions.
func (t *Type) String() string {
	var sb strings.Builder
	t.write(&sb, func(s *Type) string {
		if s.Layout {
			return "@" + s.Name + "#"
		}
		return "@" + s.Name
	})
	return sb.String()
}

func (t *Type) write(sb *strings.Builder, structName func(*Type) string) {
	switch t.Kind {
	case KVoid:
		if t.id < 0 {
			sb.WriteString("<invalid>")
		} else {
			sb.WriteString("void")
		}
	case KBool:
		sb.WriteString("bool")
	case KInt:
		if t.Signed {
			sb.WriteString("i")
		} else {
			sb.WriteString("u")
		}
		sb.WriteString(strconv.Itoa(t.Width))
	case KFloat:
		if t.BF16 {
			sb.WriteString("bf16")
		} else {
			sb.WriteString("f" + strconv.Itoa(t.Width))
		}
	case KVector:
		sb.WriteString("vec(")
		t.Elem.write(sb, structName)
		sb.WriteString("," + strconv.Itoa(t.N) + ")")
	case KMatrix:
		sb.WriteString("mat(")
		t.Elem.write(sb, structName)
		sb.WriteString("," + strconv.Itoa(t.Rows) + "," + strconv.Itoa(t.Cols) + ")")
	case KArray:
		sb.WriteString("array(")
		t.Elem.write(sb, structName)
		sb.WriteString("," + strconv.Itoa(t.N))
		if t.Stride != 0 {
			sb.WriteString(",stride=" + strconv.Itoa(t.Stride))
		}
		sb.WriteString(")")
	case KStruct:
		sb.WriteString(structName(t))
	case KPointer:
		sb.WriteString("ptr(" + t.Space.String() + ",")
		t.Elem.write(sb, structName)
		sb.WriteString(")")
	case KImage:
		sb.WriteString("image(")
		t.Elem.write(sb, structName)
		sb.WriteString("," + t.Dim.String())
		if t.Depth {
			sb.WriteString(",depth")
		}
		if t.Arrayed {
			sb.WriteString(",array")
		}
		if t.MS {
			sb.WriteString(",ms")
		}
		if t.Storage {
			sb.WriteString(",storage")
		}
		if t.Format != "" {
			sb.WriteString(",format=" + t.Format)
		}
		sb.WriteString(")")
	case KSampler:
		if t.Compare {
			sb.WriteString("sampler_cmp")
		} else {
			sb.WriteString("sampler")
		}
	case KCoop:
		sb.WriteString("coop(")
		t.Elem.write(sb, structName)
		sb.WriteString("," + strconv.Itoa(t.Rows) + "," + strconv.Itoa(t.Cols) + "," + coopNames[t.Use] + ")")
	}
}

// ByteSize returns the size in bytes of a type under its own explicit layout: structs with a layout
// report Size, arrays Stride times length, scalars and vectors their natural size. It returns 0 when
// the type has no defined size (runtime arrays, resources, unlaid aggregates).
func (t *Type) ByteSize() int {
	switch t.Kind {
	case KBool:
		return 4
	case KInt, KFloat:
		return t.Width / 8
	case KVector:
		return t.N * t.Elem.ByteSize()
	case KStruct:
		return t.Size
	case KArray:
		return t.Stride * t.N
	}
	return 0
}
