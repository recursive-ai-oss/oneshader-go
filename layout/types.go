// Package layout is the type model of HLSL and the one byte layout every target shares for buffers.
//
// The type model (Type and its concrete types) is what the compiler's front end resolves HLSL types to;
// Compute then lays a type out the way DXC's Vulkan defaults do: vector-relaxed std140 for constant
// buffers and vector-relaxed std430 for structured buffers and push constants, with explicit field
// offsets (packoffset, [[vk::offset]]), matrix packing and 16-bit types honoured. MSL, WGSL and DXIL
// output lower to the same bytes, so one Layout describes a buffer on every target.
//
// Types are values: build them with the constructors (Scalar, Vector, Matrix, Array, NewStruct, ...) and
// compare them with Equal. A Struct is nominal: two structs are equal only when they are the same value.
package layout

import (
	"strconv"
)

// Kind is the category of a Type.
type Kind uint8

// Type kinds.
const (
	KindVoid Kind = iota
	KindError
	KindScalar
	KindVector
	KindMatrix
	KindArray
	KindStruct
	KindEnum
	KindResource
	KindSampler
	KindPointer
	KindTemplate
	KindDescriptorHeap
	KindCooperativeMatrix
)

var kindNames = [...]string{"Void", "Error", "Scalar", "Vector", "Matrix", "Array", "Struct", "Enum", "Resource",
	"Sampler", "Pointer", "TemplateParameter", "DescriptorHeap", "CooperativeMatrix"}

// String returns the kind's name: "Scalar", "Vector", "TemplateParameter", and so on.
func (k Kind) String() string {
	if int(k) < len(kindNames) {
		return kindNames[k]
	}
	return "Kind(" + strconv.Itoa(int(k)) + ")"
}

// Type is an HLSL type: one of *ScalarType, *VectorType, *MatrixType, *ArrayType, *Struct, *EnumType,
// *ResourceType, *SamplerType, *PointerType, *TemplateParam, *DescriptorHeapType, *CooperativeMatrixType,
// or the Void and Error singletons (*SpecialType).
type Type interface {
	// Kind returns the type's category.
	Kind() Kind
	// String spells the type as HLSL does: "float4", "float3x3", "Texture2D<float4>", "S".
	String() string
	isType()
}

// ScalarKind names a scalar type.
type ScalarKind uint8

// Scalar kinds. The values are stable; Bool is 4 bytes in a buffer.
const (
	Bool ScalarKind = iota
	Int
	UInt
	Int16
	UInt16
	Int64
	UInt64
	Half
	Float
	Double
	Min16Float
	Min10Float
	Min16Int
	Min16UInt
	LiteralInt
	LiteralFloat
	BFloat16
	numScalarKinds
)

var scalarNames = [...]string{"Bool", "Int", "UInt", "Int16", "UInt16", "Int64", "UInt64", "Half", "Float", "Double",
	"Min16Float", "Min10Float", "Min16Int", "Min16UInt", "LiteralInt", "LiteralFloat", "BFloat16"}

var scalarHLSL = [...]string{"bool", "int", "uint", "int16_t", "uint16_t", "int64_t", "uint64_t", "half", "float", "double",
	"min16float", "min10float", "min16int", "min16uint", "literal int", "literal float", "bfloat16_t"}

// String returns the kind's name as the kit and the C# library spell it: "Float", "UInt16", "Min16Float".
func (k ScalarKind) String() string {
	if k < numScalarKinds {
		return scalarNames[k]
	}
	return "ScalarKind(" + strconv.Itoa(int(k)) + ")"
}

// ParseScalarKind returns the kind with the given String name.
func ParseScalarKind(name string) (ScalarKind, bool) {
	for i, n := range scalarNames {
		if n == name {
			return ScalarKind(i), true
		}
	}
	return 0, false
}

// ScalarType is bool, an integer or a floating-point type. Use Scalar or RelaxedScalar to get one; the
// values are shared, so pointer comparison also works.
type ScalarType struct {
	kind    ScalarKind
	relaxed bool
}

var scalarTable [numScalarKinds][2]*ScalarType

func init() {
	for k := ScalarKind(0); k < numScalarKinds; k++ {
		scalarTable[k][0] = &ScalarType{kind: k}
		scalarTable[k][1] = &ScalarType{kind: k, relaxed: true}
	}
}

// Scalar returns the scalar type of kind k; an unknown kind gives Int.
func Scalar(k ScalarKind) *ScalarType {
	if k >= numScalarKinds {
		k = Int
	}
	return scalarTable[k][0]
}

// RelaxedScalar returns the min-precision twin of a scalar: the same kind marked as allowed to be
// computed at lower precision. Without 16-bit types its storage is 32 bits like the plain type's.
func RelaxedScalar(s *ScalarType) *ScalarType { return scalarTable[s.kind][1] }

// Kind returns KindScalar.
func (*ScalarType) Kind() Kind { return KindScalar }

// ScalarKind returns the scalar's kind.
func (s *ScalarType) ScalarKind() ScalarKind { return s.kind }

// IsRelaxed reports whether the type is a relaxed-precision twin made by RelaxedScalar.
func (s *ScalarType) IsRelaxed() bool { return s.relaxed }

// IsFloat reports whether the type is a floating-point type, literal ones included.
func (s *ScalarType) IsFloat() bool {
	switch s.kind {
	case Half, Float, Double, Min16Float, Min10Float, LiteralFloat, BFloat16:
		return true
	}
	return false
}

// IsInteger reports whether the type is an integer type, literal ones included. Bool is not an integer.
func (s *ScalarType) IsInteger() bool {
	switch s.kind {
	case Int, UInt, Int16, UInt16, Int64, UInt64, Min16Int, Min16UInt, LiteralInt:
		return true
	}
	return false
}

// IsSigned reports whether the type is a signed integer type.
func (s *ScalarType) IsSigned() bool {
	switch s.kind {
	case Int, Int16, Int64, Min16Int, LiteralInt:
		return true
	}
	return false
}

// IsLiteral reports whether the type is the type of an unsuffixed literal.
func (s *ScalarType) IsLiteral() bool { return s.kind == LiteralInt || s.kind == LiteralFloat }

// StorageBytes is the size in a buffer: 2 for 16-bit types, 4 for bool, int, uint, float and literals, 8
// for 64-bit types. Half and the min-precision types are 2 bytes only when enable16 is set (DXC's
// -enable-16bit-types) and 4 otherwise; Int16, UInt16 and BFloat16 are always 2.
func (s *ScalarType) StorageBytes(enable16 bool) int {
	switch s.kind {
	case Double, Int64, UInt64:
		return 8
	case Int16, UInt16, BFloat16:
		return 2
	case Half, Min16Float, Min10Float, Min16Int, Min16UInt:
		if enable16 {
			return 2
		}
	}
	return 4
}

// String spells the type as HLSL does ("float", "min16float", "int16_t").
func (s *ScalarType) String() string { return scalarHLSL[s.kind] }

func (*ScalarType) isType() {}

// VectorType is a vector of 1 to 4 scalars.
type VectorType struct {
	Elem  *ScalarType
	Count int
}

// Vector returns a vector type. Count is not range-checked here: the front end reports bad counts.
func Vector(elem *ScalarType, count int) *VectorType { return &VectorType{Elem: elem, Count: count} }

// Kind returns KindVector.
func (*VectorType) Kind() Kind { return KindVector }

// String spells the type as HLSL does: "float3", "uint2".
func (v *VectorType) String() string { return v.Elem.String() + strconv.Itoa(v.Count) }

func (*VectorType) isType() {}

// MatrixType is a matrix of Rows by Cols scalars, as HLSL spells floatRxC.
type MatrixType struct {
	Elem       *ScalarType
	Rows, Cols int
}

// Matrix returns a matrix type with rows rows and cols columns.
func Matrix(elem *ScalarType, rows, cols int) *MatrixType {
	return &MatrixType{Elem: elem, Rows: rows, Cols: cols}
}

// Kind returns KindMatrix.
func (*MatrixType) Kind() Kind { return KindMatrix }

// String spells the type as HLSL does: "float4x4".
func (m *MatrixType) String() string {
	return m.Elem.String() + strconv.Itoa(m.Rows) + "x" + strconv.Itoa(m.Cols)
}

func (*MatrixType) isType() {}

// ArrayType is an array. Length 0 is a runtime-sized array, which only a buffer's last member may be.
type ArrayType struct {
	Elem   Type
	Length int
}

// Array returns an array type; length 0 means a runtime array.
func Array(elem Type, length int) *ArrayType { return &ArrayType{Elem: elem, Length: length} }

// Kind returns KindArray.
func (*ArrayType) Kind() Kind { return KindArray }

// String spells the type as "float[4]" (nested dimensions keep their written order) or "float[]".
func (a *ArrayType) String() string {
	base, dims := Type(a), ""
	for {
		x, ok := base.(*ArrayType)
		if !ok {
			break
		}
		if x.Length == 0 {
			dims += "[]"
		} else {
			dims += "[" + strconv.Itoa(x.Length) + "]"
		}
		base = x.Elem
	}
	return base.String() + dims
}

func (*ArrayType) isType() {}

// MatrixPacking says whether a matrix is stored by columns or by rows.
type MatrixPacking uint8

// Matrix packings; HLSL's default is column-major.
const (
	ColumnMajor MatrixPacking = iota
	RowMajor
)

// String returns "ColumnMajor" or "RowMajor".
func (p MatrixPacking) String() string {
	if p == RowMajor {
		return "RowMajor"
	}
	return "ColumnMajor"
}

// PackingOverride is a per-field matrix packing from a row_major or column_major qualifier.
type PackingOverride uint8

// Packing overrides.
const (
	PackDefault PackingOverride = iota
	PackColumnMajor
	PackRowMajor
)

// Interpolation is how a stage variable is interpolated.
type Interpolation uint8

// Interpolation modes.
const (
	InterpDefault Interpolation = iota
	InterpFlat
	InterpNoPerspective
	InterpCentroid
	InterpSample
)

// Field is a struct member with the annotations that matter to the layout and the stage interface.
type Field struct {
	Name string
	Type Type
	// Packing overrides the matrix packing for this field (row_major / column_major).
	Packing PackingOverride
	// Offset is an explicit byte offset from packoffset or [[vk::offset]]; nil lets the rules place it.
	Offset *int
	// Semantic is the HLSL semantic ("SV_Position", "TEXCOORD0"), "" if none.
	Semantic string
	// Location is an explicit [[vk::location]], nil if none.
	Location *int
	// Builtin names the stage built-in an explicit [[vk::builtin("...")]] selects ("PointSize"), "" if none.
	Builtin string
	// VertexFormat is a declared packed vertex format ("unorm8x4"), "" if none.
	VertexFormat string
	Interp       Interpolation
	// BitWidth is the width in bits of a bit-field ("uint a : 3"), 0 for an ordinary member. Bit-fields of one
	// integer type share a storage unit; see Struct.Slots.
	BitWidth int
}

// Struct is a structure type. It is nominal and may be completed after construction (SetFields) so that
// the front end can resolve a type before its fields are known. Info is reserved for the front end.
type Struct struct {
	Name   string
	Fields []Field
	Info   any
}

// BitField places one bit-field inside its storage unit.
type BitField struct {
	// Field is the index of the bit-field in Struct.Fields.
	Field int
	// Shift is the position of the lowest bit of the field in the unit; Width is its width in bits.
	Shift, Width int
}

// Slot is one stored member of a struct: an ordinary field, or a storage unit holding the bit-fields in Bits.
// A unit has the type of its bit-fields and is named after the first one.
type Slot struct {
	// Field is the index of the field, or of the first bit-field of a unit.
	Field int
	// Bits lists the bit-fields of a unit in declaration order; it is nil for an ordinary field.
	Bits []BitField
}

// bitUnitBits is the size in bits of the unit a bit-field of type t lives in.
func bitUnitBits(t Type) int {
	if s, ok := t.(*ScalarType); ok && s.IsInteger() && !s.IsLiteral() {
		return 8 * s.StorageBytes(false)
	}
	return 0
}

// Slots returns the stored members of the struct in order: consecutive bit-fields of one integer type share a
// unit from the lowest bit up, and a field of another type, or one that does not fit in the bits left, starts a
// new unit; everything else is a slot of its own. A struct without bit-fields has one slot per field.
func (s *Struct) Slots() []Slot {
	out := make([]Slot, 0, len(s.Fields))
	used := 0
	for i := range s.Fields {
		f := &s.Fields[i]
		if f.BitWidth <= 0 {
			out = append(out, Slot{Field: i})
			continue
		}
		bits := bitUnitBits(f.Type)
		if n := len(out); n > 0 && out[n-1].Bits != nil && used+f.BitWidth <= bits &&
			s.Fields[out[n-1].Field].Type.(*ScalarType).ScalarKind() == f.Type.(*ScalarType).ScalarKind() {
			out[n-1].Bits = append(out[n-1].Bits, BitField{Field: i, Shift: used, Width: f.BitWidth})
			used += f.BitWidth
			continue
		}
		out = append(out, Slot{Field: i, Bits: []BitField{{Field: i, Width: f.BitWidth}}})
		used = f.BitWidth
	}
	return out
}

// SlotOf returns the index in Slots of the slot holding field i and, for a bit-field, its place in the unit.
func (s *Struct) SlotOf(i int) (slot int, bf *BitField) {
	for n, sl := range s.Slots() {
		if sl.Bits == nil {
			if sl.Field == i {
				return n, nil
			}
			continue
		}
		for k := range sl.Bits {
			if sl.Bits[k].Field == i {
				return n, &sl.Bits[k]
			}
		}
	}
	return -1, nil
}

// HasBitFields reports whether any field is a bit-field.
func (s *Struct) HasBitFields() bool {
	for i := range s.Fields {
		if s.Fields[i].BitWidth > 0 {
			return true
		}
	}
	return false
}

// NewStruct returns a struct type with the given fields (which may be nil and set later).
func NewStruct(name string, fields []Field) *Struct { return &Struct{Name: name, Fields: fields} }

// Kind returns KindStruct.
func (*Struct) Kind() Kind { return KindStruct }

// String returns the struct's name.
func (s *Struct) String() string { return s.Name }

// SetFields sets the fields of a struct made without them.
func (s *Struct) SetFields(f []Field) { s.Fields = f }

// IndexOf returns the index of the field called name, or -1.
func (s *Struct) IndexOf(name string) int {
	for i := range s.Fields {
		if s.Fields[i].Name == name {
			return i
		}
	}
	return -1
}

func (*Struct) isType() {}

// EnumMember is one enumerator.
type EnumMember struct {
	Name  string
	Value int64
}

// EnumType is an enum with an underlying integer type.
type EnumType struct {
	Name       string
	Underlying *ScalarType
	Members    []EnumMember
}

// Kind returns KindEnum.
func (*EnumType) Kind() Kind { return KindEnum }

// String returns the enum's name.
func (e *EnumType) String() string { return e.Name }

func (*EnumType) isType() {}

// ResourceKind names a texture, buffer or other resource type.
type ResourceKind uint8

// Resource kinds.
const (
	Texture1D ResourceKind = iota
	Texture1DArray
	Texture2D
	Texture2DArray
	Texture2DMS
	Texture2DMSArray
	Texture3D
	TextureCube
	TextureCubeArray
	RWTexture1D
	RWTexture1DArray
	RWTexture2D
	RWTexture2DArray
	RWTexture3D
	BufferResource
	RWBuffer
	StructuredBuffer
	RWStructuredBuffer
	AppendStructuredBuffer
	ConsumeStructuredBuffer
	ByteAddressBuffer
	RWByteAddressBuffer
	ConstantBuffer
	numResourceKinds
)

var resourceNames = [...]string{"Texture1D", "Texture1DArray", "Texture2D", "Texture2DArray", "Texture2DMS",
	"Texture2DMSArray", "Texture3D", "TextureCube", "TextureCubeArray", "RWTexture1D", "RWTexture1DArray",
	"RWTexture2D", "RWTexture2DArray", "RWTexture3D", "Buffer", "RWBuffer", "StructuredBuffer",
	"RWStructuredBuffer", "AppendStructuredBuffer", "ConsumeStructuredBuffer", "ByteAddressBuffer",
	"RWByteAddressBuffer", "ConstantBuffer"}

// String returns the HLSL name: "Texture2D", "RWStructuredBuffer".
func (k ResourceKind) String() string {
	if k < numResourceKinds {
		return resourceNames[k]
	}
	return "ResourceKind(" + strconv.Itoa(int(k)) + ")"
}

// ParseResourceKind returns the kind with the given HLSL name.
func ParseResourceKind(name string) (ResourceKind, bool) {
	for i, n := range resourceNames {
		if n == name {
			return ResourceKind(i), true
		}
	}
	return 0, false
}

// IsTexture reports whether k is a texture (read-only, read-write or multisampled).
func (k ResourceKind) IsTexture() bool { return k <= RWTexture3D }

// IsReadWrite reports whether the resource can be written: RW textures and buffers, append and consume
// buffers.
func (k ResourceKind) IsReadWrite() bool {
	switch k {
	case RWTexture1D, RWTexture1DArray, RWTexture2D, RWTexture2DArray, RWTexture3D, RWBuffer, RWStructuredBuffer,
		AppendStructuredBuffer, ConsumeStructuredBuffer, RWByteAddressBuffer:
		return true
	}
	return false
}

// IsStorageBuffer reports whether the resource is a structured or byte-address buffer.
func (k ResourceKind) IsStorageBuffer() bool {
	switch k {
	case StructuredBuffer, RWStructuredBuffer, AppendStructuredBuffer, ConsumeStructuredBuffer,
		ByteAddressBuffer, RWByteAddressBuffer:
		return true
	}
	return false
}

// ResourceType is a texture, typed buffer, structured or byte-address buffer, or ConstantBuffer<T>.
// Element is the texel, element or block type (nil for byte-address buffers); Samples is the sample
// count of a multisampled texture, otherwise 0.
type ResourceType struct {
	Resource ResourceKind
	Element  Type
	Samples  int
}

// NewResource returns a resource type.
func NewResource(k ResourceKind, element Type, samples int) *ResourceType {
	return &ResourceType{Resource: k, Element: element, Samples: samples}
}

// Kind returns KindResource.
func (*ResourceType) Kind() Kind { return KindResource }

// String spells the type as HLSL does: "Texture2D<float4>", "ByteAddressBuffer".
func (r *ResourceType) String() string {
	if r.Element == nil || r.Resource == ByteAddressBuffer || r.Resource == RWByteAddressBuffer {
		return r.Resource.String()
	}
	if r.Samples > 1 && (r.Resource == Texture2DMS || r.Resource == Texture2DMSArray) {
		return r.Resource.String() + "<" + r.Element.String() + ", " + strconv.Itoa(r.Samples) + ">"
	}
	return r.Resource.String() + "<" + r.Element.String() + ">"
}

func (*ResourceType) isType() {}

// SamplerType is SamplerState or SamplerComparisonState.
type SamplerType struct{ Comparison bool }

var (
	samplerState      = &SamplerType{}
	samplerComparison = &SamplerType{Comparison: true}
)

// Sampler returns the SamplerState type, or SamplerComparisonState when comparison is true.
func Sampler(comparison bool) *SamplerType {
	if comparison {
		return samplerComparison
	}
	return samplerState
}

// Kind returns KindSampler.
func (*SamplerType) Kind() Kind { return KindSampler }

// String returns "SamplerState" or "SamplerComparisonState".
func (s *SamplerType) String() string {
	if s.Comparison {
		return "SamplerComparisonState"
	}
	return "SamplerState"
}

func (*SamplerType) isType() {}

// AddressSpace is where a pointer's memory lives.
type AddressSpace uint8

// Address spaces.
const (
	SpaceFunction AddressSpace = iota
	SpacePrivate
	SpaceWorkgroup
	SpaceUniform
	SpaceStorageBuffer
	SpaceUniformConstant
	SpacePushConstant
	SpaceInput
	SpaceOutput
)

var spaceNames = [...]string{"Function", "Private", "Workgroup", "Uniform", "StorageBuffer", "UniformConstant",
	"PushConstant", "Input", "Output"}

// String returns the space's name: "Function", "StorageBuffer".
func (s AddressSpace) String() string {
	if int(s) < len(spaceNames) {
		return spaceNames[s]
	}
	return "AddressSpace(" + strconv.Itoa(int(s)) + ")"
}

// ParseAddressSpace returns the space with the given String name.
func ParseAddressSpace(name string) (AddressSpace, bool) {
	for i, n := range spaceNames {
		if n == name {
			return AddressSpace(i), true
		}
	}
	return 0, false
}

// PointerType is a pointer to Pointee in Space.
type PointerType struct {
	Space   AddressSpace
	Pointee Type
}

// Kind returns KindPointer.
func (*PointerType) Kind() Kind { return KindPointer }

// String spells the type as "ptr<Space, T>".
func (p *PointerType) String() string {
	return "ptr<" + p.Space.String() + ", " + p.Pointee.String() + ">"
}

func (*PointerType) isType() {}

// TemplateParam is a template type parameter inside an uninstantiated template: its name and position.
type TemplateParam struct {
	Name  string
	Index int
}

// Kind returns KindTemplate.
func (*TemplateParam) Kind() Kind { return KindTemplate }

// String returns the parameter's name.
func (t *TemplateParam) String() string { return t.Name }

func (*TemplateParam) isType() {}

// DescriptorHeapType is the type of ResourceDescriptorHeap or SamplerDescriptorHeap.
type DescriptorHeapType struct{ Samplers bool }

// Kind returns KindDescriptorHeap.
func (*DescriptorHeapType) Kind() Kind { return KindDescriptorHeap }

// String returns "ResourceDescriptorHeap" or "SamplerDescriptorHeap".
func (d *DescriptorHeapType) String() string {
	if d.Samplers {
		return "SamplerDescriptorHeap"
	}
	return "ResourceDescriptorHeap"
}

func (*DescriptorHeapType) isType() {}

// CoopUse is what a cooperative matrix is used as in a multiply-add.
type CoopUse uint8

// Cooperative matrix uses.
const (
	CoopA CoopUse = iota
	CoopB
	CoopAccumulator
)

// String returns "A", "B" or "Accumulator".
func (u CoopUse) String() string {
	switch u {
	case CoopA:
		return "A"
	case CoopB:
		return "B"
	}
	return "Accumulator"
}

// CooperativeMatrixType is a matrix held cooperatively by a subgroup.
type CooperativeMatrixType struct {
	Elem       *ScalarType
	Rows, Cols int
	Use        CoopUse
}

// Kind returns KindCooperativeMatrix.
func (*CooperativeMatrixType) Kind() Kind { return KindCooperativeMatrix }

// String spells the type as HLSL does: "CooperativeMatrix<float, 16, 16, A>".
func (c *CooperativeMatrixType) String() string {
	return "CooperativeMatrix<" + c.Elem.String() + ", " + strconv.Itoa(c.Rows) + ", " + strconv.Itoa(c.Cols) + ", " +
		c.Use.String() + ">"
}

func (*CooperativeMatrixType) isType() {}

// SpecialType is Void or Error: the type of nothing, and the type after an error was reported.
type SpecialType struct{ kind Kind }

var (
	voidType  = &SpecialType{KindVoid}
	errorType = &SpecialType{KindError}
)

// Void returns the void type.
func Void() *SpecialType { return voidType }

// ErrorType returns the type an expression gets after an error was reported; it converts to everything
// so one mistake does not produce a cascade.
func ErrorType() *SpecialType { return errorType }

// Kind returns KindVoid or KindError.
func (s *SpecialType) Kind() Kind { return s.kind }

// String returns "void" or "<error>".
func (s *SpecialType) String() string {
	if s.kind == KindVoid {
		return "void"
	}
	return "<error>"
}

func (*SpecialType) isType() {}

// Equal reports whether a and b are the same type: scalars, vectors, matrices, arrays, resources,
// pointers and cooperative matrices by structure; structs, enums and template parameters by identity.
func Equal(a, b Type) bool {
	if a == b {
		return true
	}
	switch x := a.(type) {
	case *VectorType:
		y, ok := b.(*VectorType)
		return ok && x.Elem == y.Elem && x.Count == y.Count
	case *MatrixType:
		y, ok := b.(*MatrixType)
		return ok && x.Elem == y.Elem && x.Rows == y.Rows && x.Cols == y.Cols
	case *ArrayType:
		y, ok := b.(*ArrayType)
		return ok && x.Length == y.Length && Equal(x.Elem, y.Elem)
	case *ResourceType:
		y, ok := b.(*ResourceType)
		return ok && x.Resource == y.Resource && x.Samples == y.Samples && equalOrBothNil(x.Element, y.Element)
	case *PointerType:
		y, ok := b.(*PointerType)
		return ok && x.Space == y.Space && Equal(x.Pointee, y.Pointee)
	case *CooperativeMatrixType:
		y, ok := b.(*CooperativeMatrixType)
		return ok && *x == *y
	case *TemplateParam:
		y, ok := b.(*TemplateParam)
		return ok && *x == *y
	case *DescriptorHeapType:
		y, ok := b.(*DescriptorHeapType)
		return ok && *x == *y
	case *SamplerType:
		y, ok := b.(*SamplerType)
		return ok && *x == *y
	}
	return false
}

func equalOrBothNil(a, b Type) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	return Equal(a, b)
}
