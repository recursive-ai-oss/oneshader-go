package layout

import (
	"errors"
	"sort"
	"strconv"
)

// Rules selects the buffer layout rules.
type Rules uint8

const (
	// RulesConstant is vector-relaxed std140: array and matrix strides and struct alignment round up to
	// 16 bytes. It lays out cbuffer, ConstantBuffer<T> and uniform data.
	RulesConstant Rules = iota
	// RulesStorage is vector-relaxed std430: strides follow the element's own alignment. It lays out
	// structured and byte-address buffers and push constants.
	RulesStorage
)

// String returns "ConstantBuffer" or "StorageBuffer".
func (r Rules) String() string {
	if r == RulesStorage {
		return "StorageBuffer"
	}
	return "ConstantBuffer"
}

// Options tune Compute. The zero value is HLSL's default: column-major matrices and half and
// min-precision types stored as 32-bit.
type Options struct {
	// Enable16BitTypes stores half and the min-precision types in 2 bytes (DXC -enable-16bit-types).
	Enable16BitTypes bool
	// DefaultMatrixPacking is the packing of matrices without a row_major or column_major qualifier.
	DefaultMatrixPacking MatrixPacking
}

// Member is a struct member's place in a Layout.
type Member struct {
	// Name is the member name.
	Name string
	// Offset is the byte offset from the start of the struct.
	Offset int
	// Layout is the member's own layout.
	Layout *Layout
	// Bits lists the bit-fields a storage unit holds (the member is named after the first); nil for an ordinary member.
	Bits []BitField
}

// Layout is the byte layout of a type: size and alignment in bytes plus, by kind, member offsets, array
// strides or matrix strides. It is immutable after Compute returns.
type Layout struct {
	// Type is the HLSL type this layout describes.
	Type Type
	// Size is the size in bytes, including trailing padding to Align where the rules ask for it.
	Size int
	// Align is the alignment in bytes.
	Align int
	// Enable16BitTypes is the Options.Enable16BitTypes the layout was computed with, so that code reading the
	// layout later (a reflection of it, say) need not be told again whether half is 16 bits wide. Every
	// nested layout carries the same value.
	Enable16BitTypes bool
	// Members are a struct's members in declaration order, with explicit byte offsets.
	Members []Member
	// Element, Length, Stride and Unsized describe an array. Length is 0 and Unsized true for a runtime
	// array, whose Size is 0.
	Element *Layout
	// Length is the element count of an array; 0 when unsized.
	Length int
	// Stride is the byte distance between array elements.
	Stride int
	// Unsized reports whether the array is runtime-sized.
	Unsized bool
	// MatrixStride and Packing describe a matrix: the byte distance between consecutive stored vectors
	// (columns for ColumnMajor, rows for RowMajor). A one-row or one-column matrix is stored as a
	// scalar or vector, so its MatrixStride is 0.
	MatrixStride int
	// Packing is the matrix packing in effect.
	Packing MatrixPacking
}

// Error is why a type has no buffer layout.
type Error struct {
	// Type is the offending type; Field names the struct field involved, if any.
	Type Type
	// Field is the field that cannot be laid out.
	Field string
	// Reason is why it cannot.
	Reason string
}

// Error implements error: it describes what went wrong.
func (e *Error) Error() string {
	s := "layout: " + e.Reason
	if e.Field != "" {
		s += " (field " + e.Field + ")"
	}
	return s
}

// ErrNoLayout is matched by errors.Is for every *Error.
var ErrNoLayout = errors.New("layout: type cannot be placed in a buffer")

// Is reports whether target is ErrNoLayout.
func (e *Error) Is(target error) bool { return target == ErrNoLayout }

// maxLayoutDepth bounds nesting of arrays and structs; a self-containing struct cannot be built through
// the front end, but a hand-built one must not overflow the stack.
const maxLayoutDepth = 64

// Compute lays t out under rules. It fails with *Error (errors.Is(err, ErrNoLayout)) for types that
// have no bytes in a buffer (resources, samplers, pointers, void, template parameters, descriptor
// heaps, cooperative matrices), for a runtime array that is not the last member of a struct, and for
// explicit field offsets that make two fields share bytes.
func Compute(t Type, rules Rules, opts Options) (*Layout, error) {
	c := computer{rules: rules, opts: opts}
	l, err := c.of(t, opts.DefaultMatrixPacking, 0)
	if err == nil {
		markEnable16(l, opts.Enable16BitTypes)
	}
	return l, err
}

// markEnable16 records the option in l and every layout nested in it. The depth is bounded by maxLayoutDepth,
// which Compute enforces while building.
func markEnable16(l *Layout, on bool) {
	if l == nil {
		return
	}
	l.Enable16BitTypes = on
	for i := range l.Members {
		markEnable16(l.Members[i].Layout, on)
	}
	markEnable16(l.Element, on)
}

type computer struct {
	rules Rules
	opts  Options
}

func up(x, a int) int { return (x + a - 1) / a * a }

func (c *computer) fail(t Type, field, reason string) (*Layout, error) {
	return nil, &Error{Type: t, Field: field, Reason: reason}
}

func (c *computer) of(t Type, packing MatrixPacking, depth int) (*Layout, error) {
	if depth > maxLayoutDepth {
		return c.fail(t, "", "type nests more than "+strconv.Itoa(maxLayoutDepth)+" levels")
	}
	std140 := c.rules == RulesConstant
	switch x := t.(type) {
	case *ScalarType:
		n := x.StorageBytes(c.opts.Enable16BitTypes)
		return &Layout{Type: t, Size: n, Align: n}, nil
	case *EnumType:
		n := x.Underlying.StorageBytes(c.opts.Enable16BitTypes)
		return &Layout{Type: t, Size: n, Align: n}, nil
	case *VectorType:
		if x.Count < 1 || x.Count > 4 {
			return c.fail(t, "", "vector of "+strconv.Itoa(x.Count)+" components")
		}
		e := x.Elem.StorageBytes(c.opts.Enable16BitTypes)
		al := e * x.Count
		if x.Count == 3 {
			al = e * 4
		}
		return &Layout{Type: t, Size: e * x.Count, Align: al}, nil
	case *MatrixType:
		if x.Rows < 1 || x.Rows > 4 || x.Cols < 1 || x.Cols > 4 {
			return c.fail(t, "", "matrix of "+strconv.Itoa(x.Rows)+" by "+strconv.Itoa(x.Cols))
		}
		e := x.Elem.StorageBytes(c.opts.Enable16BitTypes)
		if x.Rows == 1 || x.Cols == 1 {
			// DXC lowers a one-row or one-column matrix to a scalar or vector, since SPIR-V has no such
			// matrix; placement and size follow that vector.
			n := x.Rows * x.Cols
			var inner Type = x.Elem
			if n > 1 {
				inner = Vector(x.Elem, n)
			}
			l, err := c.of(inner, packing, depth+1)
			if err != nil {
				return nil, err
			}
			l.Type = t
			l.Packing = packing
			return l, nil
		}
		stored, per := x.Cols, x.Rows
		if packing == RowMajor {
			stored, per = x.Rows, x.Cols
		}
		vecAlign := e * per
		if per == 3 {
			vecAlign = e * 4
		}
		stride, align := vecAlign, vecAlign
		if std140 {
			stride = up(vecAlign, 16)
			align = stride
		}
		return &Layout{Type: t, Size: stored * stride, Align: align, MatrixStride: stride, Packing: packing}, nil
	case *ArrayType:
		if x.Length < 0 {
			return c.fail(t, "", "negative array length")
		}
		el, err := c.of(x.Elem, packing, depth+1)
		if err != nil {
			return nil, err
		}
		if el.Unsized {
			return c.fail(t, "", "a runtime array cannot be an array element")
		}
		align := el.Align
		if std140 {
			align = up(align, 16)
		}
		stride := up(el.Size, align)
		return &Layout{Type: t, Size: stride * x.Length, Align: align, Element: el, Length: x.Length,
			Stride: stride, Unsized: x.Length == 0}, nil
	case *Struct:
		return c.structOf(x, packing, depth)
	}
	return c.fail(t, "", t.Kind().String()+" type "+t.String()+" has no buffer layout")
}

func (c *computer) structOf(s *Struct, packing MatrixPacking, depth int) (*Layout, error) {
	offset, align := 0, 1
	explicit := false
	slots := s.Slots()
	members := make([]Member, 0, len(slots))
	for i, sl := range slots {
		f := &s.Fields[sl.Field]
		pk := packing
		switch f.Packing {
		case PackRowMajor:
			pk = RowMajor
		case PackColumnMajor:
			pk = ColumnMajor
		}
		m, err := c.of(f.Type, pk, depth+1)
		if err != nil {
			var le *Error
			if errors.As(err, &le) && le.Field == "" {
				le.Field = f.Name
			}
			return nil, err
		}
		if m.Unsized && i != len(slots)-1 {
			return c.fail(s, f.Name, "a runtime array must be the last member")
		}
		off := c.place(m, offset)
		if f.Offset != nil {
			off = *f.Offset
			if off < 0 {
				return c.fail(s, f.Name, "negative offset")
			}
			explicit = true
		}
		members = append(members, Member{Name: f.Name, Offset: off, Layout: m, Bits: sl.Bits})
		offset = off + m.Size
		if m.Align > align {
			align = m.Align
		}
	}
	if explicit {
		if err := checkOverlap(s, members); err != nil {
			return nil, err
		}
	}
	if c.rules == RulesConstant {
		align = up(align, 16)
	}
	end := 0
	for _, m := range members {
		if e := m.Offset + m.Layout.Size; e > end {
			end = e
		}
	}
	return &Layout{Type: s, Size: up(end, align), Align: align, Members: members}, nil
}

// checkOverlap fails when two members of a struct with explicit offsets share bytes; it names the one
// declared later. It sorts by offset, so it stays O(n log n) for hostile inputs.
func checkOverlap(s *Struct, members []Member) error {
	idx := make([]int, 0, len(members))
	for i, m := range members {
		if m.Layout.Size > 0 {
			idx = append(idx, i)
		}
	}
	sort.Slice(idx, func(x, y int) bool {
		a, b := members[idx[x]], members[idx[y]]
		if a.Offset != b.Offset {
			return a.Offset < b.Offset
		}
		return idx[x] < idx[y]
	})
	endIdx := -1
	for _, i := range idx {
		if endIdx >= 0 {
			prev := members[endIdx]
			if members[i].Offset < prev.Offset+prev.Layout.Size {
				later, earlier := i, endIdx
				if endIdx > i {
					later, earlier = endIdx, i
				}
				return &Error{Type: s, Field: members[later].Name, Reason: "member " + members[later].Name + " at offset " +
					strconv.Itoa(members[later].Offset) + " overlaps " + members[earlier].Name + " at offset " +
					strconv.Itoa(members[earlier].Offset)}
			}
		}
		if endIdx < 0 || members[i].Offset+members[i].Layout.Size > members[endIdx].Offset+members[endIdx].Layout.Size {
			endIdx = i
		}
	}
	return nil
}

// place returns where a member goes when the previous one ends at offset. Vectors are relaxed: placed at a
// multiple of their element size and not allowed to straddle a 16-byte boundary (Vulkan 1.2 14.5.4 with
// the relaxed vector rule); everything else at its alignment.
func (c *computer) place(m *Layout, offset int) int {
	var v *VectorType
	switch t := m.Type.(type) {
	case *VectorType:
		v = t
	case *MatrixType:
		if (t.Rows == 1 || t.Cols == 1) && t.Rows*t.Cols > 1 {
			v = Vector(t.Elem, t.Rows*t.Cols)
		}
	}
	if v == nil {
		return up(offset, m.Align)
	}
	e := v.Elem.StorageBytes(c.opts.Enable16BitTypes)
	off := up(offset, e)
	if m.Size > 16 {
		return up(offset, m.Align)
	}
	if off%16+m.Size > 16 {
		off = up(off, 16)
	}
	return off
}
