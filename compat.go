package oneshader

import (
	"errors"
	"strconv"
	"strings"
)

// ErrIncompatible is matched by errors.Is for every *IncompatibleError.
var ErrIncompatible = errors.New("oneshader: the new shader's interface differs from the old one")

// DifferenceKind says which part of a shader's interface a Difference concerns.
type DifferenceKind uint8

// Kinds of interface difference.
const (
	// DiffEntryPoint: an entry point of the old shader is gone or has another stage.
	DiffEntryPoint DifferenceKind = iota + 1
	// DiffResource: a resource was added or removed, or its kind, array size, binding or stage visibility
	// (gaining a stage) changed.
	DiffResource
	// DiffBufferLayout: a buffer, push-constant block or texel type has another byte layout or type.
	DiffBufferLayout
	// DiffVertexInput: a vertex input of an old vertex entry point was added, removed or moved, or changed
	// format.
	DiffVertexInput
	// DiffWorkgroupSize: an entry point's thread-group size changed.
	DiffWorkgroupSize
	// DiffSpecConstant: a specialization constant was removed, or its id or type changed.
	DiffSpecConstant
)

// String returns the kind's name, such as "BufferLayout".
func (k DifferenceKind) String() string {
	switch k {
	case DiffEntryPoint:
		return "EntryPoint"
	case DiffResource:
		return "Resource"
	case DiffBufferLayout:
		return "BufferLayout"
	case DiffVertexInput:
		return "VertexInput"
	case DiffWorkgroupSize:
		return "WorkgroupSize"
	case DiffSpecConstant:
		return "SpecConstant"
	}
	return "DifferenceKind(" + strconv.Itoa(int(k)) + ")"
}

// Difference is one change that would break code built against the old interface.
type Difference struct {
	// Kind is what differs.
	Kind DifferenceKind
	// Message names what changed with the old and new values, for example
	// "Frame.Tint moved from offset 64 to 80".
	Message string
}

// String returns "Kind: Message".
func (d Difference) String() string { return d.Kind.String() + ": " + d.Message }

// IncompatibleError lists the differences Compatible found, in the order of the old reflection's lists.
type IncompatibleError struct {
	// Differences lists every difference found, in a stable order.
	Differences []Difference
}

// Error lists every difference, one per line after the first.
func (e *IncompatibleError) Error() string {
	var b strings.Builder
	b.WriteString("the new shader's interface is incompatible with the old one:")
	for _, d := range e.Differences {
		b.WriteString("\n  ")
		b.WriteString(d.String())
	}
	return b.String()
}

// Is reports whether target is ErrIncompatible.
func (e *IncompatibleError) Is(target error) bool { return target == ErrIncompatible }

// ErrNilReflection is what Compatible returns when either reflection is nil, for instance the Reflection of a
// compile that failed.
var ErrNilReflection = errors.New("oneshader: Compatible needs two reflections")

// Compatible reports whether a program built against the old reflection can use the new one without
// recreating its pipeline layouts, buffers or vertex setups, which is the question hot reload asks after
// an edit. It returns nil when it can, and otherwise an *IncompatibleError (errors.Is ErrIncompatible)
// listing every difference. Edits that leave the interface alone, new entry points, new specialization
// constants, changed specialization defaults and resources visible to fewer stages are compatible. A nil
// argument is ErrNilReflection, which is not an *IncompatibleError.
func Compatible(old, updated *Reflection) error {
	if old == nil || updated == nil {
		return ErrNilReflection
	}
	diffs := Differences(old, updated)
	if len(diffs) == 0 {
		return nil
	}
	return &IncompatibleError{Differences: diffs}
}

// Differences returns what Compatible would report, without wrapping it in an error.
func Differences(old, updated *Reflection) []Difference {
	var c comparer
	c.entries(old, updated)
	c.resources(old, updated)
	c.pushConstants(old, updated)
	c.specs(old, updated)
	return c.out
}

type comparer struct{ out []Difference }

func (c *comparer) add(k DifferenceKind, msg string) {
	c.out = append(c.out, Difference{Kind: k, Message: msg})
}

func u(n uint32) string { return strconv.FormatUint(uint64(n), 10) }

func (c *comparer) entries(old, updated *Reflection) {
	for i := range old.EntryPoints {
		o := &old.EntryPoints[i]
		var n *EntryPoint
		for j := range updated.EntryPoints {
			if updated.EntryPoints[j].Name == o.Name {
				n = &updated.EntryPoints[j]
				break
			}
		}
		if n == nil {
			c.add(DiffEntryPoint, "entry point "+o.Name+" is gone")
			continue
		}
		if n.Stage != o.Stage {
			c.add(DiffEntryPoint, "entry point "+o.Name+" changed stage from "+o.Stage.String()+" to "+n.Stage.String())
			continue
		}
		if o.Stage == StageCompute && o.WorkgroupSize != n.WorkgroupSize {
			c.add(DiffWorkgroupSize, "entry point "+o.Name+" changed its workgroup size from "+sizeText(o.WorkgroupSize)+" to "+sizeText(n.WorkgroupSize))
		}
		if o.Stage == StageVertex {
			c.vertex(o, n)
		}
	}
}

func sizeText(s [3]uint32) string { return u(s[0]) + "x" + u(s[1]) + "x" + u(s[2]) }

func isVertexInput(v *StageVariable) bool { return v.BuiltIn == 0 && v.Location >= 0 }

func (c *comparer) vertex(o, n *EntryPoint) {
	where := "vertex input "
	for i := range o.Inputs {
		ov := &o.Inputs[i]
		if !isVertexInput(ov) {
			continue
		}
		var nv *StageVariable
		for j := range n.Inputs {
			if isVertexInput(&n.Inputs[j]) && n.Inputs[j].Name == ov.Name {
				nv = &n.Inputs[j]
				break
			}
		}
		pre := where + ov.Name + " of " + o.Name
		switch {
		case nv == nil:
			c.add(DiffVertexInput, pre+" was removed")
		case nv.Location != ov.Location:
			c.add(DiffVertexInput, pre+" moved from location "+strconv.Itoa(ov.Location)+" to "+strconv.Itoa(nv.Location))
		case nv.Format != ov.Format:
			c.add(DiffVertexInput, pre+" changed format from "+string(ov.Format)+" to "+string(nv.Format))
		case nv.Offset != ov.Offset:
			c.add(DiffVertexInput, pre+" moved from offset "+u(ov.Offset)+" to "+u(nv.Offset))
		}
	}
	for j := range n.Inputs {
		nv := &n.Inputs[j]
		if !isVertexInput(nv) {
			continue
		}
		found := false
		for i := range o.Inputs {
			if isVertexInput(&o.Inputs[i]) && o.Inputs[i].Name == nv.Name {
				found = true
				break
			}
		}
		if !found {
			c.add(DiffVertexInput, where+nv.Name+" of "+o.Name+" was added")
		}
	}
	if n.VertexStride != o.VertexStride {
		c.add(DiffVertexInput, "the vertex stride of "+o.Name+" changed from "+u(o.VertexStride)+" to "+u(n.VertexStride))
	}
}

func slotText(s Slot) string {
	return s.Target.String() + " set " + u(s.Set) + " binding " + u(s.Binding)
}

// compareSlots reports the first moved slot of the targets both lists have.
func compareSlots(name string, old, updated []Slot) (string, bool) {
	for _, o := range old {
		for _, n := range updated {
			if o.Target == n.Target && (o.Set != n.Set || o.Binding != n.Binding) {
				return name + " moved from " + slotText(o) + " to " + slotText(n), true
			}
		}
	}
	return "", false
}

func (c *comparer) resources(old, updated *Reflection) {
	for i := range old.Resources {
		o := &old.Resources[i]
		var n *Resource
		for j := range updated.Resources {
			if updated.Resources[j].Name == o.Name {
				n = &updated.Resources[j]
				break
			}
		}
		if n == nil {
			c.add(DiffResource, "resource "+o.Name+" was removed")
			continue
		}
		if n.Kind != o.Kind {
			c.add(DiffResource, "resource "+o.Name+" changed kind from "+o.Kind.String()+" to "+n.Kind.String())
		}
		if n.Count != o.Count {
			c.add(DiffResource, "resource "+o.Name+" changed its array size from "+u(o.Count)+" to "+u(n.Count))
		}
		if msg, moved := compareSlots("resource "+o.Name, o.Slots, n.Slots); moved {
			c.add(DiffResource, msg)
		}
		if gained := n.Stages &^ o.Stages; gained != 0 {
			c.add(DiffResource, "resource "+o.Name+" is now also visible to "+stagesText(gained)+", which its pipeline layout does not cover")
		}
		if o.Layout == nil && n.Layout == nil {
			if o.HLSLType != n.HLSLType || o.ImageFormat != n.ImageFormat {
				c.add(DiffBufferLayout, "the type of resource "+o.Name+" changed from "+o.HLSLType+" "+o.ImageFormat+" to "+n.HLSLType+" "+n.ImageFormat)
			}
		} else {
			c.typ(o.Name, o.Layout, n.Layout, 0)
		}
	}
	for j := range updated.Resources {
		n := &updated.Resources[j]
		found := false
		for i := range old.Resources {
			if old.Resources[i].Name == n.Name {
				found = true
				break
			}
		}
		if !found {
			c.add(DiffResource, "resource "+n.Name+" was added")
		}
	}
}

func stagesText(s StageSet) string {
	var parts []string
	for _, st := range []Stage{StageVertex, StagePixel, StageCompute} {
		if s.Has(st) {
			parts = append(parts, st.String())
		}
	}
	return strings.Join(parts, " and ")
}

func (c *comparer) pushConstants(old, updated *Reflection) {
	for i := range old.PushConstants {
		o := &old.PushConstants[i]
		var n *PushConstant
		for j := range updated.PushConstants {
			if updated.PushConstants[j].Name == o.Name {
				n = &updated.PushConstants[j]
				break
			}
		}
		if n == nil {
			c.add(DiffResource, "push-constant block "+o.Name+" was removed")
			continue
		}
		if gained := n.Stages &^ o.Stages; gained != 0 {
			c.add(DiffResource, "push-constant block "+o.Name+" is now also visible to "+stagesText(gained))
		}
		c.typ(o.Name, o.Layout, n.Layout, 0)
	}
	for j := range updated.PushConstants {
		found := false
		for i := range old.PushConstants {
			if old.PushConstants[i].Name == updated.PushConstants[j].Name {
				found = true
				break
			}
		}
		if !found {
			c.add(DiffResource, "push-constant block "+updated.PushConstants[j].Name+" was added")
		}
	}
}

// maxTypeDepth bounds the walk over a reflected type; real layouts are shallow.
const maxTypeDepth = 64

func (c *comparer) typ(path string, o, n *ReflectedType, depth int) {
	if o == nil || n == nil {
		if o != n {
			c.add(DiffBufferLayout, path+" gained or lost its buffer layout")
		}
		return
	}
	if depth > maxTypeDepth {
		return
	}
	if o.Kind != n.Kind || o.Scalar != n.Scalar || o.Components != n.Components || o.Rows != n.Rows || o.Cols != n.Cols {
		c.add(DiffBufferLayout, path+" changed type from "+typeText(o)+" to "+typeText(n))
		return
	}
	if o.Packing != n.Packing && o.Kind == TypeMatrix {
		c.add(DiffBufferLayout, path+" changed its matrix packing")
	}
	if o.MatrixStride != n.MatrixStride {
		c.add(DiffBufferLayout, path+" changed its matrix stride from "+u(o.MatrixStride)+" to "+u(n.MatrixStride))
	}
	switch o.Kind {
	case TypeArray:
		if o.ArrayLength != n.ArrayLength {
			c.add(DiffBufferLayout, path+" changed its array length from "+u(o.ArrayLength)+" to "+u(n.ArrayLength))
		}
		if o.ArrayStride != n.ArrayStride {
			c.add(DiffBufferLayout, path+" changed its array stride from "+u(o.ArrayStride)+" to "+u(n.ArrayStride))
		}
		c.typ(path+"[]", o.Element, n.Element, depth+1)
	case TypeStruct:
		for i := range o.Members {
			om := &o.Members[i]
			var nm *ReflectedMember
			for j := range n.Members {
				if n.Members[j].Name == om.Name {
					nm = &n.Members[j]
					break
				}
			}
			mp := path + "." + om.Name
			if nm == nil {
				c.add(DiffBufferLayout, mp+" was removed")
				continue
			}
			if nm.Offset != om.Offset {
				c.add(DiffBufferLayout, mp+" moved from offset "+u(om.Offset)+" to "+u(nm.Offset))
			}
			c.typ(mp, om.Type, nm.Type, depth+1)
		}
		for j := range n.Members {
			found := false
			for i := range o.Members {
				if o.Members[i].Name == n.Members[j].Name {
					found = true
					break
				}
			}
			if !found {
				c.add(DiffBufferLayout, path+"."+n.Members[j].Name+" was added")
			}
		}
	}
	if o.Size != n.Size {
		c.add(DiffBufferLayout, path+" changed its size from "+u(o.Size)+" to "+u(n.Size)+" bytes")
	}
}

func typeText(t *ReflectedType) string {
	switch t.Kind {
	case TypeScalar:
		return t.Scalar.String()
	case TypeVector:
		return t.Scalar.String() + u(t.Components)
	case TypeMatrix:
		return t.Scalar.String() + u(t.Rows) + "x" + u(t.Cols)
	case TypeArray:
		return "array"
	}
	if t.Name != "" {
		return "struct " + t.Name
	}
	return "struct"
}

func (c *comparer) specs(old, updated *Reflection) {
	for i := range old.SpecConstants {
		o := &old.SpecConstants[i]
		var n *SpecConstant
		for j := range updated.SpecConstants {
			if updated.SpecConstants[j].Name == o.Name {
				n = &updated.SpecConstants[j]
				break
			}
		}
		switch {
		case n == nil:
			c.add(DiffSpecConstant, "specialization constant "+o.Name+" was removed")
		case n.ID != o.ID:
			c.add(DiffSpecConstant, "specialization constant "+o.Name+" changed id from "+u(o.ID)+" to "+u(n.ID))
		case n.Scalar != o.Scalar:
			c.add(DiffSpecConstant, "specialization constant "+o.Name+" changed type from "+o.Scalar.String()+" to "+n.Scalar.String())
		}
	}
}
