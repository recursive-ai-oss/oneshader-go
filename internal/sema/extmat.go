package sema

import (
	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

// modPacking is the matrix packing a row_major or column_major qualifier asks for.
func modPacking(m syntax.Modifiers) layout.PackingOverride {
	switch {
	case m&syntax.ModRowMajor != 0:
		return layout.PackRowMajor
	case m&syntax.ModColumnMajor != 0:
		return layout.PackColumnMajor
	}
	return layout.PackDefault
}

// externalElement returns the element type a buffer variable stores (arrays of buffers looked through), nil for
// anything that is not a structured buffer or a ConstantBuffer<T>.
func externalElement(t layout.Type) layout.Type {
	for {
		a, ok := t.(*layout.ArrayType)
		if !ok {
			break
		}
		t = a.Elem
	}
	if r, ok := t.(*layout.ResourceType); ok {
		switch r.Resource {
		case layout.ConstantBuffer, layout.StructuredBuffer, layout.RWStructuredBuffer, layout.AppendStructuredBuffer, layout.ConsumeStructuredBuffer:
			return r.Element
		}
	}
	return nil
}

// externalMatrices reports, as DXC does, integer matrices that are not row_major and bool matrices stored in a
// buffer (a constant buffer, a structured buffer or the push constant block). Only float matrices have the
// column-major form in memory; the others are held as arrays of row vectors, so they are stored by rows.
func (c *checker) externalMatrices(t layout.Type, pack layout.PackingOverride, sp diag.Span) {
	c.externalMatrices1(t, pack, sp, 0)
}

func (c *checker) externalMatrices1(t layout.Type, pack layout.PackingOverride, sp diag.Span, depth int) {
	if depth > 32 || t == nil || isErr(t) {
		return
	}
	switch x := t.(type) {
	case *layout.MatrixType:
		if x.Elem.IsFloat() {
			return
		}
		if x.Elem.ScalarKind() == layout.Bool {
			c.errorf(diag.CodeBadLayout, sp, "a bool matrix cannot be stored in a buffer; use an array of bool vectors or an integer matrix")
			return
		}
		if pack == layout.PackColumnMajor || pack == layout.PackDefault && c.packing != layout.RowMajor {
			c.errorf(diag.CodeBadLayout, sp, "an integer matrix in a buffer must be row_major; add the row_major qualifier to the declaration or use #pragma pack_matrix(row_major)")
		}
	case *layout.ArrayType:
		c.externalMatrices1(x.Elem, pack, sp, depth+1)
	case *layout.Struct:
		for i := range x.Fields {
			p := pack
			if x.Fields[i].Packing != layout.PackDefault {
				p = x.Fields[i].Packing
			}
			c.externalMatrices1(x.Fields[i].Type, p, sp, depth+1)
		}
	}
}
