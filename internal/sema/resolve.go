package sema

import (
	"strings"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

// maxArrayDims is the most dimensions an array declaration may have.
const maxArrayDims = 16

// maxArrayLength is the most elements one array dimension may have.
const maxArrayLength = 65536

// maxArrayElements is the most elements all dimensions of one array may have together; a size that
// is within the per-dimension bound but multiplies out past this could not be laid out or allocated.
const maxArrayElements = 1 << 26

func (c *checker) resolveTypeExpr(sc *scope, te syntax.TypeExpr, body *Body) layout.Type {
	switch x := te.(type) {
	case *syntax.NamedType:
		return c.resolveNamed(sc, x, body)
	case *syntax.DeclaredType:
		var t layout.Type = tErr
		switch d := x.Decl.(type) {
		case *syntax.StructDecl:
			if ts := c.declareStruct(sc, d); ts != nil && ts.Type != nil {
				t = ts.Type
			}
		case *syntax.EnumDecl:
			c.declareEnum(sc, d, body)
			if d.Name != nil {
				if ts, ok := sc.local(d.Name.Text).(*TypeSym); ok && ts.Type != nil {
					t = ts.Type
				}
			} else if n := len(c.enumSyms); n > 0 {
				t = c.enumSyms[n-1].Type
			}
		}
		body.TypeExprs[te] = t
		return t
	}
	return tErr
}

// scalarByName maps HLSL scalar type names to scalar types.
func scalarByName(n string) (*layout.ScalarType, bool) {
	var k layout.ScalarKind
	switch n {
	case "bool":
		k = layout.Bool
	case "int", "int32_t":
		k = layout.Int
	case "uint", "dword", "uint32_t":
		k = layout.UInt
	case "half":
		k = layout.Half
	case "float", "float32_t":
		k = layout.Float
	case "double", "float64_t":
		k = layout.Double
	case "min16float":
		k = layout.Min16Float
	case "min10float":
		k = layout.Min10Float
	case "min16int", "min12int":
		k = layout.Min16Int
	case "min16uint":
		k = layout.Min16UInt
	case "int16_t":
		k = layout.Int16
	case "uint16_t":
		k = layout.UInt16
	case "int64_t":
		k = layout.Int64
	case "uint64_t":
		k = layout.UInt64
	case "float16_t":
		k = layout.Half
	case "bfloat16_t":
		k = layout.BFloat16
	default:
		return nil, false
	}
	return layout.Scalar(k), true
}

// needs16 reports whether the HLSL type name is a 16-bit type that DXC refuses unless 16-bit types are
// enabled.
func needs16(n string) bool { return n == "int16_t" || n == "uint16_t" || n == "float16_t" }

// splitShape splits "float3x2" into ("float", 3, 2, matrix), "uint4" into ("uint", 4, 1, vector).
func splitShape(name string) (base string, rows, cols int, k shapeKind) {
	n := len(name)
	if n < 2 {
		return "", 0, 0, shNone
	}
	d := func(b byte) bool { return b >= '1' && b <= '4' }
	if n >= 4 && d(name[n-1]) && name[n-2] == 'x' && d(name[n-3]) {
		return name[:n-3], int(name[n-3] - '0'), int(name[n-1] - '0'), shMatrix
	}
	if d(name[n-1]) {
		return name[:n-1], int(name[n-1] - '0'), 1, shVector
	}
	return "", 0, 0, shNone
}

func (c *checker) resolveNamed(sc *scope, nt *syntax.NamedType, body *Body) layout.Type {
	t := c.resolveNamedUncached(sc, nt, body)
	body.TypeExprs[nt] = t
	return t
}

func (c *checker) resolveNamedUncached(sc *scope, nt *syntax.NamedType, body *Body) layout.Type {
	q := nt.Name
	if len(q.Parts) == 0 {
		return tErr
	}
	first := q.Parts[0]
	// "unsigned int" and "signed int".
	if len(q.Parts) == 2 && !q.Global && (first.Text == "unsigned" || first.Text == "signed") {
		if s, ok := scalarByName(q.Parts[1].Text); ok && s.IsInteger() {
			if first.Text == "unsigned" {
				switch s.ScalarKind() {
				case layout.Int:
					return tUInt
				case layout.Int16:
					return c.scalarOrDisabled("uint16_t", nt.Span(), layout.Scalar(layout.UInt16))
				case layout.Int64:
					return layout.Scalar(layout.UInt64)
				}
			}
			return s
		}
	}
	if len(q.Parts) == 1 && !q.Global {
		n := first.Text
		if n == "unsigned" || n == "signed" {
			if n == "unsigned" {
				return tUInt
			}
			return tInt
		}
		sym := sc.lookup(n)
		if sym == nil {
			if t, ok := c.builtinType(sc, nt, n, body); ok {
				return t
			}
			c.undeclaredType(sc, first)
			return tErr
		}
		return c.typeFromSym(sc, sym, nt, first.Text, first.Span, body)
	}
	sym := c.lookupQualified(sc, q, true)
	if sym == nil {
		c.errorf(diag.CodeUndeclared, nt.Span(), "'%s' is not declared", q.String())
		return tErr
	}
	// An enum's own name reached through a qualified path is a type; "E::A" is a value and not valid here.
	return c.typeFromSym(sc, sym, nt, q.String(), nt.Span(), body)
}

func (c *checker) scalarOrDisabled(name string, sp diag.Span, s *layout.ScalarType) layout.Type {
	if needs16(name) && !c.opts.Enable16BitTypes {
		c.errorf(diag.CodeSixteenBitTypesOff, sp, "'%s' is a 16-bit type; turn on 16-bit types (Enable16BitTypes, or -enable-16bit-types on the command line) to use it", name)
	}
	return s
}

func (c *checker) undeclaredType(sc *scope, id syntax.Ident) {
	var cand []string
	for _, n := range sc.visibleNames() {
		if _, ok := sc.lookup(n).(*TypeSym); ok {
			cand = append(cand, n)
		}
	}
	cand = append(cand, builtinTypeNames...)
	msg := "'" + id.Text + "' is not declared; declare the type before it is used"
	if s := suggest(id.Text, cand); s != "" {
		msg = "'" + id.Text + "' is not declared. Did you mean '" + s + "'?"
	}
	c.errorf(diag.CodeUndeclared, id.Span, "%s", msg)
}

var builtinTypeNames = []string{"float", "float2", "float3", "float4", "int", "int2", "int3", "int4", "uint", "uint2", "uint3",
	"uint4", "bool", "half", "double", "float2x2", "float3x3", "float4x4", "Texture2D", "Texture3D", "TextureCube",
	"RWTexture2D", "StructuredBuffer", "RWStructuredBuffer", "ByteAddressBuffer", "RWByteAddressBuffer", "SamplerState",
	"SamplerComparisonState", "ConstantBuffer"}

func (c *checker) typeFromSym(sc *scope, sym any, nt *syntax.NamedType, name string, sp diag.Span, body *Body) layout.Type {
	ts, ok := sym.(*TypeSym)
	if !ok {
		c.errorf(diag.CodeUndeclared, sp, "'%s' is not a type", name)
		return tErr
	}
	if ts.Tmpl != nil {
		return c.instantiateStruct(sc, ts.Tmpl, nt.Args, nt.Span(), body)
	}
	if len(nt.Args) > 0 {
		c.errorf(diag.CodeBadType, nt.Span(), "'%s' is not a template and takes no type arguments", name)
	}
	return ts.Type
}

// builtinType resolves the built-in type names: scalars, vectors, matrices, resources, samplers and the
// template-like vector, matrix and CooperativeMatrix.
func (c *checker) builtinType(sc *scope, nt *syntax.NamedType, n string, body *Body) (layout.Type, bool) {
	sp := nt.Span()
	if s, ok := scalarByName(n); ok {
		return c.scalarOrDisabled(n, sp, s), true
	}
	if base, r, cc, k := splitShape(n); k != shNone {
		if s, ok := scalarByName(base); ok {
			c.scalarOrDisabled(base, sp, s)
			if s.ScalarKind() == layout.BFloat16 {
				c.errorf(diag.CodeBadType, sp, "bfloat16_t cannot be used in vectors or matrices; use scalars or CooperativeMatrix")
				return tErr, true
			}
			if k == shVector {
				return layout.Vector(s, r), true
			}
			return layout.Matrix(s, r, cc), true
		}
	}
	switch n {
	case "void":
		return tVoid, true
	case "SamplerState", "sampler":
		return layout.Sampler(false), true
	case "SamplerComparisonState":
		return layout.Sampler(true), true
	case "vector":
		return c.vectorTemplate(sc, nt, body), true
	case "matrix":
		return c.matrixTemplate(sc, nt, body), true
	case "CooperativeMatrix":
		return c.coopTemplate(sc, nt, body), true
	case "ByteAddressBuffer":
		return layout.NewResource(layout.ByteAddressBuffer, nil, 0), true
	case "RWByteAddressBuffer":
		return layout.NewResource(layout.RWByteAddressBuffer, nil, 0), true
	case "ResourceDescriptorHeap":
		return &layout.DescriptorHeapType{}, true
	case "string":
		return tErr, true
	case "RaytracingAccelerationStructure", "InputPatch", "OutputPatch", "PointStream", "LineStream", "TriangleStream", "FeedbackTexture2D":
		c.errorf(diag.CodeUnsupported, sp, "'%s' is not supported: only vertex, pixel and compute shaders can be compiled", n)
		return tErr, true
	}
	if rk, ok := resourceKindByName(n); ok {
		return c.resourceTemplate(sc, nt, rk, body), true
	}
	return nil, false
}

func resourceKindByName(n string) (layout.ResourceKind, bool) {
	n = strings.TrimPrefix(n, "RasterizerOrdered")
	if n == "TextureBuffer" {
		return layout.ConstantBuffer, true
	}
	if n == "Buffer" {
		return layout.BufferResource, true
	}
	if strings.HasPrefix(n, "RasterizerOrdered") {
		return 0, false
	}
	return layout.ParseResourceKind(n)
}

// templateArgType resolves a template argument that should be a type.
func (c *checker) templateArgType(sc *scope, a *syntax.TemplateArg, body *Body) layout.Type {
	if a.Type != nil {
		return c.resolveTypeExpr(sc, a.Type, body)
	}
	c.errorf(diag.CodeBadType, a.Span(), "a type is expected here, not a value")
	return tErr
}

// templateArgInt evaluates a template argument that should be an integer constant.
func (c *checker) templateArgInt(sc *scope, a *syntax.TemplateArg, body *Body, what string) (int64, bool) {
	fc := c.newCtx(sc, body)
	if a.Value != nil {
		return fc.constIntExpr(a.Value, what)
	}
	if nt, ok := a.Type.(*syntax.NamedType); ok && len(nt.Args) == 0 {
		fake := &syntax.NameExpr{Name: nt.Name}
		if sym := c.lookupQualified(sc, nt.Name, false); sym != nil {
			if _, isVar := sym.(*Var); isVar {
				return fc.constIntExpr(fake, what)
			}
		}
		if len(nt.Name.Parts) == 1 {
			c.errorf(diag.CodeNotConstant, a.Span(), "'%s' is not a constant; %s must be an integer constant", nt.Name.String(), what)
			return 0, false
		}
		return fc.constIntExpr(fake, what)
	}
	c.errorf(diag.CodeNotConstant, a.Span(), "%s must be an integer constant", what)
	return 0, false
}

func (c *checker) vectorTemplate(sc *scope, nt *syntax.NamedType, body *Body) layout.Type {
	if len(nt.Args) == 0 {
		return layout.Vector(tFloat, 4)
	}
	if len(nt.Args) > 2 {
		c.errorf(diag.CodeBadType, nt.Span(), "vector takes an element type and a size: vector<float, 4>")
		return tErr
	}
	et := c.templateArgType(sc, nt.Args[0], body)
	s, ok := et.(*layout.ScalarType)
	if !isErr(et) && !ok {
		c.errorf(diag.CodeBadType, nt.Args[0].Span(), "'%s' cannot be a vector element: use a scalar type such as float or int", et.String())
		return tErr
	}
	n := int64(4)
	if len(nt.Args) == 2 {
		v, okc := c.templateArgInt(sc, nt.Args[1], body, "the vector size")
		if !okc {
			return tErr
		}
		n = v
		if n < 1 || n > 4 {
			c.errorf(diag.CodeBadType, nt.Args[1].Span(), "a vector has 1 to 4 components, not %d", n)
			return tErr
		}
	}
	if s == nil {
		return tErr
	}
	if s.ScalarKind() == layout.BFloat16 {
		c.errorf(diag.CodeBadType, nt.Span(), "bfloat16_t cannot be used in vectors; use scalars or CooperativeMatrix")
		return tErr
	}
	return layout.Vector(s, int(n))
}

func (c *checker) matrixTemplate(sc *scope, nt *syntax.NamedType, body *Body) layout.Type {
	if len(nt.Args) == 0 {
		return layout.Matrix(tFloat, 4, 4)
	}
	if len(nt.Args) > 3 {
		c.errorf(diag.CodeBadType, nt.Span(), "matrix takes an element type and two sizes: matrix<float, 4, 4>")
		return tErr
	}
	et := c.templateArgType(sc, nt.Args[0], body)
	s, ok := et.(*layout.ScalarType)
	if !isErr(et) && !ok {
		c.errorf(diag.CodeBadType, nt.Args[0].Span(), "'%s' cannot be a matrix element: use a scalar type such as float", et.String())
		return tErr
	}
	r, cc := int64(4), int64(4)
	for i := 1; i < len(nt.Args); i++ {
		v, okc := c.templateArgInt(sc, nt.Args[i], body, "a matrix size")
		if !okc {
			return tErr
		}
		if v < 1 || v > 4 {
			c.errorf(diag.CodeBadType, nt.Args[i].Span(), "a matrix has 1 to 4 rows and columns, not %d", v)
			return tErr
		}
		if i == 1 {
			r = v
		} else {
			cc = v
		}
	}
	if s == nil {
		return tErr
	}
	if s.ScalarKind() == layout.BFloat16 {
		c.errorf(diag.CodeBadType, nt.Span(), "bfloat16_t cannot be used in matrices; use scalars or CooperativeMatrix")
		return tErr
	}
	return layout.Matrix(s, int(r), int(cc))
}

func (c *checker) coopTemplate(sc *scope, nt *syntax.NamedType, body *Body) layout.Type {
	bad := func(sp diag.Span, f string, a ...any) layout.Type {
		c.errorf(diag.CodeBadCooperativeMatrix, sp, f, a...)
		return tErr
	}
	if len(nt.Args) != 4 {
		return bad(nt.Span(), "CooperativeMatrix needs an element type, rows, columns and a use: CooperativeMatrix<float, 16, 16, MatrixUse::Accumulator>")
	}
	et := c.templateArgType(sc, nt.Args[0], body)
	s, ok := et.(*layout.ScalarType)
	if isErr(et) {
		return tErr
	}
	if !ok || s.IsLiteral() || s.ScalarKind() == layout.Bool {
		return bad(nt.Args[0].Span(), "'%s' cannot be a cooperative matrix element: use float, half, bfloat16_t or an integer type", et.String())
	}
	if s.IsInteger() {
		return bad(nt.Args[0].Span(), "integer cooperative matrices are not supported yet; use float, half or bfloat16_t elements")
	}
	var dims [2]int64
	for i := 0; i < 2; i++ {
		v, okc := c.templateArgInt(sc, nt.Args[1+i], body, "a cooperative matrix size")
		if !okc {
			return tErr
		}
		if v < 1 || v > 1024 {
			return bad(nt.Args[1+i].Span(), "a cooperative matrix dimension must be between 1 and 1024, not %d", v)
		}
		dims[i] = v
	}
	use, okU := c.coopUse(nt.Args[3])
	if !okU {
		return bad(nt.Args[3].Span(), "the fourth argument must be MatrixUse::A, MatrixUse::B or MatrixUse::Accumulator")
	}
	return &layout.CooperativeMatrixType{Elem: s, Rows: int(dims[0]), Cols: int(dims[1]), Use: use}
}

func (c *checker) coopUse(a *syntax.TemplateArg) (layout.CoopUse, bool) {
	var q syntax.QualifiedName
	switch {
	case a.Value != nil:
		if ne, ok := a.Value.(*syntax.NameExpr); ok {
			q = ne.Name
		}
	case a.Type != nil:
		if nt, ok := a.Type.(*syntax.NamedType); ok {
			q = nt.Name
		}
	}
	if len(q.Parts) != 2 || q.Parts[0].Text != "MatrixUse" {
		return 0, false
	}
	switch q.Parts[1].Text {
	case "A":
		return layout.CoopA, true
	case "B":
		return layout.CoopB, true
	case "Accumulator":
		return layout.CoopAccumulator, true
	}
	return 0, false
}

func (c *checker) resourceTemplate(sc *scope, nt *syntax.NamedType, rk layout.ResourceKind, body *Body) layout.Type {
	sp := nt.Span()
	var elem layout.Type = layout.Vector(tFloat, 4)
	samples := 0
	if rk == layout.ConstantBuffer || rk.IsStorageBuffer() && rk != layout.ByteAddressBuffer && rk != layout.RWByteAddressBuffer {
		elem = nil
	}
	if len(nt.Args) > 0 {
		elem = c.templateArgType(sc, nt.Args[0], body)
		if isErr(elem) {
			return tErr
		}
	} else if rk == layout.ConstantBuffer || rk.IsStorageBuffer() && elem == nil {
		c.errorf(diag.CodeBadType, sp, "%s needs an element type: %s<MyStruct>", rk.String(), rk.String())
		return tErr
	}
	if rk == layout.Texture2DMS || rk == layout.Texture2DMSArray {
		samples = 1
		if len(nt.Args) > 1 {
			if v, ok := c.templateArgInt(sc, nt.Args[1], body, "the sample count"); ok {
				samples = int(v)
			}
		}
	}
	argSpan := sp
	if len(nt.Args) > 0 {
		argSpan = nt.Args[0].Span()
	}
	switch {
	case rk.IsTexture() || rk == layout.BufferResource || rk == layout.RWBuffer:
		switch e := elem.(type) {
		case *layout.ScalarType:
			if e.IsLiteral() || e.ScalarKind() == layout.BFloat16 && false {
				c.errorf(diag.CodeBadType, argSpan, "'%s' cannot be a texel type", e.String())
				return tErr
			}
		case *layout.VectorType:
		default:
			c.errorf(diag.CodeBadType, argSpan, "%s needs a scalar or vector element type such as float4, not '%s'", rk.String(), elem.String())
			return tErr
		}
	case rk == layout.ConstantBuffer:
		if _, ok := elem.(*layout.Struct); !ok {
			c.errorf(diag.CodeBadType, argSpan, "ConstantBuffer needs a struct type, not '%s'; declare a struct that holds the values", elem.String())
			return tErr
		}
	case rk.IsStorageBuffer():
		if elem != nil && (containsResource(elem) || elem.Kind() == layout.KindVoid) {
			c.errorf(diag.CodeBadType, argSpan, "%s cannot hold '%s': use a numeric type or a struct of numeric members", rk.String(), elem.String())
			return tErr
		}
	}
	return layout.NewResource(rk, elem, samples)
}

// applyDims wraps base in the array dimensions of a declarator; a nil dimension is a runtime array.
func (c *checker) applyDims(sc *scope, base layout.Type, dims []syntax.Expr, body *Body, at diag.Span) layout.Type {
	if len(dims) == 0 {
		return base
	}
	if len(dims) > maxArrayDims {
		c.errorf(diag.CodeLimit, at, "an array can have at most %d dimensions, this one has %d; flatten it into fewer dimensions", maxArrayDims, len(dims))
		return tErr
	}
	lens := make([]int, len(dims))
	total := 1
	fc := c.newCtx(sc, body)
	for i, d := range dims {
		if d == nil {
			continue
		}
		v, ok := fc.constIntExpr(d, "an array size")
		if !ok {
			return tErr
		}
		if v < 1 || v > maxArrayLength {
			c.errorf(diag.CodeNotConstant, d.Span(), "an array size must be between 1 and %d, not %d", maxArrayLength, v)
			return tErr
		}
		lens[i] = int(v)
		if total *= int(v); total > maxArrayElements {
			c.errorf(diag.CodeLimit, d.Span(), "an array can have at most %d elements in all, these dimensions make more; use fewer or smaller dimensions", maxArrayElements)
			return tErr
		}
	}
	if sz, ok := c.sizeBytes(base); ok && sz > 0 && int64(total) > c.opts.MaxArrayBytes/sz {
		c.errorf(diag.CodeLimit, at, "this array is more than %d bytes (Limits.MaxArrayBytes); use fewer or smaller dimensions", c.opts.MaxArrayBytes)
		return tErr
	}
	t := base
	for i := len(lens) - 1; i >= 0; i-- {
		t = layout.Array(t, lens[i])
	}
	return t
}

// sizeBytes is the storage size of t as a buffer would hold it; ok is false for types with no layout
// (resources, samplers, runtime-sized arrays' elements still count as one element).
func (c *checker) sizeBytes(t layout.Type) (int64, bool) {
	l, err := layout.Compute(t, layout.RulesStorage, layout.Options{Enable16BitTypes: c.opts.Enable16BitTypes, DefaultMatrixPacking: c.opts.DefaultMatrixPacking})
	if err != nil {
		return 0, false
	}
	return int64(l.Size), true
}
