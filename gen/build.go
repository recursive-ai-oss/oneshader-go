package gen

import (
	"fmt"
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader"
	"recursiveai.org/go/oneshader/layout"
)

// unit is one compile result: the only one, or one variant of a file.
type unit struct {
	name string
	res  *oneshader.Result
	v    *Variant
}

// goTy is a Go type expression with the size and alignment Go gives it.
type goTy struct {
	expr        string
	size, align uint32
}

// field is one struct member after layout resolution.
type field struct {
	goName, hlsl string
	array        bool
	offset       uint32
	ty           goTy
}

type structDecl struct {
	goName string
	hlsl   string
	body   string
	size   uint32
	doc    string
}

// layoutCheck is what the compile-time checks assert about one generated type: its size and, for a struct
// that mirrors a shader type, the offset of each field.
type layoutCheck struct {
	typ    string
	size   uint32
	fields []fieldOffset
}

type fieldOffset struct {
	name   string
	offset uint32
}

type structEntry struct {
	body   string
	goName string
	size   uint32
}

type generator struct {
	o        Options
	src      string
	units    []unit
	class    string // identifier prefix, already cased for accessibility
	stem     string
	names    map[string]string // top-level identifier -> what it is for
	structs  map[string][]structEntry
	decls    []structDecl
	mats     map[string]goTy // matrix shape -> type
	matBase  map[string]int
	matDecls []string
	pads     map[string]goTy
	padDecls []string
	blobs    []File
	embeds   []string // "//go:embed" declarations
	body     strings.Builder
	tests    []string // statements for the generated test
	checks   []layoutCheck
	targets  []oneshader.Target
}

func newGenerator(o Options, src string, units []unit) *generator {
	g := &generator{o: o, src: src, units: units, names: map[string]string{}, structs: map[string][]structEntry{},
		mats: map[string]goTy{}, matBase: map[string]int{}, pads: map[string]goTy{}}
	class := o.Class
	if class == "" {
		class = pascalName(baseStem(src))
	}
	if o.Unexported {
		class = lowerFirst(class)
		if class != "" && class[0] != '_' && !(class[0] >= 'a' && class[0] <= 'z') {
			class = "_" + class
		}
	} else {
		class = upperFirst(class)
		if class != "" && class[0] == '_' {
			class = "X" + class
		}
	}
	g.class = class
	g.stem = o.Stem
	if g.stem == "" {
		g.stem = fileStem(baseStem(src))
	}
	g.targets = units[0].res.Reflection.Targets
	return g
}

// ident reserves a top-level identifier, failing when it is taken.
func (g *generator) ident(suffix, what string) (string, error) {
	n := g.class + suffix
	if prev, ok := g.names[n]; ok {
		return "", errf(CodeNameClash, "the generated name %s is used for both %s and %s; rename one of them or choose another class name", n, prev, what)
	}
	g.names[n] = what
	return n, nil
}

func (g *generator) hasTarget(t oneshader.Target) bool {
	for _, x := range g.targets {
		if x == t {
			return true
		}
	}
	return false
}

// ---- types ----

func scalarGo(k layout.ScalarKind, size uint32) (string, uint32, bool) {
	switch k {
	case layout.Bool, layout.UInt:
		return "uint32", 4, true
	case layout.Int:
		return "int32", 4, true
	case layout.Int16, layout.Min16Int:
		if size == 2 {
			return "int16", 2, true
		}
		return "int32", 4, true
	case layout.UInt16, layout.Min16UInt:
		if size == 2 {
			return "uint16", 2, true
		}
		return "uint32", 4, true
	case layout.Int64:
		return "int64", 8, true
	case layout.UInt64:
		return "uint64", 8, true
	case layout.Half, layout.Min16Float, layout.Min10Float:
		if size == 2 {
			return "shader.Float16", 2, true
		}
		return "float32", 4, true
	case layout.BFloat16:
		return "shader.Float16", 2, true
	case layout.Float:
		return "float32", 4, true
	case layout.Double:
		return "float64", 8, true
	}
	return "", 0, false
}

func roundUp(n, a uint32) uint32 {
	if a == 0 {
		return n
	}
	return (n + a - 1) / a * a
}

// typeOf maps a reflected buffer type to Go. what names the member for error messages.
func (g *generator) typeOf(t *oneshader.ReflectedType, what string) (goTy, error) {
	switch t.Kind {
	case oneshader.TypeScalar:
		s, a, ok := scalarGo(t.Scalar, t.Size)
		if !ok {
			return goTy{}, errf(CodeUnsupportedMember, "%s has the type %s, which has no buffer layout", what, t.Scalar)
		}
		return goTy{s, a, a}, nil
	case oneshader.TypeVector:
		s, a, ok := scalarGo(t.Scalar, t.Size/maxU(t.Components, 1))
		if !ok {
			return goTy{}, errf(CodeUnsupportedMember, "%s has the type %s, which has no buffer layout", what, t.Scalar)
		}
		return goTy{"[" + strconv.Itoa(int(t.Components)) + "]" + s, a * t.Components, a}, nil
	case oneshader.TypeMatrix:
		return g.matrixOf(t, what)
	case oneshader.TypeArray:
		if t.ArrayLength == 0 {
			return goTy{}, errf(CodeUnsupportedMember, "%s is a runtime-sized array, which a Go struct cannot hold; declare a fixed size or read it from a buffer", what)
		}
		el, err := g.typeOf(t.Element, what)
		if err != nil {
			return goTy{}, err
		}
		if t.ArrayStride != el.size {
			if t.ArrayStride < el.size {
				return goTy{}, errf(CodeUnsupportedMember, "%s: the array stride %d is smaller than its element (%d bytes)", what, t.ArrayStride, el.size)
			}
			el, err = g.padded(el, t.ArrayStride, what)
			if err != nil {
				return goTy{}, err
			}
		}
		return goTy{"[" + strconv.Itoa(int(t.ArrayLength)) + "]" + el.expr, el.size * t.ArrayLength, el.align}, nil
	case oneshader.TypeStruct:
		return g.structOf(t, what)
	}
	return goTy{}, errf(CodeUnsupportedMember, "%s has a type the generator cannot express", what)
}

func maxU(a, b uint32) uint32 {
	if a > b {
		return a
	}
	return b
}

// padded wraps el in a struct that ends stride bytes after it starts, for arrays whose stride exceeds the
// element (std140 arrays of scalars and vectors).
func (g *generator) padded(el goTy, stride uint32, what string) (goTy, error) {
	key := el.expr + "/" + strconv.Itoa(int(stride))
	if t, ok := g.pads[key]; ok {
		return t, nil
	}
	if roundUp(stride, el.align) != stride {
		return goTy{}, errf(CodeUnsupportedMember, "%s: the array stride %d is not a multiple of its element's alignment %d", what, stride, el.align)
	}
	// The wrapper is an implementation detail of one field's type, so it is not exported.
	name := lowerFirst(g.class) + "Padded" + strconv.Itoa(len(g.pads))
	if prev, ok := g.names[name]; ok {
		return goTy{}, errf(CodeNameClash, "the generated name %s is used for both %s and an array element wrapper; rename one of them or choose another class name", name, prev)
	}
	g.names[name] = "an array element wrapper"
	g.checks = append(g.checks, layoutCheck{typ: name, size: stride})
	t := goTy{name, stride, el.align}
	g.pads[key] = t
	g.padDecls = append(g.padDecls, fmt.Sprintf("// %s is an array element of %s followed by %d bytes of padding, the array's stride being %d.\ntype %s struct {\n\tV %s\n\t_ [%d]byte\n}\n",
		name, el.expr, stride-el.size, stride, name, el.expr, stride-el.size))
	return t, nil
}

// matrixOf declares the type of a matrix member: a flat array of the buffer's words with At and Set that take
// HLSL's (row, column), whatever the packing.
func (g *generator) matrixOf(t *oneshader.ReflectedType, what string) (goTy, error) {
	if t.Rows == 0 || t.Cols == 0 {
		return goTy{}, errf(CodeUnsupportedMember, "%s is an empty matrix", what)
	}
	sg, a, ok := scalarGo(t.Scalar, 4)
	if !ok || a != 4 || t.Scalar == layout.Half || t.Scalar == layout.Double || t.Scalar == layout.Int64 || t.Scalar == layout.UInt64 || t.Scalar == layout.Int16 || t.Scalar == layout.UInt16 || t.Scalar == layout.BFloat16 {
		return goTy{}, errf(CodeUnsupportedMember, "%s is a matrix of %s elements; split it into vectors, since only 32-bit matrices are generated", what, t.Scalar)
	}
	row := t.Packing == layout.RowMajor
	pack := "Col"
	if row {
		pack = "Row"
	}
	short := strings.TrimPrefix(sg, "shader.")
	base := "Matrix" + strconv.Itoa(int(t.Rows)) + "x" + strconv.Itoa(int(t.Cols)) + pack + upperFirst(short)
	key := base + "/" + strconv.Itoa(int(t.MatrixStride)) + "/" + strconv.Itoa(int(t.Size))
	if m, ok := g.mats[key]; ok {
		return m, nil
	}
	suffix := base
	if n := g.matBase[base]; n > 0 {
		suffix = base + "_" + strconv.Itoa(n)
	}
	g.matBase[base]++
	name := g.class + suffix
	words := t.Size / 4
	// Index of element (i, j) in the flat array.
	idx := func(i, j uint32) uint32 {
		if row {
			return (i*t.MatrixStride + j*4) / 4
		}
		return (j*t.MatrixStride + i*4) / 4
	}
	if idx(t.Rows-1, t.Cols-1) >= words {
		return goTy{}, errf(CodeUnsupportedMember, "%s: the matrix layout does not fit in its %d bytes", what, t.Size)
	}
	if _, err := g.ident(suffix, "a matrix type"); err != nil {
		return goTy{}, err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "// %s holds a %dx%d %s matrix in the shader's %s-major buffer layout (%d bytes). At and Set take HLSL's\n// (row, column), so At(i, j) is M[i][j] whatever the packing.\n", name, t.Rows, t.Cols, short, strings.ToLower(pack), t.Size)
	fmt.Fprintf(&b, "type %s struct {\n\traw [%d]%s\n}\n\n", name, words, sg)
	stride := t.MatrixStride / 4
	index := fmt.Sprintf("j*%d + i", stride)
	if row {
		index = fmt.Sprintf("i*%d + j", stride)
	}
	fmt.Fprintf(&b, "func (m *%s) at(i, j int) int {\n\tif uint(i) >= %d || uint(j) >= %d {\n\t\tpanic(\"matrix index out of range\")\n\t}\n\treturn %s\n}\n\n", name, t.Rows, t.Cols, index)
	fmt.Fprintf(&b, "// At returns element (i, j), counting from zero; it panics outside the matrix, as indexing a slice does.\nfunc (m *%s) At(i, j int) %s { return m.raw[m.at(i, j)] }\n\n", name, sg)
	fmt.Fprintf(&b, "// Set stores element (i, j), counting from zero; it panics outside the matrix, as indexing a slice does.\nfunc (m *%s) Set(i, j int, v %s) { m.raw[m.at(i, j)] = v }\n", name, sg)
	g.matDecls = append(g.matDecls, b.String())
	g.checks = append(g.checks, layoutCheck{typ: name, size: words * 4})
	m := goTy{name, words * 4, 4}
	g.mats[key] = m
	// The generated test sets every element and finds it at the expected word.
	var tb strings.Builder
	fmt.Fprintf(&tb, "\tt.Run(%q, func(t *testing.T) {\n\t\tfor i := 0; i < %d; i++ {\n\t\t\tfor j := 0; j < %d; j++ {\n\t\t\t\tvar m %s\n\t\t\t\tm.Set(i, j, 1)\n", name, t.Rows, t.Cols, name)
	fmt.Fprintf(&tb, "\t\t\t\tidx := %s\n", strings.ReplaceAll(strings.ReplaceAll(index, "j*", "j*"), "i*", "i*"))
	fmt.Fprintf(&tb, "\t\t\t\tfor k, w := range m.raw {\n\t\t\t\t\tif (w == 1) != (k == idx) {\n\t\t\t\t\t\tt.Fatalf(\"element (%%d,%%d): word %%d = %%v\", i, j, k, w)\n\t\t\t\t\t}\n\t\t\t\t\tif m.At(i, j) != 1 {\n\t\t\t\t\t\tt.Fatalf(\"At(%%d,%%d) != 1\", i, j)\n\t\t\t\t\t}\n\t\t\t\t}\n\t\t\t}\n\t\t}\n\t})\n")
	g.tests = append(g.tests, tb.String())
	return m, nil
}

// structOf resolves a reflected struct to a declared Go struct.
func (g *generator) structOf(t *oneshader.ReflectedType, what string) (goTy, error) {
	var ms []field
	used := map[string]string{}
	for _, m := range t.Members {
		ty, err := g.typeOf(m.Type, what+"."+m.Name)
		if err != nil {
			return goTy{}, err
		}
		gn := fieldName(m.Name)
		if prev, ok := used[gn]; ok {
			return goTy{}, errf(CodeNameClash, "%s: the members %s and %s both become the Go field %s; rename one", what, prev, m.Name, gn)
		}
		used[gn] = m.Name
		ms = append(ms, field{goName: gn, hlsl: m.Name, offset: m.Offset, ty: ty, array: m.Type.Kind == oneshader.TypeArray})
	}
	return g.declareStruct(t.Name, what, ms, t.Size)
}

func fieldName(s string) string {
	if s == "" {
		return "X"
	}
	if s[0] >= 'a' && s[0] <= 'z' {
		return upperFirst(s)
	}
	if s[0] >= 'A' && s[0] <= 'Z' {
		return s
	}
	return "X" + s
}

// declareStruct lays the members out with explicit padding. size is the byte size the layout demands.
func (g *generator) declareStruct(hlsl, what string, ms []field, size uint32) (goTy, error) {
	var b strings.Builder
	var cur, align uint32 = 0, 1
	pad := 0
	for _, f := range ms {
		if f.offset < cur {
			return goTy{}, errf(CodeUnsupportedMember, "%s: member %s at offset %d overlaps the member before it (which ends at %d), so it has no Go struct form; split the overlapping members into separate buffers", what, f.hlsl, f.offset, cur)
		}
		if f.offset > cur {
			fmt.Fprintf(&b, "\t_ [%d]byte\n", f.offset-cur)
			pad++
			cur = f.offset
		}
		if cur%f.ty.align != 0 {
			return goTy{}, errf(CodeUnsupportedMember, "%s: member %s sits at offset %d, which a Go %s cannot take (alignment %d)", what, f.hlsl, cur, f.ty.expr, f.ty.align)
		}
		tag := fmt.Sprintf("hlsl:%q", f.hlsl)
		if f.array {
			tag += " array:\"true\""
		}
		fmt.Fprintf(&b, "\t%s %s `%s`\n", f.goName, f.ty.expr, tag)
		cur += f.ty.size
		if f.ty.align > align {
			align = f.ty.align
		}
	}
	if cur > size {
		return goTy{}, errf(CodeUnsupportedMember, "%s: members end at byte %d, past the layout's size %d", what, cur, size)
	}
	if size > cur {
		fmt.Fprintf(&b, "\t_ [%d]byte\n", size-cur)
	}
	if roundUp(size, align) != size {
		return goTy{}, errf(CodeUnsupportedMember, "%s: its size %d is not a multiple of the alignment %d that Go needs for its members", what, size, align)
	}
	body := b.String()
	key := hlsl
	for _, e := range g.structs[key] {
		if e.body == body {
			return goTy{e.goName, size, align}, nil
		}
	}
	suffix := hlsl
	if n := len(g.structs[key]); n > 0 {
		suffix += "_" + strconv.Itoa(n)
	}
	name, err := g.ident(suffix, "the struct "+hlsl)
	if err != nil {
		return goTy{}, err
	}
	g.structs[key] = append(g.structs[key], structEntry{body, name, size})
	g.decls = append(g.decls, structDecl{goName: name, hlsl: hlsl, body: body, size: size, doc: what})
	chk := layoutCheck{typ: name, size: size}
	for _, f := range ms {
		chk.fields = append(chk.fields, fieldOffset{f.goName, f.offset})
	}
	g.checks = append(g.checks, chk)
	// Test lines: size and offsets through reflect.
	var tb strings.Builder
	fmt.Fprintf(&tb, "\tt.Run(%q, func(t *testing.T) {\n\t\ttyp := reflect.TypeOf(%s{})\n\t\tif typ.Size() != %d {\n\t\t\tt.Errorf(\"size %%d, want %d\", typ.Size())\n\t\t}\n\t\tif %sSize != %d {\n\t\t\tt.Errorf(\"%sSize = %%d, want %d\", %sSize)\n\t\t}\n", name, name, size, size, name, size, name, size, name)
	for _, f := range ms {
		fmt.Fprintf(&tb, "\t\tif f, ok := typ.FieldByName(%q); !ok || f.Offset != %d {\n\t\t\tt.Errorf(\"field %s: %%v, want offset %d\", f)\n\t\t}\n", f.goName, f.offset, f.goName, f.offset)
	}
	tb.WriteString("\t})\n")
	g.tests = append(g.tests, tb.String())
	return goTy{name, size, align}, nil
}
