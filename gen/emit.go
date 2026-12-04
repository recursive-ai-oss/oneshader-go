package gen

import (
	"bytes"
	"fmt"
	"go/format"
	"sort"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"recursiveai.org/go/oneshader"
	"recursiveai.org/go/oneshader/msl"
	"recursiveai.org/go/oneshader/wgsl"
)

var targetInfo = []struct {
	t    oneshader.Target
	name string // shader.Target constant
	ext  string
}{
	{oneshader.TargetSPIRV, "SPIRV", ".spv"},
	{oneshader.TargetMSL, "MSL", ".metal"},
	{oneshader.TargetWGSL, "WGSL", ".wgsl"},
	{oneshader.TargetIR, "IR", ".ir"},
	{oneshader.TargetDXIL, "DXIL", ".dxil"},
}

const mslVertexBufferIndex = 30

func stageConst(s oneshader.Stage) string {
	return "shader." + s.String()
}

func stagesExpr(s oneshader.StageSet) string {
	var parts []string
	for _, st := range []oneshader.Stage{oneshader.StageVertex, oneshader.StagePixel, oneshader.StageCompute} {
		if s.Has(st) {
			parts = append(parts, "shader.Stages"+st.String())
		}
	}
	if len(parts) == 0 {
		return "0"
	}
	return strings.Join(parts, " | ")
}

func kindConst(k oneshader.ResourceKind) string { return "shader." + k.String() }

// slot picks the Vulkan-numbered slot, which WebGPU shares, falling back to Metal's when only Msl was selected.
func slotOf(ss []oneshader.Slot, t oneshader.Target) (oneshader.Slot, bool) {
	for _, s := range ss {
		if s.Target == t {
			return s, true
		}
	}
	return oneshader.Slot{}, false
}

func vkSlot(ss []oneshader.Slot) oneshader.Slot {
	for _, t := range []oneshader.Target{oneshader.TargetSPIRV, oneshader.TargetWGSL, oneshader.TargetMSL, oneshader.TargetIR, oneshader.TargetDXIL} {
		if s, ok := slotOf(ss, t); ok {
			return s
		}
	}
	return oneshader.Slot{}
}

// slotsLit is the Slots array literal of a shader.Resource or shader.PushBlock: one valid slot for each
// selected target that has one, in target order. The second result is empty when there is none.
func slotsLit(field string, ss []oneshader.Slot, skip func(oneshader.Target) bool) string {
	var parts []string
	for _, ti := range targetInfo {
		if skip != nil && skip(ti.t) {
			continue
		}
		if s, ok := slotOf(ss, ti.t); ok {
			parts = append(parts, fmt.Sprintf("shader.%s: {Valid: true, Set: %d, Binding: %d}", ti.name, s.Set, s.Binding))
		}
	}
	if len(parts) == 0 {
		return ""
	}
	return fmt.Sprintf(", %s: [shader.NumTargets]shader.Slot{%s}", field, strings.Join(parts, ", "))
}

// resourceLit is the shader.Resource literal of r, with the stage set to stages.
func resourceLit(r *oneshader.Resource, stages oneshader.StageSet) string {
	var b strings.Builder
	fmt.Fprintf(&b, "{Name: %q, Kind: %s, Count: %d", r.Name, kindConst(r.Kind), r.Count)
	if r.Count == 0 {
		b.WriteString(", Unbounded: true")
	}
	switch r.Heap {
	case oneshader.HeapResource:
		b.WriteString(", Heap: shader.HeapResource")
	case oneshader.HeapSampler:
		b.WriteString(", Heap: shader.HeapSampler")
	}
	fmt.Fprintf(&b, ", Stages: %s", stagesExpr(stages))
	// A heap that DXIL splits by element type has one DXIL slot per range: the first goes in Slots, the
	// rest in DXILMore.
	b.WriteString(slotsLit("Slots", r.Slots, nil))
	b.WriteString(dxilMore(r.Slots))
	b.WriteString(slotsLit("CounterSlots", r.CounterSlots, nil))
	b.WriteString("}")
	return b.String()
}

// dxilMore is the DXILMore field of a shader.Resource literal: the DXIL ranges after the first.
func dxilMore(slots []oneshader.Slot) string {
	var rest []string
	seen := 0
	for _, s := range slots {
		if s.Target != oneshader.TargetDXIL {
			continue
		}
		seen++
		if seen > 1 {
			rest = append(rest, fmt.Sprintf("{%d, %d}", s.Set, s.Binding))
		}
	}
	if len(rest) == 0 {
		return ""
	}
	return ", DXILMore: []shader.DXILSlot{" + strings.Join(rest, ", ") + "}"
}

func pushLit(p *oneshader.PushConstant) string {
	var b strings.Builder
	size := uint32(0)
	if p.Layout != nil {
		size = p.Layout.Size
	}
	fmt.Fprintf(&b, "{Name: %q, Size: %d, Stages: %s", p.Name, size, stagesExpr(p.Stages))
	// Vulkan addresses push constants by offset, so the SPIR-V and IR targets have no slot.
	b.WriteString(slotsLit("Slots", p.Slots, func(t oneshader.Target) bool { return t == oneshader.TargetSPIRV || t == oneshader.TargetIR }))
	b.WriteString("}")
	return b.String()
}

func (g *generator) w(format string, args ...any) { fmt.Fprintf(&g.body, format, args...) }

// vertexFields turns a vertex entry's inputs into struct members.
func (g *generator) vertexFields(ep *oneshader.EntryPoint) ([]field, uint32, error) {
	var fs []field
	used := map[string]string{}
	for _, v := range ep.Inputs {
		if v.BuiltIn != oneshader.BuiltInNone {
			continue
		}
		name := v.Name
		if i := strings.LastIndexByte(name, '.'); i >= 0 {
			name = name[i+1:]
		}
		ty := vertexGo(string(v.Format), v.Offset)
		gn := fieldName(name)
		if prev, ok := used[gn]; ok {
			return nil, 0, errf(CodeNameClash, "vertex inputs %s and %s both become the Go field %s; rename one", prev, name, gn)
		}
		used[gn] = name
		fs = append(fs, field{goName: gn, hlsl: name, offset: v.Offset, ty: ty})
	}
	return fs, ep.VertexStride, nil
}

// vertexGo maps a vertex format name to the Go type of one attribute. Packed and normalised formats are the raw
// bits; an attribute that would sit misaligned for its Go type becomes bytes.
func vertexGo(format string, off uint32) goTy {
	i := 0
	for i < len(format) && (format[i] < '0' || format[i] > '9') {
		i++
	}
	prefix := format[:i]
	w := 0
	for i < len(format) && format[i] >= '0' && format[i] <= '9' {
		w = w*10 + int(format[i]-'0')
		i++
	}
	n := 1
	if i < len(format) && format[i] == 'x' {
		n = int(format[i+1] - '0')
	}
	total := uint32(4)
	if w != 0 {
		total = uint32(w / 8 * n)
	}
	bytesTy := goTy{"[" + strconv.Itoa(int(total)) + "]byte", total, 1}
	var lane string
	var la uint32
	switch {
	case prefix == "float" && w == 32:
		lane, la = "float32", 4
	case prefix == "float" && w == 16:
		lane, la = "shader.Float16", 2
	case prefix == "float" && w == 64:
		lane, la = "float64", 8
	case prefix == "uint" && w == 32 || prefix == "sint" && w == 32:
		lane, la = map[string]string{"uint": "uint32", "sint": "int32"}[prefix], 4
	case prefix == "uint" && w == 16 || prefix == "sint" && w == 16:
		lane, la = map[string]string{"uint": "uint16", "sint": "int16"}[prefix], 2
	case prefix == "uint" && w == 8 || prefix == "sint" && w == 8:
		lane, la = map[string]string{"uint": "uint8", "sint": "int8"}[prefix], 1
	case (prefix == "unorm" || prefix == "snorm") && (w == 8 || w == 16):
		// Raw bits in one integer where it fits, so a packed colour is a single word.
		switch total {
		case 2:
			lane, la, n = "uint16", 2, 1
		case 4:
			lane, la, n = "uint32", 4, 1
		default:
			lane, la = "uint"+strconv.Itoa(w), uint32(w/8)
		}
	case total == 4 && (strings.HasPrefix(format, "unorm10") || strings.HasPrefix(format, "unorm")):
		lane, la, n = "uint32", 4, 1
	default:
		return bytesTy
	}
	if off%la != 0 {
		return bytesTy
	}
	if n == 1 {
		return goTy{lane, la, la}
	}
	return goTy{"[" + strconv.Itoa(n) + "]" + lane, la * uint32(n), la}
}

func vertexFormatName(f string) string { return f }

// ---- run ----

func (g *generator) run() error {
	single := g.o.Variants == nil
	var out strings.Builder
	_ = out
	// 1. Structs, in unit and declaration order.
	type unitInfo struct {
		resStruct []string // go name per resource ("" when none)
		push      []string
		vertex    map[string]string // entry name -> go struct
		vstride   map[string]uint32
	}
	infos := make([]unitInfo, len(g.units))
	for ui, u := range g.units {
		r := u.res.Reflection
		info := unitInfo{vertex: map[string]string{}, vstride: map[string]uint32{}}
		for i := range r.Resources {
			res := &r.Resources[i]
			name := ""
			if res.Layout != nil && res.Layout.Kind == oneshader.TypeStruct {
				lay := res.Layout
				if res.Kind == oneshader.KindConstantBuffer || lay.Name == "" {
					// A constant buffer's struct is named after the buffer, not after the T of ConstantBuffer<T>.
					cp := *lay
					cp.Name = res.Name
					lay = &cp
				}
				ty, err := g.typeOf(lay, res.Name)
				if err != nil {
					return fileErr(r.SourceName, err)
				}
				name = ty.expr
			}
			info.resStruct = append(info.resStruct, name)
		}
		for i := range r.PushConstants {
			p := &r.PushConstants[i]
			name := ""
			if p.Layout != nil && p.Layout.Kind == oneshader.TypeStruct {
				logical := "PushConstants"
				if len(r.PushConstants) > 1 {
					logical = p.Name + "PushConstants"
				}
				cp := *p.Layout
				cp.Name = logical
				ty, err := g.typeOf(&cp, "push constants "+p.Name)
				if err != nil {
					return fileErr(r.SourceName, err)
				}
				name = ty.expr
			}
			info.push = append(info.push, name)
		}
		for i := range r.EntryPoints {
			ep := &r.EntryPoints[i]
			if ep.Stage != oneshader.StageVertex {
				continue
			}
			fs, stride, err := g.vertexFields(ep)
			if err != nil {
				return fileErr(r.SourceName, err)
			}
			if len(fs) == 0 {
				continue
			}
			ty, err := g.declareStruct(ep.Name+"Vertex", "the vertex input of "+ep.Name, fs, stride)
			if err != nil {
				return fileErr(r.SourceName, err)
			}
			info.vertex[ep.Name] = ty.expr
		}
		infos[ui] = info
	}
	// 2. Declarations.
	g.w("// Code generated by oneshader. DO NOT EDIT.\n// source: %s\n\npackage %s\n\n", commentText(g.src), g.o.Package)
	if single && len(g.units[0].res.Reflection.EntryPoints) > 0 {
		g.w("import (\n\t_ \"embed\"\n\n\t\"recursiveai.org/go/oneshader/pipeline\"\n\t\"recursiveai.org/go/oneshader/shader\"\n)\n\n")
	} else {
		g.w("import (\n\t_ \"embed\"\n\n\t\"recursiveai.org/go/oneshader/shader\"\n)\n\n")
	}
	for _, m := range g.matDecls {
		g.w("%s\n", m)
	}
	for _, p := range g.padDecls {
		g.w("%s\n", p)
	}
	for _, d := range g.decls {
		g.w("// %s mirrors %s (%d bytes); its fields sit at the offsets the shader uses on every target.\ntype %s struct {\n%s}\n\n", d.goName, d.doc, d.size, d.goName, d.body)
		g.w("// %sSize is the size of %s in bytes.\nconst %sSize = %d\n\n", d.goName, d.goName, d.goName, d.size)
	}
	if single {
		if err := g.emitUnit(g.units[0], 0, false); err != nil {
			return err
		}
	} else if err := g.emitVariants(); err != nil {
		return err
	}
	return nil
}

func fileErr(src string, err error) error {
	if e, ok := err.(*Error); ok {
		return &Error{Code: e.Code, Message: e.Message}
	}
	return err
}

// blob registers an embedded blob and returns the variable that holds it.
func (g *generator) blob(entry string, t oneshader.Target, variant string, data []byte) string {
	n := len(g.blobs)
	v := "gen" + upperFirst(strings.TrimLeft(g.class, "_")) + "Blob" + strconv.Itoa(n)
	ext := ""
	for _, ti := range targetInfo {
		if ti.t == t {
			ext = ti.ext
		}
	}
	name := g.stem + "_" + fileStem(entry)
	if variant != "" {
		name = g.stem + "_" + fileStem(variant) + "_" + fileStem(entry)
	}
	name += ext
	g.blobs = append(g.blobs, File{Name: name, Data: data})
	g.embeds = append(g.embeds, fmt.Sprintf("//go:embed %s\nvar %s []byte\n\n", name, v))
	return v
}

// embedData registers a data file the source embeds and returns the variable that holds it.
func (g *generator) embedData(name string, data []byte) string {
	v := "gen" + upperFirst(strings.TrimLeft(g.class, "_")) + "Blob" + strconv.Itoa(len(g.blobs))
	g.blobs = append(g.blobs, File{Name: name, Data: data})
	g.embeds = append(g.embeds, fmt.Sprintf("//go:embed %s\nvar %s []byte\n\n", name, v))
	return v
}

func (g *generator) entryLit(u unit, ep *oneshader.EntryPoint) string {
	r := u.res.Reflection
	var b strings.Builder
	fmt.Fprintf(&b, "&shader.Entry{\n\t\tName: %q,\n\t\tStage: %s,\n", ep.Name, stageConst(ep.Stage))
	var blobs []string
	for _, ti := range targetInfo {
		for i := range u.res.Blobs {
			bl := &u.res.Blobs[i]
			if bl.Entry == ep.Name && bl.Target == ti.t {
				blobs = append(blobs, fmt.Sprintf("shader.%s: %s", ti.name, g.blob(ep.Name, ti.t, u.name, bl.Data)))
			}
		}
	}
	if len(blobs) > 0 {
		fmt.Fprintf(&b, "\t\tBlobs: [shader.NumTargets][]byte{%s},\n", strings.Join(blobs, ", "))
	}
	if g.hasTarget(oneshader.TargetMSL) {
		fmt.Fprintf(&b, "\t\tMSLFunction: %q,\n", msl.EntryFunctionName(ep.Name))
		if ep.Stage == oneshader.StageVertex && ep.VertexStride > 0 {
			fmt.Fprintf(&b, "\t\tMSLVertexBufferIndex: %d,\n", mslVertexBufferIndex)
		}
	}
	if g.hasTarget(oneshader.TargetWGSL) {
		fmt.Fprintf(&b, "\t\tWGSLFunction: %q,\n", wgsl.EntryFunctionName(ep.Name))
	}
	if ep.Stage == oneshader.StageCompute {
		fmt.Fprintf(&b, "\t\tWorkgroup: [3]uint32{%d, %d, %d},\n", ep.WorkgroupSize[0], ep.WorkgroupSize[1], ep.WorkgroupSize[2])
	}
	if ep.Stage == oneshader.StageVertex {
		fmt.Fprintf(&b, "\t\tVertexStride: %d,\n", ep.VertexStride)
		var attrs []string
		for _, v := range ep.Inputs {
			if v.BuiltIn == oneshader.BuiltInNone && v.Location >= 0 {
				attrs = append(attrs, fmt.Sprintf("{Location: %d, Format: %q, Offset: %d}", v.Location, vertexFormatName(string(v.Format)), v.Offset))
			}
		}
		if len(attrs) > 0 {
			fmt.Fprintf(&b, "\t\tAttributes: []shader.VertexAttribute{%s},\n", strings.Join(attrs, ", "))
		}
	}
	var used []string
	for _, name := range ep.UsedResources {
		for i := range r.Resources {
			if r.Resources[i].Name == name {
				used = append(used, resourceLit(&r.Resources[i], 1<<ep.Stage))
			}
		}
	}
	if len(used) > 0 {
		fmt.Fprintf(&b, "\t\tUsed: []shader.Resource{\n\t\t\t%s,\n\t\t},\n", strings.Join(used, ",\n\t\t\t"))
	}
	if ep.PushConstant != "" {
		for i := range r.PushConstants {
			if r.PushConstants[i].Name == ep.PushConstant {
				fmt.Fprintf(&b, "\t\tPush: &shader.PushBlock%s,\n", pushLit(&r.PushConstants[i]))
			}
		}
	}
	if ep.RequiredFeatures != 0 {
		fmt.Fprintf(&b, "\t\tFeatures: %d,\n", uint32(ep.RequiredFeatures))
	}
	if ep.SubgroupOperations != 0 {
		fmt.Fprintf(&b, "\t\tSubgroups: %d,\n", uint8(ep.SubgroupOperations))
	}
	var ids []string
	for _, n := range ep.UsedSpecConstants {
		for _, s := range r.SpecConstants {
			if s.Name == n {
				ids = append(ids, strconv.Itoa(int(s.ID)))
			}
		}
	}
	if len(ids) > 0 {
		fmt.Fprintf(&b, "\t\tSpecConstantIDs: []uint32{%s},\n", strings.Join(ids, ", "))
	}
	b.WriteString("\t}")
	return b.String()
}

func resourcesLit(r *oneshader.Reflection) string {
	var items []string
	for i := range r.Resources {
		items = append(items, resourceLit(&r.Resources[i], r.Resources[i].Stages))
	}
	return strings.Join(items, ",\n\t")
}

// emitUnit writes the consts and entries of a single-file compile.
func (g *generator) emitUnit(u unit, _ int, _ bool) error {
	r := u.res.Reflection
	// Resources: one shader.Resource per resource, which says where every selected target binds it.
	var resVars []string
	for i := range r.Resources {
		res := &r.Resources[i]
		id, err := g.ident(res.Name+"Binding", "the binding of "+res.Name)
		if err != nil {
			return fileErr(r.SourceName, err)
		}
		resVars = append(resVars, id)
		vk := vkSlot(res.Slots)
		g.w("// %s says where the %s %s binds on each selected target (Vulkan set %d binding %d). Treat it as read-only.\nvar %s = shader.Resource%s\n\n", id, res.Kind, res.Name, vk.Set, vk.Binding, id, resourceLit(res, res.Stages))
	}
	bn, err := g.ident("Bindings", "the resource list")
	if err != nil {
		return fileErr(r.SourceName, err)
	}
	if len(r.Resources) == 0 {
		g.w("// %s lists every resource of the shader; this shader has none.\nvar %s []shader.Resource\n\n", bn, bn)
	} else {
		g.w("// %s lists every resource of the shader in declaration order, with the stages that use each.\nvar %s = []shader.Resource{\n\t%s,\n}\n\n", bn, bn, strings.Join(resVars, ",\n\t"))
	}
	rn, err := g.ident("ReflectionJSON", "the embedded reflection")
	if err != nil {
		return fileErr(r.SourceName, err)
	}
	g.w("// %s is the shader's reflection as the JSON document Reflection.AppendJSON writes; read it with json.Unmarshal into a oneshader.Reflection.\nvar %s = %s\n\n", rn, rn, g.embedData(g.stem+"_reflection.json", reflectionDoc(r)))
	// Push constants.
	for i := range r.PushConstants {
		p := &r.PushConstants[i]
		logical := "PushConstants"
		if len(r.PushConstants) > 1 {
			logical = p.Name + "PushConstants"
		}
		id, err := g.ident(logical+"Block", "the push-constant block "+p.Name)
		if err != nil {
			return fileErr(r.SourceName, err)
		}
		g.w("// %s says how the push-constant block %s is delivered on each target.\nvar %s = shader.PushBlock%s\n\n", id, p.Name, id, pushLit(p))
	}
	// Specialization constants.
	if len(r.SpecConstants) > 0 {
		for i := range r.SpecConstants {
			s := &r.SpecConstants[i]
			if _, err := g.ident("Spec"+s.Name+"ID", "the specialization constant "+s.Name); err != nil {
				return fileErr(r.SourceName, err)
			}
			if _, err := g.ident("Spec"+s.Name+"Default", "the specialization constant "+s.Name); err != nil {
				return fileErr(r.SourceName, err)
			}
			g.w("// %sSpec%sID is the specialization constant id of %s; %sSpec%sDefault holds its default as the 32-bit pattern the pipeline takes.\nconst (\n\t%sSpec%sID = %d\n\t%sSpec%sDefault uint32 = %d\n)\n\n",
				g.class, s.Name, s.Name, g.class, s.Name, g.class, s.Name, s.ID, g.class, s.Name, s.DefaultBits)
		}
	}
	// Entries.
	for i := range r.EntryPoints {
		ep := &r.EntryPoints[i]
		id, err := g.ident(upperFirst(ep.Name), "the entry point "+ep.Name)
		if err != nil {
			return fileErr(r.SourceName, err)
		}
		lit := g.entryLit(u, ep)
		g.w("// %s is the %s entry point %s with its compiled code and interface.\nvar %s = %s\n\n", id, strings.ToLower(ep.Stage.String()), ep.Name, id, lit)
	}
	return g.emitLayouts(u)
}

// files assembles the output files after run.
func (g *generator) files() []File {
	var src bytes.Buffer
	body := g.body.String()
	// The embeds go after the header and the declarations: insert before the first "var"/"const"? Simpler: append.
	src.WriteString(body)
	for _, e := range g.embeds {
		src.WriteString(e)
	}
	main := formatGo(src.Bytes())
	out := []File{{Name: g.stem + "_shader.go", Data: main}}
	switch g.o.LayoutChecks {
	case LayoutCompile:
		// A file of no checks would import unsafe without using it.
		if len(g.checks) == 0 {
			break
		}
		out = append(out, File{Name: g.stem + "_shader_layout.go", Data: formatGo([]byte(g.layoutSource()))})
	case LayoutTest:
		out = append(out, File{Name: g.stem + "_shader_test.go", Data: formatGo([]byte(g.testSource()))})
	}
	blobs := append([]File(nil), g.blobs...)
	sort.SliceStable(blobs, func(i, j int) bool { return false })
	return append(out, blobs...)
}

// layoutSource is the file of compile-time layout checks. Every constant is a difference between what the shader
// demands and what Go laid out; an unsigned constant that would be negative does not compile, so a wrong size or
// offset stops the build at that line. Only unsafe.Sizeof and unsafe.Offsetof of constant expressions are used.
func (g *generator) layoutSource() string {
	var b strings.Builder
	fmt.Fprintf(&b, "// Code generated by oneshader. DO NOT EDIT.\n\npackage %s\n\nimport \"unsafe\"\n\n", g.o.Package)
	b.WriteString("// Each constant below is the difference between a size or offset the shader's byte layout demands and the one Go\n// gave the generated struct. The build stops at a line whose difference would be negative, in either direction.\nconst (\n")
	for _, c := range g.checks {
		fmt.Fprintf(&b, "\t_ = unsafe.Sizeof(%s{}) - %d\n\t_ = %d - unsafe.Sizeof(%s{})\n", c.typ, c.size, c.size, c.typ)
		for _, f := range c.fields {
			fmt.Fprintf(&b, "\t_ = unsafe.Offsetof(%s{}.%s) - %d\n\t_ = %d - unsafe.Offsetof(%s{}.%s)\n", c.typ, f.name, f.offset, f.offset, c.typ, f.name)
		}
	}
	b.WriteString(")\n")
	return b.String()
}

func (g *generator) testSource() string {
	var b strings.Builder
	fmt.Fprintf(&b, "// Code generated by oneshader. DO NOT EDIT.\n\npackage %s\n\nimport (\n\t\"reflect\"\n\t\"testing\"\n)\n\n", g.o.Package)
	fmt.Fprintf(&b, "// Test%sLayout checks that every generated struct has the size and field offsets the shader's byte layout\n// demands, and that matrix accessors address the right words.\nfunc Test%sLayout(t *testing.T) {\n\t_ = reflect.TypeOf\n", upperFirst(strings.TrimLeft(g.class, "_")), upperFirst(strings.TrimLeft(g.class, "_")))
	for _, t := range g.tests {
		b.WriteString(t)
	}
	b.WriteString("}\n")
	return b.String()
}

func formatGo(src []byte) []byte {
	out, err := format.Source(src)
	if err != nil {
		// A generator bug; keep the text so the failure can be read.
		return append([]byte("// gofmt failed: "+err.Error()+"\n"), src...)
	}
	return out
}

// commentText makes a source name safe for a // comment: a name with a line break, another control character or
// invalid UTF-8 would end the comment early or make the file unparsable, so it is written quoted instead.
func commentText(s string) string {
	if utf8.ValidString(s) && !strings.ContainsFunc(s, func(r rune) bool { return unicode.IsControl(r) || r == 0xFEFF }) {
		return s
	}
	return strconv.QuoteToASCII(s)
}
