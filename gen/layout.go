package gen

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader"
	"recursiveai.org/go/oneshader/pipeline"
	"recursiveai.org/go/oneshader/shader"
)

var dimGo = [...]string{"DimNone", "Dim1D", "Dim1DArray", "Dim2D", "Dim2DArray", "Dim2DMultisampled", "Dim2DMultisampledArray", "Dim3D", "DimCube", "DimCubeArray"}
var texelGo = [...]string{"TexelNone", "TexelFloat", "TexelSint", "TexelUint", "TexelDepth"}
var specGo = [...]string{"SpecBool", "SpecInt", "SpecUint", "SpecFloat"}
var heapGo = [...]string{"HeapNone", "HeapResource", "HeapSampler"}

func shaderStagesExpr(s shader.StageSet) string {
	var parts []string
	for _, st := range []shader.Stage{shader.Vertex, shader.Pixel, shader.Compute} {
		if s.Has(st) {
			parts = append(parts, "shader.Stages"+st.String())
		}
	}
	if len(parts) == 0 {
		return "0"
	}
	return strings.Join(parts, " | ")
}

func metalIndexExpr(i uint32) string {
	if i == pipeline.NoIndex {
		return "pipeline.NoIndex"
	}
	return strconv.FormatUint(uint64(i), 10)
}

func plResourceLit(r pipeline.Resource) string {
	var b strings.Builder
	fmt.Fprintf(&b, "{Name: %q, Kind: shader.%s, Set: %d, Binding: %d, Count: %d, Stages: %s, MetalIndex: %s", r.Name, r.Kind, r.Set, r.Binding, r.Count,
		shaderStagesExpr(r.Stages), metalIndexExpr(r.MetalIndex))
	if r.Unbounded {
		b.WriteString(", Unbounded: true")
	}
	if r.Heap != shader.HeapNone {
		fmt.Fprintf(&b, ", Heap: shader.%s", heapGo[r.Heap])
	}
	if len(r.HeapKinds) > 0 {
		var ks []string
		for _, k := range r.HeapKinds {
			ks = append(ks, "shader."+k.String())
		}
		fmt.Fprintf(&b, ", HeapKinds: []shader.ResourceKind{%s}", strings.Join(ks, ", "))
	}
	if r.Dimension != pipeline.DimNone {
		fmt.Fprintf(&b, ", Dimension: pipeline.%s", dimGo[r.Dimension])
		if len(r.Dimensions) > 0 {
			var ds []string
			for _, d := range r.Dimensions {
				ds = append(ds, "pipeline."+dimGo[d])
			}
			fmt.Fprintf(&b, ", Dimensions: []pipeline.Dimension{%s}", strings.Join(ds, ", "))
		}
	}
	if r.Texel != pipeline.TexelNone {
		fmt.Fprintf(&b, ", Texel: pipeline.%s", texelGo[r.Texel])
	}
	if r.Comparison {
		b.WriteString(", Comparison: true")
	}
	if r.StorageFormat != "" {
		fmt.Fprintf(&b, ", StorageFormat: %q", r.StorageFormat)
	}
	b.WriteString("}")
	return b.String()
}

func plPushLit(p *pipeline.PushBlock) string {
	var b strings.Builder
	fmt.Fprintf(&b, "{Name: %q, Size: %d, Stages: %s, MetalIndex: %s", p.Name, p.Size, shaderStagesExpr(p.Stages), metalIndexExpr(p.MetalIndex))
	if p.HasWGSL {
		fmt.Fprintf(&b, ", HasWGSL: true, WGSLGroup: %d, WGSLBinding: %d", p.WGSLGroup, p.WGSLBinding)
	}
	if len(p.Members) > 0 {
		var ms []string
		for _, m := range p.Members {
			ms = append(ms, fmt.Sprintf("{Offset: %d, Size: %d, Type: %q}", m.Offset, m.Size, m.Type))
		}
		fmt.Fprintf(&b, ", Members: []pipeline.PushMember{%s}", strings.Join(ms, ", "))
	}
	b.WriteString("}")
	return b.String()
}

func plSpecLit(cs []pipeline.SpecConstant) string {
	var items []string
	for _, c := range cs {
		items = append(items, fmt.Sprintf("{Name: %q, ID: %d, Type: pipeline.%s, Default: %d, MetalIndex: %s}", c.Name, c.ID, specGo[c.Type], c.Default, metalIndexExpr(c.MetalIndex)))
	}
	return "[]pipeline.SpecConstant{" + strings.Join(items, ", ") + "}"
}

// plEntryLit writes an entry layout as a Go composite literal (without the leading &).
func plEntryLit(e *pipeline.EntryLayout) string {
	var b strings.Builder
	fmt.Fprintf(&b, "pipeline.EntryLayout{\n\tName: %q,\n\tStage: shader.%s,\n", e.Name, e.Stage)
	if len(e.Resources) > 0 {
		b.WriteString("\tResources: []pipeline.Resource{\n")
		for _, r := range e.Resources {
			fmt.Fprintf(&b, "\t\t%s,\n", plResourceLit(r))
		}
		b.WriteString("\t},\n")
	}
	if e.Push != nil {
		fmt.Fprintf(&b, "\tPush: &pipeline.PushBlock%s,\n", plPushLit(e.Push))
	}
	if e.Vertex != nil {
		var as []string
		for _, a := range e.Vertex.Attributes {
			as = append(as, fmt.Sprintf("{Location: %d, Format: %q, Offset: %d}", a.Location, string(a.Format), a.Offset))
		}
		fmt.Fprintf(&b, "\tVertex: &pipeline.VertexLayout{Stride: %d, Attributes: []pipeline.VertexAttribute{%s}},\n", e.Vertex.Stride, strings.Join(as, ", "))
	}
	if e.Stage == shader.Compute {
		fmt.Fprintf(&b, "\tWorkgroup: [3]uint32{%d, %d, %d},\n", e.Workgroup[0], e.Workgroup[1], e.Workgroup[2])
	}
	if e.Subgroups != 0 {
		fmt.Fprintf(&b, "\tSubgroups: %d,\n", uint8(e.Subgroups))
	}
	if e.Features != 0 {
		fmt.Fprintf(&b, "\tFeatures: %d,\n", uint32(e.Features))
	}
	if len(e.Spec) > 0 {
		fmt.Fprintf(&b, "\tSpec: %s,\n", plSpecLit(e.Spec))
	}
	b.WriteString("}")
	return b.String()
}

func plLayoutLit(l *pipeline.Layout, names map[string]string) string {
	var b strings.Builder
	b.WriteString("pipeline.Layout{\n\tEntries: []*pipeline.EntryLayout{")
	for i, e := range l.Entries {
		if i > 0 {
			b.WriteString(", ")
		}
		b.WriteString(names[e.Name])
	}
	b.WriteString("},\n")
	if len(l.Groups) > 0 {
		b.WriteString("\tGroups: []pipeline.Group{\n")
		for _, g := range l.Groups {
			fmt.Fprintf(&b, "\t\t{Set: %d, Resources: []pipeline.Resource{\n", g.Set)
			for _, r := range g.Resources {
				fmt.Fprintf(&b, "\t\t\t%s,\n", plResourceLit(r))
			}
			b.WriteString("\t\t}},\n")
		}
		b.WriteString("\t},\n")
	}
	if len(l.Push) > 0 {
		b.WriteString("\tPush: []pipeline.PushBlock{\n")
		for _, p := range l.Push {
			p := p
			fmt.Fprintf(&b, "\t\t%s,\n", plPushLit(&p))
		}
		b.WriteString("\t},\n")
	}
	if l.Subgroups != 0 {
		fmt.Fprintf(&b, "\tSubgroups: %d,\n", uint8(l.Subgroups))
	}
	if l.Features != 0 {
		fmt.Fprintf(&b, "\tFeatures: %d,\n", uint32(l.Features))
	}
	b.WriteString("}")
	return b.String()
}

// emitLayouts writes, after the entry points, each entry's pipeline.EntryLayout, the file's Pipeline (a vertex
// and a pixel entry point, or exactly one compute entry point) and the Specialization type.
func (g *generator) emitLayouts(u unit) error {
	r := u.res.Reflection
	byName := map[string]string{}
	var made []*pipeline.EntryLayout
	for i := range r.EntryPoints {
		ep := &r.EntryPoints[i]
		el, err := r.EntryLayout(ep.Name)
		if err != nil {
			return fileErr(r.SourceName, errf(CodeBadResult, "%v", err))
		}
		id, err := g.ident(upperFirst(ep.Name)+"Layout", "the layout of "+ep.Name)
		if err != nil {
			return fileErr(r.SourceName, err)
		}
		byName[ep.Name] = id
		made = append(made, el)
		g.w("// %s describes the resources, push constants, vertex input and specialization constants of %s for pipeline layouts.\nvar %s = &%s\n\n",
			id, ep.Name, id, plEntryLit(el))
	}
	var pick []*pipeline.EntryLayout
	switch {
	case len(made) == 2 && made[0].Stage != made[1].Stage && made[0].Stage != shader.Compute && made[1].Stage != shader.Compute:
		pick = made
		if made[0].Stage == shader.Pixel {
			pick = []*pipeline.EntryLayout{made[1], made[0]}
		}
	case len(made) == 1 && made[0].Stage == shader.Compute:
		pick = made
	}
	if pick != nil {
		if n := g.class + "Pipeline"; g.names[n] == "" {
			// Entry points that conflict (or a shader compiled for MSL alone, which has no Vulkan slots) get no file-level pipeline;
			// each entry's own layout is still there.
			if l, err := pipeline.New(pick...); err == nil {
				g.names[n] = "the pipeline layout"
				g.w("// %s is the pipeline layout of the file's entry points: the vertex and pixel entry points, or the one compute entry point.\nvar %s = &%s\n\n",
					n, n, plLayoutLit(l, byName))
			}
		}
	}
	return g.emitSpecialization(r)
}

func (g *generator) emitSpecialization(r *oneshader.Reflection) error {
	if len(r.SpecConstants) == 0 {
		return nil
	}
	cons, err := g.ident("SpecConstants", "the specialization constants")
	if err != nil {
		return fileErr(r.SourceName, err)
	}
	st, err := g.ident("Specialization", "the specialization values")
	if err != nil {
		return fileErr(r.SourceName, err)
	}
	def, err := g.ident("SpecializationDefaults", "the specialization defaults")
	if err != nil {
		return fileErr(r.SourceName, err)
	}
	all := r.SpecLayouts()
	g.w("// %s lists every specialization constant of the shader by increasing id.\nvar %s = %s\n\n", cons, cons, plSpecLit(all))
	var fields, init, sets []string
	used := map[string]bool{}
	for _, c := range r.SpecConstants {
		f := upperFirst(c.Name)
		if used[f] {
			return fileErr(r.SourceName, errf(CodeNameClash, "the specialization constants %s and another spell the field %s alike; rename one of them", c.Name, f))
		}
		used[f] = true
		var sc pipeline.SpecConstant
		for _, a := range all {
			if a.Name == c.Name {
				sc = a
			}
		}
		var ty, lit, set string
		switch sc.Type {
		case pipeline.SpecBool:
			ty, lit, set = "bool", strconv.FormatBool(sc.Default != 0), "SetBool"
		case pipeline.SpecInt:
			ty, lit, set = "int32", strconv.FormatInt(int64(int32(sc.Default)), 10), "SetInt"
		case pipeline.SpecUint:
			ty, lit, set = "uint32", strconv.FormatUint(uint64(sc.Default), 10), "SetUint"
		default:
			ty, set = "float32", "SetFloat"
			fv := math.Float32frombits(sc.Default)
			if math.IsInf(float64(fv), 0) || math.IsNaN(float64(fv)) {
				return fileErr(r.SourceName, errf(CodeUnsupportedMember, "the specialization constant %s defaults to a non-finite value, which has no Go literal; give it a finite default", c.Name))
			}
			lit = strconv.FormatFloat(float64(fv), 'g', -1, 32)
			if !strings.ContainsAny(lit, ".eE") {
				lit += ".0"
			}
		}
		fields = append(fields, fmt.Sprintf("\t%s %s `hlsl:%q`\n", f, ty, c.Name))
		init = append(init, fmt.Sprintf("%s: %s", f, lit))
		sets = append(sets, fmt.Sprintf("\t_ = v.%s(%q, s.%s)\n", set, c.Name, f))
	}
	g.w("// %s holds one value per specialization constant of the shader, in declaration order; start from %s.\n// A bool constant is a Go bool; every constant is four bytes in the specialization data.\ntype %s struct {\n%s}\n\n", st, def, st, strings.Join(fields, ""))
	g.w("// %s returns the values the shader declares.\nfunc %s() %s {\n\treturn %s{%s}\n}\n\n", def, def, st, st, strings.Join(init, ", "))
	g.w("// Values returns the values for pipeline creation: those of the constants e reads, or every constant when e is nil.\n// Convert them with SpecValues.Vulkan, Metal and WebGPU.\nfunc (s %s) Values(e *pipeline.EntryLayout) *pipeline.SpecValues {\n\tconsts := %s\n\tif e != nil {\n\t\tconsts = e.Spec\n\t}\n\tv := pipeline.NewSpecValuesFor(consts)\n%s\treturn v\n}\n\n", st, cons, strings.Join(sets, ""))
	return nil
}
