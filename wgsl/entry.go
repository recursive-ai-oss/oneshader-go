package wgsl

import (
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/ir"
)

// slot is one WGSL entry parameter or output field of a stage variable.
type slot struct {
	attr string // "@location(0)", "@builtin(position)", with any @interpolate
	typ  string
	path string // selector into the variable's private copy, "" for the whole of it
	name string
	conv string // wraps the parameter when the shader's type differs from the built-in's ("i32")
}

type stageVar struct {
	g      *ir.Global
	slots  []slot
	direct string // the parameter itself, when it can be read in the entry function without a copy
	copy   string // private variable that holds the value
}

var inputBuiltins = map[ir.BuiltIn][2]string{
	ir.BuiltInGlobalInvocationID:        {"global_invocation_id", "vec3<u32>"},
	ir.BuiltInLocalInvocationID:         {"local_invocation_id", "vec3<u32>"},
	ir.BuiltInWorkgroupID:               {"workgroup_id", "vec3<u32>"},
	ir.BuiltInLocalInvocationIndex:      {"local_invocation_index", "u32"},
	ir.BuiltInNumWorkgroups:             {"num_workgroups", "vec3<u32>"},
	ir.BuiltInVertexIndex:               {"vertex_index", "u32"},
	ir.BuiltInInstanceIndex:             {"instance_index", "u32"},
	ir.BuiltInFragCoord:                 {"position", "vec4<f32>"},
	ir.BuiltInFrontFacing:               {"front_facing", "bool"},
	ir.BuiltInSampleID:                  {"sample_index", "u32"},
	ir.BuiltInSampleMask:                {"sample_mask", "u32"},
	ir.BuiltInSubgroupSize:              {"subgroup_size", "u32"},
	ir.BuiltInSubgroupLocalInvocationID: {"subgroup_invocation_id", "u32"},
	ir.BuiltInNumSubgroups:              {"num_subgroups", "u32"},
	ir.BuiltInSubgroupID:                {"subgroup_id", "u32"},
}

var outputBuiltins = map[ir.BuiltIn][2]string{
	ir.BuiltInPosition:   {"position", "vec4<f32>"},
	ir.BuiltInFragDepth:  {"frag_depth", "f32"},
	ir.BuiltInSampleMask: {"sample_mask", "u32"},
}

// interpolation returns the @interpolate attribute a location variable needs, or "".
func (e *emitter) interpolation(g *ir.Global) string {
	t := g.Pointee
	for t.Kind == ir.KArray {
		t = t.Elem
	}
	flat := g.Flat || t.ScalarOf().Kind == ir.KInt
	switch {
	case flat:
		return " @interpolate(flat)"
	case g.NoPerspective && g.Centroid:
		return " @interpolate(linear, centroid)"
	case g.NoPerspective && g.Sample:
		return " @interpolate(linear, sample)"
	case g.NoPerspective:
		return " @interpolate(linear)"
	case g.Centroid:
		return " @interpolate(perspective, centroid)"
	case g.Sample:
		return " @interpolate(perspective, sample)"
	}
	return ""
}

func (e *emitter) locSlots(g *ir.Global, t *ir.Type, loc *int, path string, attr string, base string, out *[]slot) {
	t = e.vecOf(t)
	switch t.Kind {
	case ir.KArray:
		for i := 0; i < t.N; i++ {
			e.locSlots(g, t.Elem.Plain(), loc, path+"["+strconv.Itoa(i)+"]", attr, base, out)
		}
	case ir.KMatrix:
		rt := e.ts.RowType(t)
		for i := 0; i < t.Rows; i++ {
			e.locSlots(g, rt, loc, path+"["+strconv.Itoa(i)+"]", attr, base, out)
		}
	case ir.KStruct:
		e.refuse(g.Pos, "a stage input or output of structure type has no WGSL form; give each member its own semantic")
	default:
		n := e.names.fresh(base + "_" + strconv.Itoa(*loc))
		*out = append(*out, slot{attr: "@location(" + strconv.Itoa(*loc) + ")" + attr, typ: e.tname(t), path: path, name: n})
		*loc++
	}
}

// planStage decides how each stage input and output variable the entry point reaches maps to WGSL entry
// parameters and result fields.
func (e *emitter) planStage() {
	e.stage = map[*ir.Global]*stageVar{}
	en := e.en
	for _, g := range e.m.Globals {
		if !e.used[g] || (g.Space != ir.SpaceInput && g.Space != ir.SpaceOutput) {
			continue
		}
		sv := &stageVar{g: g}
		e.stage[g] = sv
		if g.Space == ir.SpaceOutput {
			e.outputs = append(e.outputs, sv)
		} else {
			e.inputs = append(e.inputs, sv)
		}
		base := "a"
		if g.Space == ir.SpaceOutput {
			base = "o"
		}
		if !e.opt.DropNames && g.Name != "" {
			base += "_" + sanitize(g.Name)
		} else {
			base += strconv.Itoa(len(e.stage))
		}
		if g.BuiltIn != ir.BuiltInNone {
			table := inputBuiltins
			if g.Space == ir.SpaceOutput {
				table = outputBuiltins
			}
			info, ok := table[g.BuiltIn]
			if !ok {
				continue // point size, and built-ins refused in analysis
			}
			if strings.HasPrefix(info[0], "subgroup") || info[0] == "num_subgroups" {
				e.subgroups = true
			}
			s := slot{attr: "@builtin(" + info[0] + ")", typ: info[1], name: e.names.fresh(base)}
			if want := e.tname(g.Pointee); want != info[1] {
				s.conv = want
			}
			sv.slots = []slot{s}
		} else {
			attr := ""
			if (en.Stage == ir.StageFragment && g.Space == ir.SpaceInput) || (en.Stage == ir.StageVertex && g.Space == ir.SpaceOutput) {
				attr = e.interpolation(g)
			}
			loc := g.Location
			if loc < 0 {
				loc = 0
			}
			e.locSlots(g, g.Pointee, &loc, "", attr, base, &sv.slots)
		}
		if g.Space == ir.SpaceInput {
			if len(sv.slots) == 1 && sv.slots[0].path == "" && sv.slots[0].conv == "" {
				sv.direct = sv.slots[0].name
			}
			if sv.direct == "" || e.outside[g] {
				sv.copy = e.gname[g]
			}
		}
	}
}

// inputExpr is the expression that reads a stage input: the parameter itself in the entry function when
// it needs no conversion, the private copy otherwise.
func (e *emitter) inputExpr(g *ir.Global, inEntry bool) string {
	sv := e.stage[g]
	if sv == nil {
		return e.gname[g]
	}
	if inEntry && sv.direct != "" {
		return sv.direct
	}
	return sv.copy
}

func (e *emitter) atomicWrap(t *ir.Type) string {
	t = e.vecOf(t)
	switch t.Kind {
	case ir.KInt:
		if t.Width == 32 {
			return "atomic<" + e.tname(t) + ">"
		}
	case ir.KArray:
		if t.N > 0 {
			return "array<" + e.atomicWrap(t.Elem.Plain()) + ", " + strconv.Itoa(t.N) + ">"
		}
	}
	return e.tname(t)
}

// declareGlobals writes the module-scope variables the entry point uses.
func (e *emitter) declareGlobals(w *strings.Builder) {
	e.planStage()
	for _, g := range e.m.Globals {
		if !e.used[g] {
			continue
		}
		name := e.gname[g]
		set, binding := g.Set, g.Binding
		if set < 0 {
			set = 0
		}
		if binding < 0 {
			binding = 0
		}
		switch g.Space {
		case ir.SpaceUniform:
			w.WriteString("@group(" + strconv.Itoa(set) + ") @binding(" + strconv.Itoa(binding) + ") var<uniform> " + name + ": array<vec4<u32>, " + strconv.Itoa(rows16(g.Pointee.Size)) + ">;\n")
		case ir.SpacePushConstant:
			w.WriteString("@group(" + strconv.Itoa(e.pushSet) + ") @binding(" + strconv.Itoa(e.pushBinding) + ") var<uniform> " + name + ": array<vec4<u32>, " + strconv.Itoa(rows16(g.Pointee.Size)) + ">;\n")
		case ir.SpaceStorage:
			mode := "read_write"
			if g.NonWritable || e.en.Stage == ir.StageVertex {
				mode = "read"
			}
			el := "u32"
			if e.atomicG[g] {
				el = "atomic<u32>"
			}
			w.WriteString("@group(" + strconv.Itoa(set) + ") @binding(" + strconv.Itoa(binding) + ") var<storage, " + mode + "> " + name + ": array<" + el + ">;\n")
		case ir.SpaceUniformConstant:
			w.WriteString("@group(" + strconv.Itoa(set) + ") @binding(" + strconv.Itoa(binding) + ") var " + name + ": " + e.globalHandleType(g) + ";\n")
		case ir.SpaceWorkgroup:
			t := e.tname(g.Pointee.Plain())
			if e.atomicG[g] {
				t = e.atomicWrap(g.Pointee.Plain())
			}
			w.WriteString("var<workgroup> " + name + ": " + t + ";\n")
		case ir.SpacePrivate:
			init := ""
			if g.Init != nil {
				init = " = " + e.constExpr(g.Init)
			}
			w.WriteString("var<private> " + name + ": " + e.tname(g.Pointee.Plain()) + init + ";\n")
		case ir.SpaceInput:
			if sv := e.stage[g]; sv != nil && sv.copy != "" {
				w.WriteString("var<private> " + name + ": " + e.tname(g.Pointee.Plain()) + ";\n")
			}
		case ir.SpaceOutput:
			if sv := e.stage[g]; sv != nil && len(sv.slots) > 0 {
				init := ""
				if g.Init != nil {
					init = " = " + e.constExpr(g.Init)
				}
				w.WriteString("var<private> " + name + ": " + e.tname(g.Pointee.Plain()) + init + ";\n")
			}
		}
	}
}

func rows16(size int) int {
	if size <= 0 {
		return 1
	}
	return (size + 15) / 16
}

// function writes a function that is not the entry point.
func (e *emitter) function(f *ir.Func) string {
	params, body := e.emitBody(f, false, nil, nil)
	ret := ""
	if f.Ret.Kind != ir.KVoid {
		ret = " -> " + e.tname(f.Ret)
	}
	return "fn " + e.fname[f] + "(" + strings.Join(params, ", ") + ")" + ret + " {\n" + body + "}\n"
}

func conv(s slot, x string) string {
	if s.conv != "" {
		return s.conv + "(" + x + ")"
	}
	return x
}

// entryFunction writes the entry point: its parameters and result structure, with the body of the IR
// function written inline so that built-ins read in it are the parameters themselves.
func (e *emitter) entryFunction() string {
	en := e.en
	var out strings.Builder
	// the result structure
	var fields []string
	var retArgs []string
	for _, sv := range e.outputs {
		for _, s := range sv.slots {
			fname := s.name
			fields = append(fields, "  "+s.attr+" "+fname+": "+s.typ+",")
			x := e.gname[sv.g] + s.path
			if s.conv != "" {
				x = s.typ + "(" + x + ")"
			}
			retArgs = append(retArgs, x)
		}
	}
	outName := ""
	if len(fields) > 0 {
		outName = e.names.unique(en.Name + "Out")
		out.WriteString("struct " + outName + " {\n" + strings.Join(fields, "\n") + "\n}\n\n")
	}
	var params []string
	for _, sv := range e.inputs {
		for _, s := range sv.slots {
			params = append(params, s.attr+" "+s.name+": "+s.typ)
		}
	}
	prelude := func(fs *fstate) {
		for _, sv := range e.inputs {
			if sv.copy == "" {
				continue
			}
			for _, s := range sv.slots {
				fs.line("%s%s = %s;", sv.copy, s.path, conv(s, s.name))
			}
		}
	}
	ret := func(fs *fstate) {
		if outName == "" {
			fs.line("return;")
			return
		}
		fs.line("return %s(%s);", outName, strings.Join(retArgs, ", "))
	}
	_, body := e.emitBody(en.Func, true, prelude, ret)
	switch en.Stage {
	case ir.StageVertex:
		out.WriteString("@vertex\n")
	case ir.StageFragment:
		out.WriteString("@fragment\n")
	default:
		out.WriteString("@compute @workgroup_size(" + strconv.Itoa(en.WorkgroupSize[0]) + ", " + strconv.Itoa(en.WorkgroupSize[1]) + ", " + strconv.Itoa(en.WorkgroupSize[2]) + ")\n")
	}
	out.WriteString("fn " + e.fname[en.Func] + "(" + strings.Join(params, ", ") + ")")
	if outName != "" {
		out.WriteString(" -> " + outName)
	}
	out.WriteString(" {\n" + body + "}\n")
	return out.String()
}
