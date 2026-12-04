package msl

import (
	"fmt"
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/ir"
)

// memberName returns the stage-interface struct member for g. The lowering names a flattened parameter
// <entry>_<parameter>_<field>; the member keeps the field, so the struct reads like the HLSL one.
func (io *entryIO) memberName(g *ir.Global, name, entry string) string {
	base := name
	if rest, ok := strings.CutPrefix(base, entry+"_"); ok && rest != "" {
		base = rest
		if i := strings.IndexByte(base, '_'); i > 0 && i+1 < len(base) {
			base = base[i+1:]
		}
	}
	if io.members == nil {
		io.members = map[*ir.Global]string{}
		io.memUsed = map[string]bool{}
	}
	if isReserved(base) {
		base += "0"
	}
	key := base
	for n := 1; io.memUsed[g.Space.String()+key]; n++ {
		key = base + "_" + strconv.Itoa(n)
	}
	io.memUsed[g.Space.String()+key] = true
	io.members[g] = key
	return key
}

type ioMember struct {
	g    *ir.Global
	decl string // "T name" (with array suffix)
	attr string // attributes after the declarator
	// mem and src are set for the members of a split array or matrix (and a one-element sample mask): mem is
	// the member name, src the element of the local variable it carries. Empty: the whole variable.
	mem, src string
}

// ioSplit reports whether a stage-interface variable of type t is carried as one member per element:
// Metal does not accept arrays or matrices in the stage-in or stage-out struct. n is the element count and
// el the element type.
func (u *unit) ioSplit(t *ir.Type) (n int, el *ir.Type, ok bool) {
	switch {
	case t.Kind == ir.KArray && t.N > 0 && (t.Elem.Kind == ir.KVector || t.Elem.Kind == ir.KFloat || t.Elem.Kind == ir.KInt):
		return t.N, t.Elem, true
	case t.Kind == ir.KMatrix && !degenerate(t):
		return t.Rows, u.e.m.Types.RowType(t), true
	}
	return 0, nil, false
}

// entryIO is the stage interface of the entry function.
type entryIO struct {
	members         map[*ir.Global]string
	memUsed         map[string]bool
	inType, inVar   string
	outType, outVar string
	inMembers       []ioMember
	outMembers      []ioMember
	params          []string // extra parameters, with attributes
	locals          []string // locals declared at the top of the entry function, in order
	outAssign       []string // statements before each return
}

var computeBuiltins = map[ir.BuiltIn]struct{ ty, attr string }{
	ir.BuiltInGlobalInvocationID:        {"uint3", "thread_position_in_grid"},
	ir.BuiltInLocalInvocationID:         {"uint3", "thread_position_in_threadgroup"},
	ir.BuiltInWorkgroupID:               {"uint3", "threadgroup_position_in_grid"},
	ir.BuiltInLocalInvocationIndex:      {"uint", "thread_index_in_threadgroup"},
	ir.BuiltInNumWorkgroups:             {"uint3", "threadgroups_per_grid"},
	ir.BuiltInSubgroupLocalInvocationID: {"uint", "thread_index_in_simdgroup"},
	ir.BuiltInSubgroupSize:              {"uint", "threads_per_simdgroup"},
	ir.BuiltInNumSubgroups:              {"uint", "simdgroups_per_threadgroup"},
	ir.BuiltInSubgroupID:                {"uint", "simdgroup_index_in_threadgroup"},
}

func interpAttrs(g *ir.Global, t *ir.Type) string {
	var s string
	switch {
	case g.Flat || t.ScalarOf().Kind == ir.KInt || t.ScalarOf().Kind == ir.KBool:
		s = " [[flat]]"
	case g.NoPerspective && g.Centroid:
		s = " [[centroid_no_perspective]]"
	case g.NoPerspective && g.Sample:
		s = " [[sample_no_perspective]]"
	case g.NoPerspective:
		s = " [[center_no_perspective]]"
	case g.Centroid:
		s = " [[centroid_perspective]]"
	case g.Sample:
		s = " [[sample_perspective]]"
	}
	return s
}

// buildIO classifies the globals of the entry point into stage interface, locals and resources.
func (u *unit) buildIO(ei *funcInfo) *entryIO {
	io := &entryIO{}
	en := u.entry
	stage := en.Stage
	for _, g := range ei.globals {
		name := u.gnames[g]
		t := g.Pointee
		vt := func() string { return u.vt(t) }
		mem := name
		if g.Space == ir.SpaceInput || g.Space == ir.SpaceOutput {
			mem = io.memberName(g, name, en.Name)
		}
		switch g.Space {
		case ir.SpaceUniform, ir.SpaceStorage, ir.SpacePushConstant:
			if names := u.bufElems[g]; names != nil {
				io.locals = append(io.locals, fmt.Sprintf("thread %s %s;", strings.TrimSuffix(u.globalDecl(g), " "+name), name))
				for i, n := range names {
					io.locals = append(io.locals, fmt.Sprintf("%s[%d] = &%s;", name, i, n))
				}
			}
		case ir.SpacePrivate:
			init := u.zero(t)
			if g.Init != nil {
				init = u.constant(g.Init)
			}
			io.locals = append(io.locals, fmt.Sprintf("thread %s %s = %s;", vt(), name, init))
		case ir.SpaceWorkgroup:
			if stage != ir.StageCompute {
				u.unsupported(g.Pos, "groupshared memory exists only in compute shaders")
				continue
			}
			io.locals = append(io.locals, fmt.Sprintf("threadgroup %s %s;", vt(), name))
		case ir.SpaceInput:
			switch {
			case g.BuiltIn == ir.BuiltInNone:
				if stage != ir.StageVertex && stage != ir.StageFragment {
					u.unsupported(g.Pos, "stage inputs exist only in vertex and fragment shaders")
					continue
				}
				attr := ""
				if stage == ir.StageVertex {
					attr = fmt.Sprintf(" [[attribute(%d)]]", g.Location)
				} else {
					attr = fmt.Sprintf(" [[user(locn%d)]]", g.Location) + interpAttrs(g, t)
				}
				if n, el, ok := u.ioSplit(t); ok {
					io.locals = append(io.locals, fmt.Sprintf("thread %s %s;", vt(), name))
					for i := 0; i < n; i++ {
						mi := mem + "_" + strconv.Itoa(i)
						a := fmt.Sprintf(" [[user(locn%d)]]", g.Location+i)
						if stage == ir.StageVertex {
							a = fmt.Sprintf(" [[attribute(%d)]]", g.Location+i)
						} else {
							a += interpAttrs(g, el)
						}
						io.inMembers = append(io.inMembers, ioMember{g, u.vt(el) + " " + mi, a, mi, ""})
						io.locals = append(io.locals, fmt.Sprintf("%s[%d] = %s.%s;", name, i, "@IN@", mi))
					}
				} else {
					io.inMembers = append(io.inMembers, ioMember{g, vt() + " " + mem, attr, "", ""})
					io.locals = append(io.locals, fmt.Sprintf("thread %s %s = %s.%s;", vt(), name, "@IN@", mem))
				}
			case stage == ir.StageFragment && fragmentInBuiltin(g.BuiltIn) != "":
				io.inMembers = append(io.inMembers, ioMember{g, vt() + " " + mem, " [[" + fragmentInBuiltin(g.BuiltIn) + "]]", "", ""})
				io.locals = append(io.locals, fmt.Sprintf("thread %s %s = %s.%s;", vt(), name, "@IN@", mem))
			case stage == ir.StageVertex && vertexInBuiltin(g.BuiltIn) != "":
				p := u.nm.fresh(name+"_in", "in")
				io.params = append(io.params, fmt.Sprintf("uint %s [[%s]]", p, vertexInBuiltin(g.BuiltIn)))
				io.locals = append(io.locals, fmt.Sprintf("thread %s %s = %s(%s);", vt(), name, vt(), p))
			default:
				b, ok := computeBuiltins[g.BuiltIn]
				if !ok || stage == ir.StageVertex {
					u.unsupported(g.Pos, "the %s built-in is not available in a %s shader on Metal", g.BuiltIn, stage)
					continue
				}
				p := u.nm.fresh(name+"_in", "in")
				io.params = append(io.params, fmt.Sprintf("%s %s [[%s]]", b.ty, p, b.attr))
				io.locals = append(io.locals, fmt.Sprintf("thread %s %s = %s(%s);", vt(), name, vt(), p))
			}
		case ir.SpaceOutput:
			zero := u.zero(t)
			io.locals = append(io.locals, fmt.Sprintf("thread %s %s = %s;", vt(), name, zero))
			var m ioMember
			switch {
			case g.BuiltIn == ir.BuiltInNone:
				if stage == ir.StageFragment {
					m = ioMember{g, vt() + " " + mem, fmt.Sprintf(" [[color(%d)]]", g.Location), "", ""}
				} else if stage == ir.StageVertex {
					if n, el, ok := u.ioSplit(t); ok {
						for i := 0; i < n; i++ {
							mi := mem + "_" + strconv.Itoa(i)
							io.outMembers = append(io.outMembers, ioMember{g, u.vt(el) + " " + mi, fmt.Sprintf(" [[user(locn%d)]]", g.Location+i), mi, fmt.Sprintf("%s[%d]", name, i)})
						}
						continue
					}
					m = ioMember{g, vt() + " " + mem, fmt.Sprintf(" [[user(locn%d)]]", g.Location), "", ""}
				} else {
					u.unsupported(g.Pos, "compute shaders have no stage outputs")
					continue
				}
			case g.BuiltIn == ir.BuiltInPosition && stage == ir.StageVertex:
				m = ioMember{g, vt() + " " + mem, " [[position]]", "", ""}
			case g.BuiltIn == ir.BuiltInPointSize && stage == ir.StageVertex:
				m = ioMember{g, vt() + " " + mem, " [[point_size]]", "", ""}
			case g.BuiltIn == ir.BuiltInClipDistance && stage == ir.StageVertex:
				if t.Kind == ir.KArray && t.N > 0 {
					// MSL spells clip distances as a C array: float name [[clip_distance]] [N]
					m = ioMember{g, u.vt(t.Elem) + " " + mem, fmt.Sprintf(" [[clip_distance]] [%d]", t.N), "", ""}
				} else {
					m = ioMember{g, vt() + " " + mem, " [[clip_distance]]", "", ""}
				}
			case g.BuiltIn == ir.BuiltInCullDistance:
				u.unsupported(g.Pos, "SV_CullDistance has no Metal equivalent")
				continue
			case (g.BuiltIn == ir.BuiltInLayer) && stage == ir.StageVertex:
				m = ioMember{g, vt() + " " + mem, " [[render_target_array_index]]", "", ""}
			case (g.BuiltIn == ir.BuiltInViewportIndex) && stage == ir.StageVertex:
				m = ioMember{g, vt() + " " + mem, " [[viewport_array_index]]", "", ""}
			case g.BuiltIn == ir.BuiltInFragDepth && stage == ir.StageFragment:
				mode := [...]string{"any", "greater", "less", "any"}[en.Depth]
				m = ioMember{g, vt() + " " + mem, " [[depth(" + mode + ")]]", "", ""}
			case g.BuiltIn == ir.BuiltInSampleMask && stage == ir.StageFragment:
				if t.Kind == ir.KArray && t.N == 1 {
					m = ioMember{g, u.vt(t.Elem) + " " + mem, " [[sample_mask]]", mem, name + "[0]"}
				} else {
					m = ioMember{g, vt() + " " + mem, " [[sample_mask]]", "", ""}
				}
			default:
				u.unsupported(g.Pos, "the %s output is not available in a %s shader on Metal", g.BuiltIn, stage)
				continue
			}
			io.outMembers = append(io.outMembers, m)
		}
	}
	if len(io.inMembers) > 0 {
		io.inType = u.nm.fresh(en.Name+"_in", "StageIn")
		io.inVar = u.nm.fresh("stageIn", "stageIn")
		for i, l := range io.locals {
			io.locals[i] = strings.ReplaceAll(l, "@IN@", io.inVar)
		}
	}
	if len(io.outMembers) > 0 {
		io.outType = u.nm.fresh(en.Name+"_out", "StageOut")
		io.outVar = u.nm.fresh("stageOut", "stageOut")
		for _, m := range io.outMembers {
			mn, src := m.mem, m.src
			if mn == "" {
				mn, src = io.members[m.g], u.gnames[m.g]
			}
			if cg := m.g; cg.BuiltIn == ir.BuiltInClipDistance && cg.Pointee.Kind == ir.KArray && cg.Pointee.N > 0 {
				// the attribute names the whole C array, so the elements are assigned one by one
				for i := 0; i < cg.Pointee.N; i++ {
					io.outAssign = append(io.outAssign, fmt.Sprintf("%s.%s[%d] = %s[%d];", io.outVar, mn, i, src, i))
				}
				continue
			}
			io.outAssign = append(io.outAssign, fmt.Sprintf("%s.%s = %s;", io.outVar, mn, src))
		}
	}
	return io
}

func fragmentInBuiltin(b ir.BuiltIn) string {
	switch b {
	case ir.BuiltInFragCoord:
		return "position"
	case ir.BuiltInFrontFacing:
		return "front_facing"
	case ir.BuiltInSampleID:
		return "sample_id"
	case ir.BuiltInSampleMask:
		return "sample_mask"
	case ir.BuiltInPrimitiveID:
		return "primitive_id"
	case ir.BuiltInLayer:
		return "render_target_array_index"
	case ir.BuiltInViewportIndex:
		return "viewport_array_index"
	}
	return ""
}

func vertexInBuiltin(b ir.BuiltIn) string {
	switch b {
	case ir.BuiltInVertexIndex:
		return "vertex_id"
	case ir.BuiltInInstanceIndex:
		return "instance_id"
	case ir.BuiltInBaseVertex:
		return "base_vertex"
	case ir.BuiltInBaseInstance:
		return "base_instance"
	}
	return ""
}

// ret writes a return of the entry or a helper.
func (f *fn) ret(t *ir.Inst) {
	if f.entry != nil {
		f.entryRet()
		return
	}
	if len(t.Args) == 0 {
		f.ln("return;")
		return
	}
	f.ln("return %s;", f.val(t.Args[0]))
}

func (f *fn) retDefault() {
	if f.entry != nil {
		f.entryRet()
		return
	}
	if f.f.Ret == nil || f.f.Ret.Kind == ir.KVoid {
		f.ln("return;")
		return
	}
	f.ln("return %s;", f.u.zero(f.f.Ret))
}

func (f *fn) entryRet() {
	io := f.io
	if io.outType == "" {
		f.ln("return;")
		return
	}
	for _, s := range io.outAssign {
		f.ln("%s", s)
	}
	f.ln("return %s;", io.outVar)
}

// globalDecl is the parameter declaration (without attributes) through which a global reaches a function.
func (u *unit) globalDecl(g *ir.Global) string {
	name := u.gnames[g]
	slot := u.e.slots[g]
	switch g.Space {
	case ir.SpacePrivate, ir.SpaceInput, ir.SpaceOutput:
		return "thread " + u.vt(g.Pointee) + "& " + name
	case ir.SpaceWorkgroup:
		return "threadgroup " + u.vt(g.Pointee) + "& " + name
	case ir.SpaceUniform, ir.SpaceStorage, ir.SpacePushConstant:
		q := "constant"
		if g.Space == ir.SpaceStorage {
			q = "device"
			if g.NonWritable {
				q = "const device"
			}
		}
		pt := g.Pointee
		if pt.Kind == ir.KArray {
			elem := q + " " + u.mem(pt.Elem, false, 0).base + "*"
			if slot != nil && slot.ArgumentBuffer {
				return "constant " + u.argEntry(name, elem) + "* " + name
			}
			return fmt.Sprintf("array<%s, %d> %s", elem, pt.N, name)
		}
		return q + " " + u.mem(pt, false, 0).base + "& " + name
	case ir.SpaceUniformConstant:
		pt := g.Pointee
		var count int
		unbounded := false
		for pt.Kind == ir.KArray {
			count, unbounded = pt.N, pt.N == 0
			pt = pt.Elem
		}
		var base string
		if pt.Kind == ir.KSampler {
			base = "sampler"
		} else {
			base = u.imgType(pt, u.access[g], g.Pos)
		}
		switch {
		case unbounded:
			return "constant " + u.argEntry(name, base) + "* " + name
		case g.Pointee.Kind == ir.KArray:
			return fmt.Sprintf("array<%s, %d> %s", base, count, name)
		}
		return base + " " + name
	}
	u.fail(CodeInternal, g.Pos, "global %s has no parameter form", g.Name)
	return "int " + name
}

// argEntry declares the one-member struct an argument buffer of descriptors is an array of.
func (u *unit) argEntry(name, member string) string {
	key := "arg|" + name
	if n, ok := u.wrapNames[key]; ok {
		return n
	}
	sn := u.nm.fresh(name+"_entry", "Entry")
	u.wrapNames[key] = sn
	fmt.Fprintf(&u.structs, "struct %s {\n    %s v;\n};\n", sn, member)
	return sn
}

func (u *unit) attrFor(g *ir.Global) string {
	s := u.e.slots[g]
	if s == nil {
		return ""
	}
	switch s.Kind {
	case SlotTexture:
		return fmt.Sprintf(" [[texture(%d)]]", s.Index)
	case SlotSampler:
		return fmt.Sprintf(" [[sampler(%d)]]", s.Index)
	}
	return fmt.Sprintf(" [[buffer(%d)]]", s.Index)
}

// checkLimits refuses an entry point whose resources do not fit Metal's argument tables.
func (u *unit) checkLimits(ei *funcInfo, vertexAttrs bool) {
	for _, g := range ei.globals {
		s := u.e.slots[g]
		if s == nil {
			continue
		}
		n := s.Count
		if s.ArgumentBuffer {
			n = 1
		}
		switch s.Kind {
		case SlotBuffer:
			limit := MaxBuffers
			if vertexAttrs {
				limit = VertexBufferIndex
			}
			if s.Index+n > limit {
				if vertexAttrs && s.Index+n <= MaxBuffers {
					u.fail(CodeResourceLimit, g.Pos, "%s needs buffer index %d, which a vertex function with attributes reads them from; Metal gives a function %d buffers, so declare fewer buffers or none in front of it", g.Name, s.Index, MaxBuffers)
				} else {
					u.fail(CodeResourceLimit, g.Pos, "%s needs buffer index %d but Metal gives a function %d buffers; merge constant buffers or use fewer structured buffers", g.Name, s.Index+n-1, MaxBuffers)
				}
			}
		case SlotTexture:
			if s.Index+n > MaxTextures {
				u.fail(CodeResourceLimit, g.Pos, "%s needs texture index %d but Metal gives a function %d textures", g.Name, s.Index+n-1, MaxTextures)
			}
		case SlotSampler:
			if s.Index+n > MaxSamplers {
				u.fail(CodeResourceLimit, g.Pos, "%s needs sampler index %d but Metal gives a function %d samplers; use static samplers or fewer sampler states", g.Name, s.Index+n-1, MaxSamplers)
			}
		}
	}
}

// emit writes the source of the unit's entry point.
func (u *unit) emit() (ent *Entry, err *Error) {
	defer func() {
		// Code after a refusal can run on state the refusal left incomplete; the refusals are the answer then.
		if r := recover(); r != nil {
			if f := u.failure(); f != nil {
				ent, err = nil, f
				return
			}
			panic(r)
		}
	}()
	en := u.entry
	m := u.e.m
	u.curFn, u.curFnPos = en.Func.Name, en.Func.Pos
	var order []*ir.Func
	ei := u.analyze(en.Func, &order)
	if u.err != nil {
		return nil, u.err
	}
	for _, s := range m.Specs {
		u.nm.reserve(u.e.specs[s])
		u.nm.reserve(u.e.specs[s] + "_value")
	}
	// The entry point takes its HLSL name even when a helper function has it too.
	entryName := u.nm.fresh(en.Name, "entry")
	u.fnName[en.Func] = entryName
	for _, f := range order[:len(order)-1] {
		base := f.Name
		if u.e.opt.StripNames {
			base = "f"
		}
		u.fnName[f] = u.nm.fresh(base, "f")
	}
	for _, g := range ei.globals {
		base := g.Name
		if u.e.opt.StripNames {
			base = "g"
		}
		u.gnames[g] = u.nm.fresh(base, "g")
	}
	for _, g := range ei.globals {
		s := u.e.slots[g]
		if s != nil && s.Kind == SlotBuffer && !s.ArgumentBuffer && g.Pointee.Kind == ir.KArray {
			for i := 0; i < s.Count; i++ {
				u.bufElems[g] = append(u.bufElems[g], u.nm.fresh(u.gnames[g]+"_"+strconv.Itoa(i), "b"))
			}
		}
	}
	hasAttrs := false
	for _, g := range ei.globals {
		if g.Space == ir.SpaceInput && g.BuiltIn == ir.BuiltInNone && en.Stage == ir.StageVertex {
			hasAttrs = true
		}
	}
	u.checkLimits(ei, hasAttrs)
	if u.err != nil {
		return nil, u.failure()
	}
	for _, f := range order[:len(order)-1] {
		u.emitFunc(f, nil)
	}
	io := u.buildIO(ei)
	u.emitFunc(en.Func, io)
	if u.failure() != nil {
		return nil, u.failure()
	}
	// function constants this entry point reads
	var consts []FunctionConstant
	for _, s := range ei.specs {
		name := u.e.specs[s]
		t := u.scalarName(s.Ty)
		fmt.Fprintf(&u.consts, "constant %s %s [[function_constant(%d)]];\n", t, name, s.ID)
		fmt.Fprintf(&u.consts, "constant %s %s_value = is_function_constant_defined(%s) ? %s : %s;\n", t, name, name, name, u.scalarLit(s.Ty, s.Default))
		consts = append(consts, FunctionConstant{Spec: s, Index: s.ID, Name: name})
	}
	version := "2.4"
	if u.bf16 || u.v31 {
		version = "3.1"
	}
	var out strings.Builder
	out.WriteString("// OneShader: Metal Shading Language " + version + " or newer\n#include <metal_stdlib>\nusing namespace metal;\n\n")
	out.WriteString(u.consts.String())
	if u.consts.Len() > 0 {
		out.WriteString("\n")
	}
	out.WriteString(u.structs.String())
	if u.asserts.Len() > 0 {
		out.WriteString("\n#ifdef ONESHADER_CHECK_LAYOUT\n" + u.asserts.String() + "#endif\n")
	}
	if u.structs.Len() > 0 || u.asserts.Len() > 0 {
		out.WriteString("\n")
	}
	out.WriteString(u.helpers.String())
	out.WriteString(u.funcs.String())
	if out.Len() > u.e.max {
		return nil, &Error{Code: CodeInvalid, Msg: fmt.Sprintf("output exceeds %d bytes", u.e.max)}
	}
	if u.failure() != nil {
		return nil, u.failure()
	}
	return &Entry{Name: en.Name, Function: entryName, Stage: en.Stage, Source: []byte(out.String()), Version: version,
		Constants: consts, VertexAttributes: hasAttrs}, nil
}

// emitFunc writes one function; io is non-nil for the entry function.
func (u *unit) emitFunc(f *ir.Func, io *entryIO) {
	fi := u.info[f]
	u.curFn, u.curFnPos = f.Name, f.Pos
	fx := u.newFn(f, fi)
	fx.io = io
	if io != nil {
		fx.entry = u.entry
	}
	fx.pd = buildPostdom(f)
	fx.predCount()
	fx.buf = &strings.Builder{}
	var params []string
	for _, p := range f.Params {
		if p.Ty.Kind == ir.KPointer {
			params = append(params, "thread "+u.vt(p.Ty.Elem)+"& "+fx.pname(p))
		} else {
			params = append(params, u.vt(p.Ty)+" "+fx.pname(p))
		}
	}
	ret := u.vt(f.Ret)
	prefix := ""
	var heapLocals []string
	if io == nil {
		for _, g := range fi.globals {
			params = append(params, u.globalDecl(g))
		}
	} else {
		switch u.entry.Stage {
		case ir.StageVertex:
			prefix = "vertex "
		case ir.StageFragment:
			prefix = "fragment "
		default:
			prefix = "kernel "
		}
		ret = "void"
		if io.outType != "" {
			ret = io.outType
		}
		params = nil
		heapFirst := map[int]string{}
		if io.inType != "" {
			params = append(params, io.inType+" "+io.inVar+" [[stage_in]]")
		}
		for _, g := range fi.globals {
			if g.Space == ir.SpaceUniform || g.Space == ir.SpaceStorage || g.Space == ir.SpacePushConstant || g.Space == ir.SpaceUniformConstant {
				if names := u.bufElems[g]; names != nil {
					for i, n := range names {
						params = append(params, u.bufElemDecl(g)+" "+n+fmt.Sprintf(" [[buffer(%d)]]", u.e.slots[g].Index+i))
					}
					continue
				}
				if s := u.e.slots[g]; s != nil && s.ArgumentBuffer {
					decl := u.globalDecl(g)
					if first, shared := heapFirst[s.Index]; shared {
						// Another element type of the same heap: the one buffer, seen through this type.
						pt := strings.TrimSuffix(decl, " "+u.gnames[g])
						heapLocals = append(heapLocals, fmt.Sprintf("%s = reinterpret_cast<%s>(%s);", decl, pt, first))
						continue
					}
					heapFirst[s.Index] = u.gnames[g]
				}
				params = append(params, u.globalDecl(g)+u.attrFor(g))
			}
		}
		params = append(params, io.params...)
		if len(io.inMembers) > 0 {
			var sb strings.Builder
			fmt.Fprintf(&sb, "struct %s {\n", io.inType)
			for _, mm := range io.inMembers {
				fmt.Fprintf(&sb, "    %s%s;\n", mm.decl, mm.attr)
			}
			sb.WriteString("};\n")
			u.structs.WriteString(sb.String())
		}
		if len(io.outMembers) > 0 {
			var sb strings.Builder
			fmt.Fprintf(&sb, "struct %s {\n", io.outType)
			for _, mm := range io.outMembers {
				fmt.Fprintf(&sb, "    %s%s;\n", mm.decl, mm.attr)
			}
			sb.WriteString("};\n")
			u.structs.WriteString(sb.String())
		}
	}
	fx.ind = 1
	if len(f.Blocks) == 0 {
		u.fail(CodeInvalid, f.Pos, "function %s has no blocks", f.Name)
		return
	}
	var body string
	var prologue []string
	if io != nil {
		prologue = append(append([]string{}, heapLocals...), io.locals...)
		if io.outType != "" {
			fx.decls = append(fx.decls, io.outType+" "+io.outVar+";")
		}
	}
	body = fx.capture(func() { fx.walk(f.Blocks[0], nil) })
	if u.err != nil {
		return
	}
	var sb strings.Builder
	if u.e.opt.DebugLines && f.Pos.Line != 0 {
		file := f.Pos.File
		if u.e.opt.FileName != nil {
			file = u.e.opt.FileName(file)
		}
		sb.WriteString("#line " + strconv.Itoa(f.Pos.Line) + " \"" + file + "\"\n")
	}
	sb.WriteString(prefix + ret + " " + u.fnName[f] + "(")
	if len(params) > 0 {
		sb.WriteString("\n    " + strings.Join(params, ",\n    "))
	}
	sb.WriteString(")\n{\n")
	if fi.precise {
		sb.WriteString("    #pragma clang fp reassociate(off)\n    #pragma clang fp contract(off)\n")
	}
	for _, l := range prologue {
		sb.WriteString("    " + l + "\n")
	}
	for _, d := range fx.decls {
		sb.WriteString("    " + d + "\n")
	}
	sb.WriteString(body)
	sb.WriteString("}\n\n")
	u.funcs.WriteString(sb.String())
}

// bufElemDecl is the reference type of one element of an array of buffers.
func (u *unit) bufElemDecl(g *ir.Global) string {
	q := "constant"
	if g.Space == ir.SpaceStorage {
		q = "device"
		if g.NonWritable {
			q = "const device"
		}
	}
	return q + " " + u.mem(g.Pointee.Elem, false, 0).base + "&"
}
