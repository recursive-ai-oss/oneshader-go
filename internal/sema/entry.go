package sema

import (
	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

var unsupportedStages = map[string]bool{
	"hull": true, "domain": true, "geometry": true, "mesh": true, "amplification": true, "raygeneration": true,
	"intersection": true, "anyhit": true, "closesthit": true, "miss": true, "callable": true, "node": true,
}

// finish runs the checks that need every function: entry points, recursion, undefined functions,
// stage restrictions, push constants and binding collisions.
func (c *checker) finish(unit *syntax.Unit) {
	// Entry points in declaration order.
	explicit := len(c.opts.EntryPoints) > 0
	found := map[string]bool{}
	for _, f := range c.allFuncs {
		if f.tmpl != nil || f.Decl == nil || f.Owner != nil {
			continue
		}
		var forced *Stage
		if explicit {
			for i := range c.opts.EntryPoints {
				if r := &c.opts.EntryPoints[i]; r.Name == f.Name {
					if f.Decl.Body != nil {
						forced = &r.Stage
						found[f.Name] = true
					}
					break
				}
			}
			if forced == nil {
				continue
			}
		}
		if e := c.entryPoint(f, forced); e != nil {
			f.Entry = e
			c.info.Entries = append(c.info.Entries, e)
		}
	}
	for _, r := range c.opts.EntryPoints {
		if !found[r.Name] {
			c.errorf(diag.CodeBadEntryPoint, diag.Span{}, "entry point '%s' was requested but the file defines no function with that name; check the spelling or remove it from the entry point list", r.Name)
			found[r.Name] = true
		}
	}
	if len(c.info.Entries) == 0 && !explicit {
		c.warnf(diag.CodeBadEntryPoint, diag.Span{}, "the file has no entry point: mark a function with [shader(\"vertex\")], [shader(\"pixel\")] or [shader(\"compute\")] so it can be compiled")
	}
	for _, f := range c.allFuncs {
		if f.called && f.tmpl == nil && (f.Decl == nil || f.Decl.Body == nil) {
			c.errorf(diag.CodeBadFunction, f.nameSpan, "function '%s' is called but never defined; add its body", f.Name)
		}
	}
	c.recursion()
	for _, e := range c.info.Entries {
		c.stageRules(e)
	}
	c.bindingCollisions()
	c.numberBindings()
}

// entryPoint validates the attributes of a function and returns its Entry if it is one.
func (c *checker) entryPoint(f *Func, forced *Stage) *Entry {
	var shader *syntax.Attribute
	var numthreads *syntax.Attribute
	for _, a := range f.Decl.Attrs {
		switch attrName(a) {
		case "shader":
			if shader != nil {
				c.errorf(diag.CodeBadAttribute, a.Span(), "a function can have only one [shader(...)] attribute; remove the conflicting one")
				continue
			}
			shader = a
		case "numthreads":
			if numthreads != nil {
				c.errorf(diag.CodeBadAttribute, a.Span(), "a function can have only one [numthreads(...)] attribute")
				continue
			}
			numthreads = a
		case "vk::builtin":
			// Read in entrySemantics, once the stage is known.
		default:
			c.unknownAttr(a, "function")
		}
	}
	if shader == nil && forced == nil {
		return nil
	}
	e := &Entry{Func: f, Name: f.Name}
	if forced != nil {
		e.Stage = *forced
		return c.finishEntry(e, f, numthreads)
	}
	name, ok := attrString(shader)
	if !ok {
		c.errorf(diag.CodeBadEntryPoint, shader.Span(), "[shader] needs a stage name: [shader(\"vertex\")], [shader(\"pixel\")] or [shader(\"compute\")]")
		return nil
	}
	switch name {
	case "vertex":
		e.Stage = StageVertex
	case "pixel":
		e.Stage = StagePixel
	case "compute":
		e.Stage = StageCompute
	default:
		if unsupportedStages[name] {
			c.errorf(diag.CodeBadEntryPoint, shader.Span(), "the '%s' stage is not supported; only vertex, pixel and compute shaders can be compiled", name)
		} else {
			c.errorf(diag.CodeBadEntryPoint, shader.Span(), "'%s' is not a shader stage; use \"vertex\", \"pixel\" or \"compute\"", name)
		}
		return nil
	}
	return c.finishEntry(e, f, numthreads)
}

func (c *checker) finishEntry(e *Entry, f *Func, numthreads *syntax.Attribute) *Entry {
	if f.Decl.Body == nil {
		return nil
	}
	if e.Stage == StageCompute {
		c.numThreads(e, f, numthreads)
		if f.Ret.Kind() != layout.KindVoid && !isErr(f.Ret) {
			c.errorf(diag.CodeBadEntryPoint, f.nameSpan, "a compute entry point must return void, not '%s'; write results to a buffer or texture", f.Ret.String())
		}
	}
	c.entrySemantics(e)
	return e
}

func (c *checker) numThreads(e *Entry, f *Func, a *syntax.Attribute) {
	if a == nil {
		c.errorf(diag.CodeBadEntryPoint, f.nameSpan, "the compute entry point '%s' needs [numthreads(x, y, z)]", f.Name)
		return
	}
	fc := c.initCtx(f.scope)
	if len(a.Args) != 3 {
		sp := a.Span()
		if n := len(a.Args); n > 0 {
			sp = a.Args[n-1].Span()
		}
		c.errorf(diag.CodeBadAttribute, sp, "[numthreads] takes three arguments (x, y, z), %d were given", len(a.Args))
		return
	}
	limits := [3]int64{1024, 1024, 64}
	ok := true
	var v [3]int64
	for i, arg := range a.Args {
		n, good := fc.constIntExpr(arg, "a numthreads value")
		if !good {
			ok = false
			continue
		}
		if n < 1 || n > limits[i] {
			c.errorf(diag.CodeBadEntryPoint, arg.Span(), "numthreads %c is %d; it must be between 1 and %d", "xyz"[i], n, limits[i])
			ok = false
			continue
		}
		v[i] = n
	}
	if ok {
		if v[0]*v[1]*v[2] > 1024 {
			c.errorf(diag.CodeBadEntryPoint, a.Span(), "numthreads(%d, %d, %d) has %d threads; a workgroup can have at most 1024", v[0], v[1], v[2], v[0]*v[1]*v[2])
			return
		}
		e.NumThreads = [3]int{int(v[0]), int(v[1]), int(v[2])}
	}
}

var systemValues = map[string]bool{}

func init() {
	for _, n := range []string{"sv_position", "sv_target", "sv_depth", "sv_depthgreaterequal", "sv_depthlessequal", "sv_coverage",
		"sv_vertexid", "sv_instanceid", "sv_isfrontface", "sv_primitiveid", "sv_sampleindex", "sv_rendertargetarrayindex",
		"sv_viewportarrayindex", "sv_clipdistance", "sv_culldistance", "sv_dispatchthreadid", "sv_groupid", "sv_groupindex",
		"sv_groupthreadid", "sv_stencilref", "sv_innercoverage", "sv_shadingrate", "sv_viewid", "sv_barycentrics",
		"sv_cullprimitive", "sv_domainlocation", "sv_tessfactor", "sv_insidetessfactor", "sv_gsinstanceid", "sv_outputcontrolpointid"} {
		systemValues[n] = true
	}
}

func asciiLower(s string) string {
	b := []byte(s)
	for i, ch := range b {
		if ch >= 'A' && ch <= 'Z' {
			b[i] = ch + 32
		}
	}
	return string(b)
}

// semanticBase lowercases a semantic and strips trailing digits: "SV_Target1" -> "sv_target".
func semanticBase(s string) string {
	s = asciiLower(s)
	end := len(s)
	for end > 0 && s[end-1] >= '0' && s[end-1] <= '9' {
		end--
	}
	return s[:end]
}

// entrySemantics checks the semantics of an entry point's parameters and result against its stage.
func (c *checker) entrySemantics(e *Entry) {
	f := e.Func
	for i, p := range f.Params {
		var sem string
		var sp diag.Span = p.Span
		if i < len(f.Decl.Params) {
			for _, an := range f.Decl.Params[i].Annotations {
				if s, ok := an.(*syntax.SemanticAnnotation); ok {
					sem = s.Name
				}
			}
		}
		if i < len(f.Decl.Params) {
			p.Builtin = c.stageBuiltin(e, f.Decl.Params[i].Attrs, p.Type, p.Mods&syntax.ModOut != 0, "parameter")
		}
		c.semanticOf(e, p.Type, sem, sp, p.Name, true, 0)
	}
	f.RetBuiltin = c.stageBuiltin(e, f.Decl.Attrs, f.Ret, true, "result")
	var rsem string
	for _, an := range f.Decl.ReturnAnnotations {
		if s, ok := an.(*syntax.SemanticAnnotation); ok {
			rsem = s.Name
		}
	}
	if f.Ret != nil && f.Ret.Kind() != layout.KindVoid && e.Stage != StageCompute {
		c.semanticOf(e, f.Ret, rsem, f.nameSpan, f.Name, false, 0)
	}
}

// semanticOf checks one parameter or result type: a struct's fields each need a semantic, anything else
// needs sem itself.
func (c *checker) semanticOf(e *Entry, t layout.Type, sem string, sp diag.Span, what string, input bool, depth int) {
	if isErr(t) || depth > 16 {
		return
	}
	if st, ok := t.(*layout.Struct); ok && sem == "" {
		for _, fl := range st.Fields {
			c.semanticOf(e, fl.Type, fl.Semantic, sp, what+"."+fl.Name, input, depth+1)
		}
		return
	}
	for {
		a, ok := t.(*layout.ArrayType)
		if !ok {
			break
		}
		t = a.Elem
	}
	if _, isRes := t.(*layout.ResourceType); isRes {
		return
	}
	if sem == "" {
		dir := "result"
		if input {
			dir = "parameter"
		}
		c.errorf(diag.CodeBadSemantic, sp, "the %s '%s' of the %s entry point '%s' has no semantic; add one such as : TEXCOORD0 or : SV_Position", dir, what, e.Stage.String(), e.Name)
		return
	}
	base := semanticBase(sem)
	if len(base) >= 3 && base[:3] == "sv_" {
		if !systemValues[base] {
			c.errorf(diag.CodeBadSemantic, sp, "'%s' is not a known system-value semantic", sem)
			return
		}
		c.stageSemantic(e, base, sem, sp, input)
	} else if e.Stage == StageCompute {
		c.errorf(diag.CodeBadSemantic, sp, "a compute entry point takes only system values such as SV_DispatchThreadID, SV_GroupID, SV_GroupThreadID and SV_GroupIndex, not '%s'", sem)
	}
}

func (c *checker) stageSemantic(e *Entry, base, sem string, sp diag.Span, input bool) {
	bad := func(why string) {
		c.errorf(diag.CodeBadSemantic, sp, "%s is not valid here: %s", sem, why)
	}
	switch e.Stage {
	case StageCompute:
		switch base {
		case "sv_dispatchthreadid", "sv_groupid", "sv_groupindex", "sv_groupthreadid":
		default:
			bad("a compute entry point only has the dispatch, group and thread ids")
		}
	case StageVertex:
		switch base {
		case "sv_position", "sv_clipdistance", "sv_culldistance", "sv_rendertargetarrayindex", "sv_viewportarrayindex", "sv_shadingrate":
			if input && base != "sv_position" {
				bad("it is a vertex output")
			}
		case "sv_vertexid", "sv_instanceid", "sv_viewid", "sv_primitiveid":
			if !input && base != "sv_primitiveid" {
				bad("it is a vertex input")
			}
		default:
			bad("a vertex shader cannot use this system value")
		}
	case StagePixel:
		switch base {
		case "sv_target", "sv_depth", "sv_depthgreaterequal", "sv_depthlessequal", "sv_coverage", "sv_stencilref":
			if input && base != "sv_coverage" {
				bad("it is a pixel output")
			}
		case "sv_position", "sv_isfrontface", "sv_primitiveid", "sv_sampleindex", "sv_innercoverage", "sv_barycentrics",
			"sv_clipdistance", "sv_culldistance", "sv_rendertargetarrayindex", "sv_viewportarrayindex", "sv_shadingrate", "sv_viewid":
			if !input && base != "sv_coverage" {
				bad("it is a pixel input")
			}
		default:
			bad("a pixel shader cannot use this system value")
		}
	}
}

// reachable lists the functions reachable from f (including f) in a stable order.
func reachable(f *Func) []*Func {
	seen := map[*Func]bool{f: true}
	out := []*Func{f}
	for i := 0; i < len(out); i++ {
		for _, cal := range out[i].Calls {
			if !seen[cal] {
				seen[cal] = true
				out = append(out, cal)
			}
		}
	}
	return out
}

// stageRules checks what an entry point and the functions it calls may do in its stage.
func (c *checker) stageRules(e *Entry) {
	fns := reachable(e.Func)
	for _, f := range fns {
		if e.Stage == StageCompute {
			for _, sp := range f.discards {
				c.errorf(diag.CodeBadJump, sp, "'discard' is only available in pixel shaders, not in the compute entry point '%s'", e.Name)
			}
		} else {
			for _, sp := range f.barriers {
				c.errorf(diag.CodeBadAtomic, sp, "barriers synchronize a thread group and are only available in compute shaders, not in the %s entry point '%s'", e.Stage.String(), e.Name)
			}
		}
	}
	if e.Stage == StageCompute {
		c.sharedMemory(e, fns)
	}
	// One push-constant block per entry point.
	var blocks []*Var
	seen := map[*Var]bool{}
	for _, f := range fns {
		for _, v := range c.usedGlobals[f] {
			if v.PushConstant && !seen[v] {
				seen[v] = true
				blocks = append(blocks, v)
			}
		}
	}
	if len(blocks) > 1 {
		// The block declared later is the one to remove.
		sortVarsBySpan(blocks)
		c.errorf(diag.CodeBadPushConstant, blocks[1].Span, "the entry point '%s' reads two push constant blocks ('%s' and '%s'); an entry point can use only one", e.Name, blocks[0].Name, blocks[1].Name)
	}
}

func sortVarsBySpan(vs []*Var) {
	for i := 1; i < len(vs); i++ {
		for j := i; j > 0 && (vs[j].Span.Line < vs[j-1].Span.Line || vs[j].Span.Line == vs[j-1].Span.Line && vs[j].Span.Column < vs[j-1].Span.Column); j-- {
			vs[j], vs[j-1] = vs[j-1], vs[j]
		}
	}
}

// recursion reports functions that call themselves, directly or through others.
func (c *checker) recursion() {
	index := map[*Func]int{}
	low := map[*Func]int{}
	onStack := map[*Func]bool{}
	var stack []*Func
	counter := 0
	reported := map[*Func]bool{}
	var visit func(f *Func, depth int)
	visit = func(f *Func, depth int) {
		counter++
		index[f], low[f] = counter, counter
		stack = append(stack, f)
		onStack[f] = true
		for _, g := range f.Calls {
			if depth > 4096 {
				break
			}
			if _, seen := index[g]; !seen {
				visit(g, depth+1)
				if low[g] < low[f] {
					low[f] = low[g]
				}
			} else if onStack[g] && index[g] < low[f] {
				low[f] = index[g]
			}
		}
		if low[f] == index[f] {
			var scc []*Func
			for {
				g := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				onStack[g] = false
				scc = append(scc, g)
				if g == f {
					break
				}
			}
			self := false
			if len(scc) == 1 {
				for _, g := range f.Calls {
					if g == f {
						self = true
					}
				}
			}
			if len(scc) > 1 || self {
				first := scc[0]
				for _, g := range scc {
					if g.nameSpan.Line < first.nameSpan.Line || g.nameSpan.Line == first.nameSpan.Line && g.nameSpan.Column < first.nameSpan.Column {
						first = g
					}
				}
				if !reported[first] {
					reported[first] = true
					if len(scc) == 1 {
						c.errorf(diag.CodeBadFunction, first.nameSpan, "function '%s' calls itself; recursion is not supported on GPUs, use a loop instead", first.Name)
					} else {
						c.errorf(diag.CodeBadFunction, first.nameSpan, "function '%s' is part of a call cycle with %d other function%s; recursion is not supported on GPUs, use a loop instead", first.Name, len(scc)-1, plural(len(scc)-1))
					}
				}
			}
		}
	}
	for _, f := range c.info.Funcs {
		if _, seen := index[f]; !seen {
			visit(f, 0)
		}
	}
}

type bindKey struct {
	set, binding int
}

// bindingCollisions reports two resources that map to the same Vulkan set and binding.
func (c *checker) bindingCollisions() {
	ownerCB := map[bindKey]string{}
	check := func(set, binding int, name string, sp diag.Span) {
		{
			k := bindKey{set, binding}
			if prev, ok := ownerCB[k]; ok {
				c.errorf(diag.CodeBindingCollision, sp, "'%s' uses binding %d of set %d, which '%s' already uses; give one of them another register, or add [[vk::binding(binding, set)]]", name, k.binding, k.set, prev)
				return
			}
			ownerCB[k] = name
		}
	}
	for _, v := range c.info.Globals {
		switch {
		case v.Kind == VarResource && v.VkBinding != nil:
			check(v.VkBinding.Set, v.VkBinding.Binding, v.Name, v.Span)
		case v.Kind == VarResource && v.Register != nil && !v.PushConstant && v.VkBinding == nil:
			check(v.Register.Space, v.Register.Index, v.Name, v.Span)
		}
	}
	for _, cb := range c.info.CBuffers {
		switch {
		case cb.Decl == nil || cb.Decl.Name == nil:
		case cb.VkBinding != nil:
			check(cb.VkBinding.Set, cb.VkBinding.Binding, cb.Name, cb.Decl.Name.Span)
		case cb.Register != nil:
			check(cb.Register.Space, cb.Register.Index, cb.Name, cb.Decl.Name.Span)
		}
	}
}

// maxSharedBytes is the most groupshared memory one entry point may declare.
const maxSharedBytes = 256 << 10

// sharedMemory checks the groupshared variables the entry point and its callees use against the limit and,
// when asked, against what WebGPU and Metal guarantee.
func (c *checker) sharedMemory(e *Entry, fns []*Func) {
	var total int64
	seen := map[*Var]bool{}
	for _, f := range fns {
		for _, v := range c.usedGlobals[f] {
			if v.Mods&syntax.ModGroupShared == 0 || seen[v] {
				continue
			}
			seen[v] = true
			if sz, ok := c.sizeBytes(v.Type); ok {
				total += sz
			}
		}
	}
	if total > maxSharedBytes {
		c.errorf(diag.CodeLimit, e.Func.nameSpan, "the entry point '%s' uses %d bytes of groupshared memory; the most allowed is %d; use smaller arrays or fewer tiles", e.Name, total, maxSharedBytes)
		return
	}
	if c.opts.WarnSharedWebGPU && total > 16384 {
		c.warnf(diag.CodeSharedMemory, e.Func.nameSpan, "the entry point '%s' uses %d bytes of groupshared memory; WebGPU guarantees only 16384, so it may fail on some devices", e.Name, total)
	}
	if c.opts.WarnSharedMetal && total > 32768 {
		c.warnf(diag.CodeSharedMemory, e.Func.nameSpan, "the entry point '%s' uses %d bytes of groupshared memory; Metal guarantees only 32768, so it may fail on some devices", e.Name, total)
	}
}

// stageBuiltin reads [[vk::builtin("PointSize")]] on an entry point's parameter or result. It selects gl_PointSize
// (MSL [[point_size]]), so it only means something on a vertex output. DXC accepts it on the result and on struct
// members; on a bare out parameter it refuses with an unrelated message, which this compiler does not copy.
func (c *checker) stageBuiltin(e *Entry, attrs []*syntax.Attribute, t layout.Type, output bool, what string) string {
	name := ""
	for _, a := range attrs {
		if attrName(a) != "vk::builtin" {
			continue
		}
		n := c.builtinAttr(a, t)
		if n == "" {
			continue
		}
		if !output || e.Stage != StageVertex {
			c.errorf(diag.CodeBadAttribute, a.Span(), "[[vk::builtin(\"PointSize\")]] selects a vertex shader output; put it on an out parameter or the result of a vertex entry point, not on this %s", what)
			continue
		}
		name = n
	}
	return name
}
