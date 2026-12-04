package lower

import (
	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

func upperASCII(s string) string {
	b := []byte(s)
	for i, c := range b {
		if c >= 'a' && c <= 'z' {
			b[i] = c - 32
		}
	}
	return string(b)
}

// splitSemantic splits "TEXCOORD3" into "TEXCOORD" and 3 (index 0 when there is none).
func splitSemantic(s string) (string, int) {
	i := len(s)
	for i > 0 && s[i-1] >= '0' && s[i-1] <= '9' {
		i--
	}
	n := 0
	for _, c := range s[i:] {
		n = n*10 + int(c-'0')
	}
	return s[:i], n
}

type entryCtx struct {
	l     *lowerer
	e     *sema.Entry
	info  *EntryInfo
	loc   [2]int // next free location for inputs, outputs
	depth ir.DepthMode
	stage ir.Stage
	b     *ir.Builder
	fn    *fn
	ins   []*ir.Global
	outs  []*ir.Global
}

func (l *lowerer) lowerEntry(e *sema.Entry) {
	impl := l.funcFor(e.Func)
	stage := ir.StageCompute
	switch e.Stage {
	case sema.StageVertex:
		stage = ir.StageVertex
	case sema.StagePixel:
		stage = ir.StageFragment
	}
	w := l.m.AddFunc("main."+e.Name, l.ts.Void)
	ep := l.m.AddEntry(e.Name, stage, w)
	ep.WorkgroupSize = e.NumThreads
	if stage != ir.StageCompute {
		ep.WorkgroupSize = [3]int{1, 1, 1}
	}
	info := EntryInfo{IR: ep, Source: e}
	l.res.Entries = append(l.res.Entries, info)
	ec := &entryCtx{l: l, e: e, info: &l.res.Entries[len(l.res.Entries)-1], stage: stage}
	fc := &fn{l: l, sf: e.Func, body: e.Func.Body, f: w, b: ir.NewBuilder(l.m), vars: map[*sema.Var]ir.Value{}, ret: l.ts.Void}
	fc.b.SetFunc(w)
	fc.b.SetBlock(w.NewBlock("entry"))
	ec.fn = fc
	l.initStatics(fc)
	var args []ir.Value
	type outParam struct {
		p   *sema.Var
		tmp ir.Value
	}
	var outs []outParam
	for pi, p := range e.Func.Params {
		if p.Semantic == "" && e.Func.Decl != nil && pi < len(e.Func.Decl.Params) {
			for _, a := range e.Func.Decl.Params[pi].Annotations {
				if sa, ok := a.(*syntax.SemanticAnnotation); ok {
					p.Semantic = sa.Name
				}
			}
		}
		if p.Mods&syntax.ModOut != 0 {
			tmp := fc.alloca(l.irType(p.Type), p.Name)
			if p.Mods&syntax.ModIn != 0 {
				fc.b.Store(tmp, ec.readInput(p.Name, p.Type, p.Semantic, nil))
			}
			outs = append(outs, outParam{p, tmp})
			args = append(args, tmp)
			continue
		}
		args = append(args, ec.readInput(p.Name, p.Type, p.Semantic, nil))
	}
	r := fc.b.Call(impl, args...)
	for _, o := range outs {
		ec.writeOutput(o.p.Name, o.p.Type, o.p.Semantic, nil, fc.b.Load(o.tmp))
	}
	if impl.Ret.Kind != ir.KVoid {
		ec.writeOutput("result", e.Func.Ret, returnSemantic(e.Func), nil, r)
	}
	fc.b.Ret(nil)
	orderBlocks(w)
	ec.info.Inputs, ec.info.Outputs = ec.ins, ec.outs
	ep.Depth = ec.depth
	ep.EarlyFragmentTests = hasAttr(e.Func.Decl, "earlydepthstencil")
	if err := fc.b.Err(); err != nil && l.err == nil {
		l.fail(coreSpan{}, "%v", err)
	}
}

func hasAttr(d *syntax.FuncDecl, name string) bool {
	if d == nil {
		return false
	}
	for _, a := range d.Attrs {
		if len(a.Name.Parts) == 1 && a.Name.Parts[0].Text == name {
			return true
		}
	}
	return false
}

func returnSemantic(f *sema.Func) string {
	if f.Decl == nil {
		return ""
	}
	for _, a := range f.Decl.ReturnAnnotations {
		if s, ok := a.(*syntax.SemanticAnnotation); ok {
			return s.Name
		}
	}
	return ""
}

// initStatics runs the initializers of static globals that are not constants.
func (l *lowerer) initStatics(fc *fn) {
	for _, v := range l.info.Globals {
		if v.Kind != sema.VarGlobal || v.Init == nil || v.Const != nil {
			continue
		}
		g, ok := l.globals[v]
		if !ok || v.Mods&syntax.ModStatic == 0 {
			continue
		}
		fc.body = l.info.Init
		fc.b.Store(g, fc.initValue(v.Init, v.Type))
	}
	fc.body = fc.sf.Body
}

type builtinSpec struct {
	bi ir.BuiltIn
	t  func(l *lowerer) *ir.Type
}

func u32v(n int) func(l *lowerer) *ir.Type {
	return func(l *lowerer) *ir.Type {
		if n == 1 {
			return l.ts.U32
		}
		return l.ts.Vector(l.ts.U32, n)
	}
}

// builtinFor maps a system-value semantic to a built-in variable for the stage and direction.
func (ec *entryCtx) builtinFor(sem string, out bool) (builtinSpec, bool) {
	name, _ := splitSemantic(upperASCII(sem))
	f4 := func(l *lowerer) *ir.Type { return l.ts.Vector(l.ts.F32, 4) }
	switch name {
	case "SV_POSITION":
		if out {
			return builtinSpec{ir.BuiltInPosition, f4}, true
		}
		return builtinSpec{ir.BuiltInFragCoord, f4}, true
	case "SV_VERTEXID":
		return builtinSpec{ir.BuiltInVertexIndex, u32v(1)}, true
	case "SV_INSTANCEID":
		return builtinSpec{ir.BuiltInInstanceIndex, u32v(1)}, true
	case "SV_ISFRONTFACE":
		return builtinSpec{ir.BuiltInFrontFacing, func(l *lowerer) *ir.Type { return l.ts.Bool }}, true
	case "SV_SAMPLEINDEX":
		return builtinSpec{ir.BuiltInSampleID, u32v(1)}, true
	case "SV_PRIMITIVEID":
		return builtinSpec{ir.BuiltInPrimitiveID, u32v(1)}, true
	case "SV_RENDERTARGETARRAYINDEX":
		return builtinSpec{ir.BuiltInLayer, u32v(1)}, true
	case "SV_VIEWPORTARRAYINDEX":
		return builtinSpec{ir.BuiltInViewportIndex, u32v(1)}, true
	case "SV_DISPATCHTHREADID":
		return builtinSpec{ir.BuiltInGlobalInvocationID, u32v(3)}, true
	case "SV_GROUPTHREADID":
		return builtinSpec{ir.BuiltInLocalInvocationID, u32v(3)}, true
	case "SV_GROUPID":
		return builtinSpec{ir.BuiltInWorkgroupID, u32v(3)}, true
	case "SV_GROUPINDEX":
		return builtinSpec{ir.BuiltInLocalInvocationIndex, u32v(1)}, true
	case "SV_DEPTH", "SV_DEPTHGREATEREQUAL", "SV_DEPTHLESSEQUAL":
		return builtinSpec{ir.BuiltInFragDepth, func(l *lowerer) *ir.Type { return l.ts.F32 }}, true
	case "SV_COVERAGE":
		return builtinSpec{ir.BuiltInSampleMask, func(l *lowerer) *ir.Type { return l.ts.Array(l.ts.U32, 1, 0) }}, true
	}
	return builtinSpec{}, false
}

func isInteger(t layout.Type) bool {
	_, e, _, ok := scalarShape(t)
	return ok && e.IsInteger()
}

// declare creates one stage variable and records what reflection needs.
func (ec *entryCtx) declare(name string, t layout.Type, sem string, f *layout.Field, out bool) *ir.Global {
	l := ec.l
	name = ec.e.Name + "." + name
	space := ir.SpaceInput
	if out {
		space = ir.SpaceOutput
	}
	base, idx := splitSemantic(upperASCII(sem))
	var g *ir.Global
	if bs, ok := ec.builtinFor(sem, out); ok {
		g = l.m.AddGlobal(name, space, bs.t(l))
		g.BuiltIn = bs.bi
		if base == "SV_DEPTHGREATEREQUAL" {
			ec.depth = ir.DepthGreater
		} else if base == "SV_DEPTHLESSEQUAL" {
			ec.depth = ir.DepthLess
		}
	} else {
		g = l.m.AddGlobal(name, space, l.irType(t))
		slot := 0
		if out {
			slot = 1
		}
		loc := ec.loc[slot]
		switch {
		case f != nil && f.Location != nil:
			loc = *f.Location
		case out && base == "SV_TARGET" && ec.stage == ir.StageFragment:
			loc = idx
		}
		n := locationCount(t)
		if f == nil || f.Location == nil {
			if !(out && base == "SV_TARGET" && ec.stage == ir.StageFragment) {
				ec.loc[slot] += n
			}
		}
		g.Location = loc
		if isInteger(t) && (ec.stage == ir.StageFragment && !out || ec.stage == ir.StageVertex && out) {
			g.Flat = true
		}
		if f != nil {
			switch f.Interp {
			case layout.InterpFlat:
				g.Flat = true
			case layout.InterpNoPerspective:
				g.NoPerspective = true
			case layout.InterpCentroid:
				g.Centroid = true
			case layout.InterpSample:
				g.Sample = true
			}
		}
	}
	si := SemInfo{Name: name, Semantic: base, Index: idx, Type: t}
	if f != nil {
		si.Format = f.VertexFormat
	}
	if out {
		ec.outs = append(ec.outs, g)
		ec.info.OutSems = append(ec.info.OutSems, si)
	} else {
		ec.ins = append(ec.ins, g)
		ec.info.InSems = append(ec.info.InSems, si)
	}
	return g
}

func locationCount(t layout.Type) int {
	switch x := t.(type) {
	case *layout.MatrixType:
		return x.Rows
	case *layout.ArrayType:
		return x.Length * locationCount(x.Elem)
	}
	return 1
}

func (ec *entryCtx) readInput(name string, t layout.Type, sem string, f *layout.Field) ir.Value {
	fc := ec.fn
	if st, ok := t.(*layout.Struct); ok && sem == "" {
		parts := make([]ir.Value, len(st.Fields))
		for i := range st.Fields {
			parts[i] = ec.readInput(name+"."+st.Fields[i].Name, st.Fields[i].Type, st.Fields[i].Semantic, &st.Fields[i])
		}
		return fc.b.Construct(ec.l.irType(t), parts...)
	}
	g := ec.declare(name, t, sem, f, false)
	v := ir.Value(fc.b.Load(g))
	if g.BuiltIn == ir.BuiltInSampleMask {
		v = fc.b.Extract(v, 0)
	}
	want := ec.l.irType(t)
	if v.Type() != want {
		v = fc.b.Convert(want, v)
	}
	return v
}

func (ec *entryCtx) writeOutput(name string, t layout.Type, sem string, f *layout.Field, v ir.Value) {
	fc := ec.fn
	if st, ok := t.(*layout.Struct); ok && sem == "" {
		for i := range st.Fields {
			fv := fc.b.Extract(v, int64(i))
			ec.writeOutput(name+"."+st.Fields[i].Name, st.Fields[i].Type, st.Fields[i].Semantic, &st.Fields[i], fv)
		}
		return
	}
	g := ec.declare(name, t, sem, f, true)
	pt := g.Pointee
	if g.BuiltIn == ir.BuiltInSampleMask {
		fc.b.Store(fc.b.Chain(g, fc.m().Int(0)), fc.convScalar(v, fc.m().Types.U32))
		return
	}
	if v.Type() != pt {
		v = fc.b.Convert(pt, v)
	}
	fc.b.Store(g, v)
}
