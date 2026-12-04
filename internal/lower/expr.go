package lower

import (
	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

type coreSpan = diag.Span

// place is an assignable location: a pointer, a swizzle of the vector it points to, or a texel.
type place struct {
	ptr ir.Value
	sw  []int
	// texel store: img is the image pointer, coord the coordinate.
	img, coord ir.Value
	imgT       layout.Type
	// mcols is the column count when sw selects elements of a matrix (flat row*cols+col indices).
	mcols int
	// bit is the bit-field the place stands for; ptr then points to its storage unit.
	bit *layout.BitField
}

func (fc *fn) tt(e syntax.Expr) layout.Type { return fc.body.Types[e] }

func (fc *fn) it(t layout.Type) *ir.Type { return fc.l.irType(t) }

func (fc *fn) m() *ir.Module { return fc.l.m }

func (fc *fn) fail(e syntax.Node, f string, a ...any) {
	fc.l.fail(e.Span(), f, a...)
}

// undef is a placeholder value after a failure.
func (fc *fn) undef(t layout.Type) ir.Value {
	return fc.m().Undef(fc.it(t))
}

// rv evaluates e to a value of its type, converted to the type its context wants.
func (fc *fn) rv(e syntax.Expr) ir.Value {
	target := fc.body.Conv[e]
	if target == nil {
		target = fc.tt(e)
	}
	if c := fc.body.Consts[e]; c != nil && !c.Spec && target != nil {
		if k := fc.l.splatConst(fc.it(target), wrapMin16(target, c)); k != nil {
			return k
		}
	}
	v := fc.expr(e)
	if v == nil {
		return fc.undef(target)
	}
	if t := fc.tt(e); t != nil && fc.body.Conv[e] != nil {
		return fc.conv(v, t, target)
	}
	return v
}

// rvAs evaluates e and converts it to t.
func (fc *fn) rvAs(e syntax.Expr, t layout.Type) ir.Value {
	if c := fc.body.Consts[e]; c != nil && !c.Spec {
		if k := fc.l.splatConst(fc.it(t), wrapMin16(t, c)); k != nil {
			return k
		}
	}
	return fc.conv(fc.expr(e), fc.tt(e), t)
}

func (fc *fn) expr(e syntax.Expr) ir.Value {
	if len(fc.sels) > 0 {
		if v := fc.selUse(e); v != nil {
			return fc.expandSel(e, v)
		}
	}
	t := fc.tt(e)
	if fc.l.err != nil {
		return fc.undefOrNil(t)
	}
	if sp := e.Span(); sp.Line != 0 {
		fc.b.Pos = pos(sp)
	}
	prev := fc.b.Relaxed
	fc.b.Relaxed = isMin16Type(t)
	v := fc.expr0(e)
	fc.b.Relaxed = prev
	if v == nil {
		return fc.undefOrNil(t)
	}
	return v
}

func (fc *fn) undefOrNil(t layout.Type) ir.Value {
	if t == nil || fc.it(t).Kind == ir.KVoid {
		return nil
	}
	return fc.undef(t)
}

func (fc *fn) expr0(e syntax.Expr) ir.Value {
	switch x := e.(type) {
	case *syntax.ParenExpr:
		return fc.expr(x.X)
	case *syntax.LiteralExpr:
		return fc.literal(x)
	case *syntax.NameExpr:
		return fc.name(x)
	case *syntax.BinaryExpr:
		return fc.binary(x)
	case *syntax.UnaryExpr:
		return fc.unary(x)
	case *syntax.AssignExpr:
		return fc.assign(x)
	case *syntax.CondExpr:
		return fc.cond(x)
	case *syntax.CommaExpr:
		fc.expr(x.L)
		return fc.expr(x.R)
	case *syntax.CastExpr:
		return fc.castOrConstruct(x, x.X)
	case *syntax.ConstructExpr:
		return fc.construct(fc.tt(x), x.Args)
	case *syntax.CallExpr:
		return fc.call(x)
	case *syntax.IndexExpr, *syntax.MemberExpr, *syntax.ThisExpr:
		if p, ok := fc.place(e); ok {
			return fc.loadPlace(p, fc.tt(e))
		}
		return fc.extractExpr(e)
	case *syntax.SizeofExpr:
		if c := fc.body.Consts[e]; c != nil {
			return fc.l.constOf(fc.m().Types.U32, c)
		}
	case *syntax.InitListExpr:
		return fc.initValue(e, fc.tt(e))
	}
	fc.fail(e, "unsupported expression")
	return nil
}

func (fc *fn) literal(x *syntax.LiteralExpr) ir.Value {
	t := fc.it(fc.tt(x))
	switch x.Kind {
	case syntax.LiteralBool:
		return fc.m().Bool(x.Text == "true")
	case syntax.LiteralFloat:
		return fc.m().ScalarConst(t, floatBits(t, x.Float))
	}
	if t.Kind == ir.KFloat {
		return fc.m().ScalarConst(t, floatBits(t, float64(x.Uint)))
	}
	return fc.m().ScalarConst(t, x.Uint)
}

// varPtr returns the pointer of a variable (or the handle of a resource).
func (fc *fn) varPtr(v *sema.Var, at syntax.Node) (ir.Value, bool) {
	if p, ok := fc.vars[v]; ok {
		return p, true
	}
	if fc.sels[v] != nil {
		fc.l.refuse(fc.b.Pos, "'%s' names one of several resources chosen by a branch; use it directly (t.Sample(...), t[i], or as an argument of a call), not copy or store it", v.Name)
		return nil, false
	}
	if g, ok := fc.l.globals[v]; ok {
		return g, true
	}
	if r, ok := fc.l.cbGlobal[v]; ok {
		return fc.b.Chain(r.g, fc.m().Int(int32(r.idx))), true
	}
	switch v.Kind {
	case sema.VarField, sema.VarStaticField:
		if v.Kind == sema.VarField && fc.this != nil {
			return fc.fieldPtr(fc.this, v), true
		}
	}
	return nil, false
}

func (fc *fn) name(x *syntax.NameExpr) ir.Value {
	switch r := fc.body.Refs[x].(type) {
	case *sema.Var:
		if r.Kind == sema.VarSpecConst {
			if s, ok := fc.l.specs[r]; ok {
				return s
			}
			if k, ok := fc.l.specVals[r]; ok {
				return k
			}
		}
		if r.Const != nil && !r.Const.Spec && r.Kind != sema.VarLocal && r.Kind != sema.VarParam {
			if k := fc.l.splatConst(fc.it(r.Type), r.Const); k != nil {
				return k
			}
		}
		if r.Const != nil && r.Const.Spec && r.Kind == sema.VarGlobal && r.Init != nil && r.Mods&syntax.ModStatic != 0 {
			// A static constant derived from a specialization constant stays an expression of it, as in DXC's
			// module, so only the entry points that use it depend on the specialization.
			saved := fc.body
			fc.body = fc.l.info.Init
			v := fc.initValue(r.Init, r.Type)
			fc.body = saved
			return v
		}
		p, ok := fc.varPtr(r, x)
		if !ok {
			fc.fail(x, "'%s' has no storage here", r.Name)
			return nil
		}
		switch rt := r.Type.(type) {
		case *layout.ResourceType:
			if rt.Resource == layout.ConstantBuffer && rt.Element != nil {
				return fc.loadPlace(place{ptr: p}, rt.Element)
			}
			return p
		case *layout.SamplerType:
			return p
		}
		if g, ok := p.(*ir.Global); ok && g.Space == ir.SpaceUniformConstant {
			return p
		}
		return fc.loadPlace(place{ptr: p}, r.Type)
	}
	fc.fail(x, "unsupported name reference %T", fc.body.Refs[x])
	return nil
}

// handle evaluates an expression denoting a resource or sampler to its pointer.
func (fc *fn) handle(e syntax.Expr) ir.Value {
	if p, ok := fc.place(e); ok {
		return p.ptr
	}
	return fc.expr(e)
}

// place resolves an assignable expression.
func (fc *fn) place(e syntax.Expr) (place, bool) {
	switch x := e.(type) {
	case *syntax.ParenExpr:
		return fc.place(x.X)
	case *syntax.ThisExpr:
		if fc.this != nil {
			return place{ptr: fc.this}, true
		}
	case *syntax.NameExpr:
		if v, ok := fc.body.Refs[x].(*sema.Var); ok {
			if v.Kind == sema.VarSpecConst || v.Kind == sema.VarEnumerator {
				return place{}, false
			}
			if v.Const != nil && !v.Const.Spec && v.Kind != sema.VarLocal && v.Kind != sema.VarParam {
				return place{}, false
			}
			if p, ok := fc.varPtr(v, x); ok {
				return place{ptr: p}, true
			}
		}
	case *syntax.MemberExpr:
		if sw, ok := fc.body.Swizzles[x]; ok {
			bp, ok := fc.place(x.X)
			if !ok || bp.sw != nil || bp.img != nil {
				return place{}, false
			}
			if mt, ok := fc.tt(x.X).(*layout.MatrixType); ok && !isDegenerateMatrix(mt) {
				return place{ptr: bp.ptr, sw: sw, mcols: mt.Cols}, true
			}
			return place{ptr: bp.ptr, sw: sw}, true
		}
		if v, ok := fc.body.Refs[x].(*sema.Var); ok && v.Kind == sema.VarField {
			bp, ok := fc.place(x.X)
			if !ok || bp.sw != nil || bp.img != nil {
				return place{}, false
			}
			_, bf := fc.l.slotRef(v)
			return place{ptr: fc.fieldPtr(bp.ptr, v), bit: bf}, true
		}
		if v, ok := fc.body.Refs[x].(*sema.Var); ok && v.Kind == sema.VarStaticField {
			if p, ok := fc.varPtr(v, x); ok {
				return place{ptr: p}, true
			}
		}
	case *syntax.IndexExpr:
		return fc.indexPlace(x)
	}
	return place{}, false
}

func (fc *fn) indexPlace(x *syntax.IndexExpr) (place, bool) {
	bt := fc.tt(x.X)
	switch t := bt.(type) {
	case *layout.ResourceType:
		return fc.resourceIndexPlace(x, t)
	case *layout.DescriptorHeapType:
		target := fc.body.Conv[x]
		if target == nil {
			return place{}, false
		}
		g := fc.l.heapElement(t.Samplers, target, fc.b.Pos)
		if g == nil {
			return place{}, false
		}
		iv := fc.indexValue(x.Index)
		ch := fc.b.Chain(g, iv)
		ch.NonUniform = fc.nonUniformIndex(x.Index, iv)
		return place{ptr: ch}, true
	case *layout.Struct:
		return place{}, false
	case *layout.CooperativeMatrixType:
		bp, ok := fc.place(x.X)
		if !ok || bp.sw != nil || bp.img != nil {
			return place{}, false
		}
		return place{ptr: fc.b.Chain(bp.ptr, fc.indexValue(x.Index))}, true
	case *layout.MatrixType:
		if isDegenerateMatrix(t) {
			bp, ok := fc.place(x.X)
			if !ok || bp.sw != nil || bp.img != nil {
				return place{}, false
			}
			if t.Rows == 1 { // the only row is the whole vector
				return bp, true
			}
			return place{ptr: fc.b.Chain(bp.ptr, fc.indexValue(x.Index))}, true
		}
		bp, ok := fc.place(x.X)
		if !ok || bp.sw != nil || bp.img != nil {
			return place{}, false
		}
		return place{ptr: fc.b.Chain(bp.ptr, fc.indexValue(x.Index))}, true
	case *layout.VectorType:
		if t.Count == 1 {
			return fc.place(x.X)
		}
		bp, ok := fc.place(x.X)
		if !ok || bp.sw != nil || bp.img != nil {
			return place{}, false
		}
		return place{ptr: fc.b.Chain(bp.ptr, fc.indexValue(x.Index))}, true
	case *layout.ArrayType:
		bp, ok := fc.place(x.X)
		if !ok || bp.sw != nil || bp.img != nil {
			return place{}, false
		}
		iv := fc.indexValue(x.Index)
		ch := fc.b.Chain(bp.ptr, iv)
		ch.NonUniform = fc.nonUniformIndex(x.Index, iv)
		return place{ptr: ch}, true
	}
	return place{}, false
}

// nonUniformIndex reports whether an index was marked with NonUniformResourceIndex, directly or through a
// local variable that was assigned such a value.
func (fc *fn) nonUniformIndex(e syntax.Expr, v ir.Value) bool {
	for i := 0; i < 4; i++ {
		in, ok := v.(*ir.Inst)
		if !ok {
			break
		}
		if in.NonUniform {
			return true
		}
		if in.Op != ir.OpConvert && in.Op != ir.OpBitcast {
			break
		}
		v = in.Args[0]
	}
	if ne, ok := e.(*syntax.NameExpr); ok {
		if r, ok := fc.body.Refs[ne].(*sema.Var); ok {
			return fc.nuVars[r]
		}
	}
	return false
}

// noteNonUniform records that a local variable now holds a NonUniformResourceIndex value.
func (fc *fn) noteNonUniform(v *sema.Var, init syntax.Expr) {
	call, ok := init.(*syntax.CallExpr)
	if !ok {
		return
	}
	if c := fc.body.Calls[call]; c != nil && c.Intrinsic == "NonUniformResourceIndex" {
		if fc.nuVars == nil {
			fc.nuVars = map[*sema.Var]bool{}
		}
		fc.nuVars[v] = true
	}
}

// indexValue evaluates an index as a 32-bit integer.
func (fc *fn) indexValue(e syntax.Expr) ir.Value {
	v := fc.rv(e)
	t := v.Type()
	if t.Kind == ir.KInt && t.Width == 32 {
		return v
	}
	return fc.b.Convert(fc.m().Types.U32, v)
}

func (fc *fn) loadPlace(p place, t layout.Type) ir.Value {
	if p.bit != nil {
		return fc.bitRead(fc.b.Load(p.ptr), p.bit)
	}
	if p.img == nil && p.sw == nil && t != nil {
		if pt := p.ptr.Type(); pt.Kind == ir.KPointer {
			if want := fc.it(t); !samePlain(pt.Elem, want) && (want.Kind == ir.KStruct || want.Kind == ir.KArray) {
				tmp := fc.alloca(want, "agg")
				fc.copyAgg(tmp, p.ptr)
				return fc.b.Load(tmp)
			}
		}
	}
	switch {
	case p.img != nil:
		return fc.texLoadPlace(p, t)
	case p.sw != nil && p.mcols > 0:
		return fc.matSwizzleOf(fc.b.Load(p.ptr), p.sw, p.mcols)
	case p.sw != nil:
		v := fc.swizzleOf(fc.b.Load(p.ptr), p.sw)
		if t != nil {
			if want := fc.it(t); v.Type() != want && want.ScalarOf() != nil && v.Type().ScalarOf() != nil &&
				(want.ScalarOf().Kind == ir.KBool) != (v.Type().ScalarOf().Kind == ir.KBool) {
				return fc.b.Convert(want, v)
			}
		}
		return v
	}
	v := fc.b.Load(p.ptr)
	if t != nil {
		if want := fc.it(t); v.Type() != want && want.ScalarOf() != nil && v.Type().ScalarOf() != nil &&
			(want.ScalarOf().Kind == ir.KBool) != (v.Type().ScalarOf().Kind == ir.KBool) && (want.Kind == ir.KBool || want.Kind == ir.KVector) {
			return fc.b.Convert(want, v)
		}
	}
	return v
}

func (fc *fn) swizzleOf(v ir.Value, sw []int) ir.Value {
	if v.Type().Kind != ir.KVector { // a one-component vector is a scalar
		if len(sw) == 1 {
			return v
		}
		parts := make([]ir.Value, len(sw))
		for i := range parts {
			parts[i] = v
		}
		return fc.b.Construct(fc.m().Types.Vector(v.Type(), len(sw)), parts...)
	}
	if len(sw) == 1 {
		return fc.b.Extract(v, int64(sw[0]))
	}
	idx := make([]int64, len(sw))
	for i, s := range sw {
		idx[i] = int64(s)
	}
	return fc.b.Shuffle(v, v, idx...)
}

func (fc *fn) storePlace(p place, v ir.Value) {
	switch {
	case p.bit != nil:
		fc.b.Store(p.ptr, fc.bitWrite(fc.b.Load(p.ptr), v, p.bit))
	case p.img != nil:
		v = fc.fitTo(v, fc.m().Types.Vector(p.img.Type().Elem.Elem, 4))
		fc.b.Inst(ir.OpTexStore, 0, nil, nil, p.img, p.coord, v)
	case p.sw != nil && p.mcols > 0:
		for i, s := range p.sw {
			el := v
			if len(p.sw) > 1 {
				el = fc.b.Extract(v, int64(i))
			}
			fc.b.Store(fc.b.Chain(p.ptr, fc.m().Int(int32(s/p.mcols)), fc.m().Int(int32(s%p.mcols))), el)
		}
	case p.sw != nil:
		cur := fc.b.Load(p.ptr)
		if len(p.sw) == 1 {
			cur = fc.b.Insert(cur, v, int64(p.sw[0]))
		} else {
			for i, s := range p.sw {
				cur = fc.b.Insert(cur, fc.b.Extract(v, int64(i)), int64(s))
			}
		}
		fc.b.Store(p.ptr, cur)
	default:
		if pt := p.ptr.Type(); pt.Kind == ir.KPointer && v != nil && v.Type() != nil && !samePlain(pt.Elem, v.Type()) &&
			(v.Type().Kind == ir.KStruct || v.Type().Kind == ir.KArray) {
			tmp := fc.alloca(v.Type(), "agg")
			fc.b.Store(tmp, v)
			fc.copyAgg(p.ptr, tmp)
			return
		}
		if pt := p.ptr.Type(); pt.Kind == ir.KPointer && v != nil && v.Type() != nil && v.Type() != pt.Elem && pt.Elem.ScalarOf() != nil &&
			v.Type().ScalarOf() != nil && (pt.Elem.ScalarOf().Kind == ir.KBool) != (v.Type().ScalarOf().Kind == ir.KBool) {
			v = fc.b.Convert(pt.Elem, v)
		}
		fc.b.Store(p.ptr, v)
	}
}

// extractExpr reads a member or element of a value that is not a place.
func (fc *fn) extractExpr(e syntax.Expr) ir.Value {
	switch x := e.(type) {
	case *syntax.MemberExpr:
		base := fc.expr(x.X)
		if sw, ok := fc.body.Swizzles[x]; ok {
			if mt, ok := fc.tt(x.X).(*layout.MatrixType); ok && !isDegenerateMatrix(mt) {
				return fc.matSwizzleOf(base, sw, mt.Cols)
			}
			return fc.swizzleOf(base, sw)
		}
		if v, ok := fc.body.Refs[x].(*sema.Var); ok && v.Kind == sema.VarField {
			return fc.fieldValue(base, v)
		}
	case *syntax.IndexExpr:
		if _, isStruct := fc.tt(x.X).(*layout.Struct); isStruct {
			return fc.operatorCall(x, x.X, "operator[]", []syntax.Expr{x.Index})
		}
		if _, isCoop := fc.tt(x.X).(*layout.CooperativeMatrixType); isCoop {
			if p, ok := fc.indexPlace(x); ok {
				return fc.b.Load(p.ptr)
			}
		}
		base := fc.expr(x.X)
		if bt := fc.tt(x.X); isDegenerateMatrix(bt) && bt.(*layout.MatrixType).Rows == 1 || base.Type().Kind != ir.KVector && base.Type().Kind != ir.KArray && base.Type().Kind != ir.KMatrix {
			return base // the row of a one-row matrix, or the only component of a one-component vector
		}
		if c := fc.body.Consts[x.Index]; c != nil {
			return fc.b.Extract(base, intOf(c))
		}
		idx := fc.indexValue(x.Index)
		switch base.Type().Kind {
		case ir.KVector:
			return fc.b.Inst(ir.OpExtractDyn, 0, nil, nil, base, idx)
		}
		// Arrays and matrices by value with a dynamic index go through a temporary.
		tmp := fc.alloca(base.Type(), "tmp")
		fc.b.Store(tmp, base)
		return fc.b.Load(fc.b.Chain(tmp, idx))
	}
	fc.fail(e, "unsupported member access")
	return nil
}

// ---- conversions ----

func (fc *fn) convScalar(v ir.Value, to *ir.Type) ir.Value {
	if v.Type() == to {
		return v
	}
	return fc.b.Convert(to, v)
}

// conv converts v from HLSL type from to type to (scalar, vector and matrix shapes).
func (fc *fn) conv(v ir.Value, from, to layout.Type) ir.Value {
	prev := fc.b.Relaxed
	fc.b.Relaxed = isMin16Type(to)
	r := fc.conv0(v, from, to)
	fc.b.Relaxed = prev
	return r
}

func (fc *fn) conv0(v ir.Value, from, to layout.Type) ir.Value {
	if from == nil || to == nil || v == nil {
		return v
	}
	from, to = degenerate(from), degenerate(to)
	ft, tt := fc.it(from), fc.it(to)
	if ft == tt {
		return v
	}
	if ft.Kind == ir.KStruct && tt.Kind == ir.KStruct {
		return fc.upValue(v, tt)
	}
	ts := fc.m().Types
	kf, _, nf, okf := scalarShape(from)
	kt, et, nt, okt := scalarShape(to)
	if !okf || !okt {
		return v
	}
	elemTo := fc.it(et)
	elemOf := func(t *ir.Type) *ir.Type { return t.ScalarOf() }
	switch kt {
	case 1:
		switch kf {
		case 1:
			return fc.convScalar(v, elemTo)
		case 2:
			return fc.convScalar(fc.b.Extract(v, 0), elemTo)
		default:
			return fc.convScalar(fc.b.Extract(fc.b.Extract(v, 0), 0), elemTo)
		}
	case 2:
		switch kf {
		case 1:
			return fc.b.Construct(tt, fc.convScalar(v, elemTo))
		case 2:
			if elemOf(ft) != elemTo {
				v = fc.b.Convert(ts.Vector(elemTo, nf), v)
			}
			if nt < nf {
				idx := make([]int64, nt)
				for i := range idx {
					idx[i] = int64(i)
				}
				v = fc.b.Shuffle(v, v, idx...)
			}
			return v
		default:
			// a matrix used as a vector: flatten
			return fc.convFlatten(v, from, to)
		}
	case 3:
		mt := to.(*layout.MatrixType)
		rowT := ts.Vector(elemTo, mt.Cols)
		rows := make([]ir.Value, mt.Rows)
		switch kf {
		case 1:
			s := fc.b.Construct(rowT, fc.convScalar(v, elemTo))
			for i := range rows {
				rows[i] = s
			}
		case 3:
			fm := from.(*layout.MatrixType)
			for i := range rows {
				r := fc.b.Extract(v, int64(i))
				rows[i] = fc.conv(r, layout.Vector(fm.Elem, fm.Cols), layout.Vector(mt.Elem, mt.Cols))
			}
		default:
			return fc.convFlatten(v, from, to)
		}
		_ = nt
		return fc.b.Construct(tt, rows...)
	}
	return v
}

// scalars splits a scalar, vector or matrix value into its scalar components.
func (fc *fn) scalars(v ir.Value) []ir.Value {
	t := v.Type()
	switch t.Kind {
	case ir.KVector:
		out := make([]ir.Value, t.N)
		for i := range out {
			out[i] = fc.b.Extract(v, int64(i))
		}
		return out
	case ir.KMatrix:
		var out []ir.Value
		for r := 0; r < t.Rows; r++ {
			row := fc.b.Extract(v, int64(r))
			for c := 0; c < t.Cols; c++ {
				out = append(out, fc.b.Extract(row, int64(c)))
			}
		}
		return out
	case ir.KArray:
		var out []ir.Value
		for i := 0; i < t.N; i++ {
			out = append(out, fc.scalars(fc.b.Extract(v, int64(i)))...)
		}
		return out
	}
	return []ir.Value{v}
}

func (fc *fn) convFlatten(v ir.Value, from, to layout.Type) ir.Value {
	_, et, _, _ := scalarShape(to)
	return fc.build(to, fc.scalars(v), fc.it(et))
}

// build makes a vector, matrix or scalar of HLSL type t from scalar components (converted to elem).
func (fc *fn) build(t layout.Type, sc []ir.Value, elem *ir.Type) ir.Value {
	ts := fc.m().Types
	for i, s := range sc {
		sc[i] = fc.convScalar(s, elem)
	}
	switch x := degenerate(t).(type) {
	case *layout.VectorType:
		return fc.b.Construct(ts.Vector(elem, x.Count), sc[:x.Count]...)
	case *layout.MatrixType:
		rows := make([]ir.Value, x.Rows)
		for r := range rows {
			rows[r] = fc.b.Construct(ts.Vector(elem, x.Cols), sc[r*x.Cols:(r+1)*x.Cols]...)
		}
		return fc.b.Construct(fc.l.matrixIR(elem, x.Rows, x.Cols), rows...)
	}
	return sc[0]
}

// ---- operators ----

var arithOps = map[string]ir.Op{"+": ir.OpAdd, "-": ir.OpSub, "*": ir.OpMul, "/": ir.OpDiv, "%": ir.OpRem,
	"&": ir.OpAnd, "|": ir.OpOr, "^": ir.OpXor, "<<": ir.OpShl, ">>": ir.OpShr}
var cmpOps = map[string]ir.Op{"==": ir.OpEq, "!=": ir.OpNe, "<": ir.OpLt, "<=": ir.OpLe, ">": ir.OpGt, ">=": ir.OpGe}

// arith applies a component-wise operation, row by row for matrices (which SPIR-V cannot add directly).
func (fc *fn) arith(op ir.Op, a, b ir.Value) ir.Value {
	t := a.Type()
	if t.Kind == ir.KMatrix || t.Kind == ir.KArray { // an integer matrix is an array of rows
		n := t.Rows
		if t.Kind == ir.KArray {
			n = t.N
		}
		rows := make([]ir.Value, n)
		for i := range rows {
			rows[i] = fc.b.Bin(op, fc.b.Extract(a, int64(i)), fc.b.Extract(b, int64(i)))
		}
		return fc.b.Construct(t, rows...)
	}
	if (op == ir.OpShl || op == ir.OpShr) && b.Type().ScalarOf() != nil && b.Type().ScalarOf().Kind == ir.KInt {
		// HLSL uses only the low bits of a shift count (5 for 32-bit, 6 for 64-bit values); SPIR-V leaves larger counts undefined.
		w := a.Type().ScalarOf().Width
		var mask ir.Value = fc.l.scalarConst(b.Type().ScalarOf(), int64(w-1), 0)
		if b.Type().Kind == ir.KVector {
			els := make([]*ir.Const, b.Type().N)
			for i := range els {
				els[i] = mask.(*ir.Const)
			}
			mask = fc.m().Composite(b.Type(), els...)
		}
		b = fc.b.Bin(ir.OpAnd, b, mask)
	}
	return fc.b.Bin(op, a, b)
}

func (fc *fn) binary(x *syntax.BinaryExpr) ir.Value {
	if x.Op == "&&" || x.Op == "||" {
		return fc.logical(x)
	}
	if st, ok := fc.tt(x.L).(*layout.Struct); ok && st != nil {
		return fc.userOperator(x)
	}
	if op, ok := cmpOps[x.Op]; ok {
		lt, rt := fc.tt(x.L), fc.tt(x.R)
		if _, ok := lt.(*layout.MatrixType); ok && !isDegenerateMatrix(lt) && (op == ir.OpEq || op == ir.OpNe) {
			fc.l.refuse(fc.b.Pos, "comparing whole matrices with == or != is not supported; compare the rows or elements, or use all()/any() on a vector comparison")
			return nil
		}
		ct := fc.commonType(lt, rt)
		l, r := fc.rvAs(x.L, ct), fc.rvAs(x.R, ct)
		return fc.b.Bin(op, l, r)
	}
	op, ok := arithOps[x.Op]
	if !ok {
		fc.fail(x, "unsupported operator '%s'", x.Op)
		return nil
	}
	rt := fc.tt(x)
	l, r := fc.rvAs(x.L, rt), fc.rvAs(x.R, rt)
	if x.Op == "<<" || x.Op == ">>" {
		r = fc.rvAs(x.R, rt)
	}
	return fc.arith(op, l, r)
}

// commonType is the type two operands are compared or combined in.
func (fc *fn) commonType(a, b layout.Type) layout.Type {
	ka, ea, na, oka := scalarShape(a)
	kb, eb, nb, okb := scalarShape(b)
	if !oka || !okb {
		return a
	}
	rank := func(e *layout.ScalarType) int {
		switch e.ScalarKind() {
		case layout.Double:
			return 9
		case layout.Float, layout.LiteralFloat:
			return 8
		case layout.Half, layout.Min16Float, layout.Min10Float:
			return 7
		case layout.UInt64:
			return 6
		case layout.Int64:
			return 5
		case layout.UInt, layout.Min16UInt, layout.UInt16:
			return 4
		case layout.Int, layout.LiteralInt, layout.Min16Int, layout.Int16:
			return 3
		}
		return 1
	}
	e := ea
	if rank(eb) > rank(ea) {
		e = eb
	}
	if e.ScalarKind() == layout.LiteralFloat {
		e = layout.Scalar(layout.Float)
	}
	if e.ScalarKind() == layout.LiteralInt {
		e = layout.Scalar(layout.Int)
	}
	k := ka
	if kb > k || kb == k && nb > na {
		k = kb
		a = b
	}
	switch x := a.(type) {
	case *layout.VectorType:
		return layout.Vector(e, x.Count)
	case *layout.MatrixType:
		return layout.Matrix(e, x.Rows, x.Cols)
	}
	_ = k
	return e
}

func (fc *fn) logical(x *syntax.BinaryExpr) ir.Value {
	rt := fc.tt(x)
	if _, ok := rt.(*layout.ScalarType); !ok {
		l, r := fc.rvAs(x.L, rt), fc.rvAs(x.R, rt)
		op := ir.OpAnd
		if x.Op == "||" {
			op = ir.OpOr
		}
		return fc.b.Bin(op, l, r)
	}
	boolT := fc.m().Types.Bool
	res := fc.alloca(boolT, "sc")
	l := fc.rvAs(x.L, rt)
	fc.b.Store(res, l)
	rhs, merge := fc.newBlock("rhs"), fc.newBlock("endsc")
	fc.b.Selection(merge, ir.HintNone)
	if x.Op == "&&" {
		fc.b.CondBr(l, rhs, merge)
	} else {
		fc.b.CondBr(l, merge, rhs)
	}
	fc.b.SetBlock(rhs)
	fc.b.Store(res, fc.rvAs(x.R, rt))
	fc.b.Br(merge)
	fc.b.SetBlock(merge)
	return fc.b.Load(res)
}

func (fc *fn) cond(x *syntax.CondExpr) ir.Value {
	rt := fc.tt(x)
	ct := fc.tt(x.Cond)
	if _, scalar := ct.(*layout.ScalarType); !scalar {
		c := fc.rvAs(x.Cond, layout.Vector(layout.Scalar(layout.Bool), vecN(ct)))
		return fc.b.Select(c, fc.rvAs(x.Then, rt), fc.rvAs(x.Else, rt))
	}
	c := fc.rvAs(x.Cond, layout.Scalar(layout.Bool))
	t := fc.it(rt)
	tmp := fc.alloca(t, "cond")
	a, bb, merge := fc.newBlock("then"), fc.newBlock("else"), fc.newBlock("endcond")
	fc.b.Selection(merge, ir.HintNone)
	fc.b.CondBr(c, a, bb)
	fc.b.SetBlock(a)
	fc.b.Store(tmp, fc.rvAs(x.Then, rt))
	fc.b.Br(merge)
	fc.b.SetBlock(bb)
	fc.b.Store(tmp, fc.rvAs(x.Else, rt))
	fc.b.Br(merge)
	fc.b.SetBlock(merge)
	return fc.b.Load(tmp)
}

func vecN(t layout.Type) int {
	if v, ok := t.(*layout.VectorType); ok {
		return v.Count
	}
	return 1
}

func (fc *fn) unary(x *syntax.UnaryExpr) ir.Value {
	switch x.Op {
	case "pre++", "pre--", "post++", "post--":
		p, ok := fc.place(x.X)
		if !ok {
			fc.fail(x, "'%s' needs a variable", x.Op)
			return nil
		}
		t := fc.tt(x.X)
		old := fc.loadPlace(p, t)
		one := fc.splatOne(old.Type())
		op := ir.OpAdd
		if x.Op[len(x.Op)-1] == '-' {
			op = ir.OpSub
		}
		nv := fc.b.Bin(op, old, one)
		fc.storePlace(p, nv)
		if x.Op[0] == 'p' && x.Op[1] == 'r' {
			return nv
		}
		return old
	case "+":
		return fc.rv(x.X)
	case "-":
		return fc.b.Un(ir.OpNeg, fc.rvAs(x.X, fc.tt(x)))
	case "!":
		rt := fc.tt(x)
		v := fc.rvAs(x.X, rt)
		return fc.b.Un(ir.OpNot, v)
	case "~":
		return fc.b.Un(ir.OpNot, fc.rvAs(x.X, fc.tt(x)))
	}
	fc.fail(x, "unsupported operator '%s'", x.Op)
	return nil
}

func (fc *fn) splatOne(t *ir.Type) ir.Value {
	s := t.ScalarOf()
	one := fc.l.scalarConst(s, 1, 1)
	if t.Kind == ir.KVector {
		els := make([]*ir.Const, t.N)
		for i := range els {
			els[i] = one
		}
		return fc.m().Composite(t, els...)
	}
	return one
}

func (fc *fn) assign(x *syntax.AssignExpr) ir.Value {
	if _, ok := fc.tt(x.Target).(*layout.Struct); ok && x.Op != "=" {
		fc.fail(x, "compound assignment on a struct")
		return nil
	}
	tt := fc.tt(x.Target)
	if x.Op == "=" && fc.l.handleParamType(tt) != nil {
		// A resource or sampler variable is a name for a binding: assignment rebinds it for the code that follows.
		if ne, ok := x.Target.(*syntax.NameExpr); ok {
			if v, ok := fc.body.Refs[ne].(*sema.Var); ok && (v.Kind == sema.VarLocal || v.Kind == sema.VarParam) {
				if _, tracked := fc.nestOf[v]; !tracked && fc.nest > 0 || tracked && fc.rigid > fc.rigidOf[v] {
					fc.l.refuse(fc.b.Pos, "a resource variable can be rebound in an if, but not inside a loop or switch, or for a parameter inside any branch; the binding must be known at compile time")
					return nil
				}
				fc.bindHandle(v, x.Value)
				return nil
			}
		}
		fc.l.refuse(fc.b.Pos, "a resource can only be assigned to a local variable or parameter that names it")
		return nil
	}
	if x.Op == "=" {
		var v ir.Value
		if ne, ok := x.Target.(*syntax.NameExpr); ok {
			if tv, ok := fc.body.Refs[ne].(*sema.Var); ok && tv.Mods&syntax.ModPrecise != 0 {
				was := fc.b.Precise
				fc.b.Precise = true
				defer func() { fc.b.Precise = was }()
			}
		}
		if _, isList := x.Value.(*syntax.InitListExpr); isList {
			v = fc.initValue(x.Value, tt)
		} else {
			v = fc.rvAs(x.Value, tt)
		}
		if p, ok := fc.place(x.Target); ok {
			fc.storePlace(p, v)
			return v
		}
		fc.fail(x, "this expression cannot be assigned to")
		return nil
	}
	p, ok := fc.place(x.Target)
	if !ok {
		fc.fail(x, "this expression cannot be assigned to")
		return nil
	}
	op, ok := arithOps[x.Op[:len(x.Op)-1]]
	if !ok {
		fc.fail(x, "unsupported operator '%s'", x.Op)
		return nil
	}
	old := fc.loadPlace(p, tt)
	// the operation happens in the target's type, except an operand of wider type promotes it
	ct := fc.commonType(tt, fc.tt(x.Value))
	if x.Op == "<<=" || x.Op == ">>=" {
		ct = tt
	}
	l := fc.conv(old, tt, ct)
	r := fc.rvAs(x.Value, ct)
	nv := fc.conv(fc.arith(op, l, r), ct, tt)
	fc.storePlace(p, nv)
	return nv
}

func (fc *fn) stmtExpr(e syntax.Expr) {
	if e == nil {
		return
	}
	fc.expr(e)
}

func (fc *fn) userOperator(x *syntax.BinaryExpr) ir.Value {
	return fc.operatorCall(x, x.L, "operator"+x.Op, []syntax.Expr{x.R})
}

// matSwizzleOf picks matrix elements (flat row*cols+col indices) into a scalar or vector.
func (fc *fn) matSwizzleOf(m ir.Value, sw []int, cols int) ir.Value {
	el := func(s int) ir.Value { return fc.b.Extract(fc.b.Extract(m, int64(s/cols)), int64(s%cols)) }
	if len(sw) == 1 {
		return el(sw[0])
	}
	parts := make([]ir.Value, len(sw))
	for i, s := range sw {
		parts[i] = el(s)
	}
	return fc.b.Construct(fc.m().Types.Vector(parts[0].Type(), len(sw)), parts...)
}

// wrapMin16 applies DXC's rule that an integer constant converted to min16int or min16uint keeps its low 16
// bits (sign-extended for min16int), although the values are computed in 32 bits.
func wrapMin16(t layout.Type, c *sema.ConstValue) *sema.ConstValue {
	if c.Kind != layout.Int {
		return c
	}
	_, e, _, ok := scalarShape(t)
	if !ok || e == nil {
		return c
	}
	var v int64
	switch e.ScalarKind() {
	case layout.Min16Int:
		v = int64(int16(c.Int))
	case layout.Min16UInt:
		v = int64(uint16(c.Int))
	default:
		return c
	}
	w := *c
	w.Int = v
	return &w
}

// isMin16Type reports whether t is a scalar or vector of a minimum-precision type. DXC marks the values of
// such types RelaxedPrecision when they are computed in 32 bits; with 16-bit types enabled the IR type is
// 16 bits wide and the builder leaves the mark off.
func isMin16Type(t layout.Type) bool {
	k, e, _, ok := scalarShape(t)
	if !ok || e == nil || k == 3 {
		return false
	}
	switch e.ScalarKind() {
	case layout.Min16Float, layout.Min16Int, layout.Min16UInt, layout.Min10Float:
		return true
	}
	return false
}
