package lower

import (
	"strings"

	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

func (fc *fn) call(x *syntax.CallExpr) ir.Value {
	c := fc.body.Calls[x]
	if c == nil {
		if ne, ok := x.Callee.(*syntax.NameExpr); ok {
			if _, isVar := fc.body.Refs[ne].(*sema.Var); isVar {
				return fc.operatorCall(x, ne, "operator()", x.Args)
			}
		}
		fc.fail(x, "unresolved call")
		return nil
	}
	switch {
	case c.Func != nil:
		return fc.userCall(x, c)
	case c.Constructor:
		return fc.construct(c.Ret, x.Args)
	}
	return fc.intrinsic(x, c)
}

func (fc *fn) userCall(x *syntax.CallExpr, c *sema.Callee) ir.Value {
	f := fc.l.funcFor(c.Func)
	var args []ir.Value
	var copyBacks []func()
	if c.Func.Owner != nil && !c.Func.Static {
		switch {
		case c.Receiver != nil:
			var rp ir.Value
			if p, ok := fc.place(c.Receiver); ok {
				rp = p.ptr
			} else {
				v := fc.expr(c.Receiver)
				tmp := fc.alloca(v.Type(), "recv")
				fc.b.Store(tmp, v)
				rp = tmp
			}
			if len(f.Params) > 0 && f.Params[0].Type().Kind == ir.KPointer {
				np, back := fc.ptrFor(rp, f.Params[0].Type().Elem)
				rp = np
				copyBacks = append(copyBacks, back)
			}
			args = append(args, rp)
		case fc.this != nil:
			this := fc.this
			if len(f.Params) > 0 && f.Params[0].Type().Kind == ir.KPointer {
				this = fc.upPtr(this, f.Params[0].Type().Elem)
			}
			args = append(args, this)
		}
	}
	type back struct {
		p   place
		tmp ir.Value
		t   layout.Type
		to  layout.Type
	}
	var backs []back
	for i, p := range c.Func.Params {
		if i >= len(x.Args) {
			if p.Init != nil {
				// A default argument is checked with the declarations, not in the caller's body.
				callerBody := fc.body
				fc.body = fc.l.info.Init
				args = append(args, fc.rvAs(p.Init, p.Type))
				fc.body = callerBody
				continue
			}
			args = append(args, fc.undef(p.Type))
			continue
		}
		a := x.Args[i]
		if fc.l.handleParamType(p.Type) != nil {
			args = append(args, fc.handle(a))
			continue
		}
		if p.Mods&syntax.ModOut != 0 {
			pl, ok := fc.place(a)
			if ok && pl.sw == nil && pl.img == nil && fc.it(fc.tt(a)) == fc.it(p.Type) {
				args = append(args, pl.ptr)
				continue
			}
			// copy-in copy-out through a temporary
			tmp := fc.alloca(fc.it(p.Type), "out")
			if p.Mods&syntax.ModIn != 0 {
				fc.b.Store(tmp, fc.rvAs(a, p.Type))
			}
			args = append(args, tmp)
			if ok {
				backs = append(backs, back{pl, tmp, p.Type, fc.tt(a)})
			}
			continue
		}
		av := fc.rvAs(a, p.Type)
		if fp := fc.it(p.Type); av != nil && av.Type() != fp {
			av = fc.valueAs(av, fp)
		}
		args = append(args, av)
	}
	r := fc.b.Call(f, args...)
	for _, cb := range copyBacks {
		cb()
	}
	for _, bk := range backs {
		fc.storePlace(bk.p, fc.conv(fc.b.Load(bk.tmp), bk.t, bk.to))
	}
	if f.Ret.Kind == ir.KVoid {
		return nil
	}
	return r
}

func (fc *fn) castOrConstruct(x syntax.Expr, inner syntax.Expr) ir.Value {
	t := fc.tt(x)
	if st, isStruct := t.(*layout.Struct); isStruct {
		if k, _, _, ok := scalarShape(fc.tt(inner)); ok && k == 1 {
			return fc.broadcastStruct(st, inner)
		}
		return fc.rv(inner)
	}
	if fc.l.handleParamType(t) != nil {
		// (Texture2D<float4>)ResourceDescriptorHeap[i]: the cast names the element type.
		if ie, ok := inner.(*syntax.IndexExpr); ok && fc.body.Conv[ie] == nil {
			if _, isHeap := fc.tt(ie.X).(*layout.DescriptorHeapType); isHeap {
				fc.body.Conv[ie] = t
			}
		}
		return fc.handle(inner)
	}
	return fc.rvAs(inner, t)
}

// maxBroadcastElems bounds the elements a scalar-to-struct cast spells out one by one.
const maxBroadcastElems = 4096

// broadcastStruct lowers (S)scalar: HLSL converts the scalar to every member in turn. A constant zero is
// the null value of S, which every backend writes as a zero initializer.
func (fc *fn) broadcastStruct(st *layout.Struct, inner syntax.Expr) ir.Value {
	if c := fc.body.Consts[inner]; c != nil && !c.Spec && intOf(c) == 0 && floatOf(c) == 0 {
		return fc.l.zero(fc.it(st))
	}
	budget := maxBroadcastElems
	v := fc.rv(inner)
	return fc.fillFrom(st, v, fc.tt(inner), &budget)
}

// fillFrom converts the scalar v to every member of t.
func (fc *fn) fillFrom(t layout.Type, v ir.Value, from layout.Type, budget *int) ir.Value {
	if *budget--; *budget < 0 {
		fc.l.fail(coreSpan{}, "a scalar cast to a type with more than %d members is not supported; build the value with an initializer list", maxBroadcastElems)
		return fc.undef(t)
	}
	switch x := t.(type) {
	case *layout.Struct:
		parts := fc.structParts(x, func(i int) ir.Value { return fc.fillFrom(x.Fields[i].Type, v, from, budget) })
		return fc.b.Construct(fc.it(t), parts...)
	case *layout.ArrayType:
		parts := make([]ir.Value, x.Length)
		for i := range parts {
			parts[i] = fc.fillFrom(x.Elem, v, from, budget)
		}
		return fc.b.Construct(fc.it(t), parts...)
	}
	return fc.conv(v, from, t)
}

// construct builds t from constructor arguments: scalars are flattened and converted to the element type.
func (fc *fn) construct(t layout.Type, args []syntax.Expr) ir.Value {
	switch x := t.(type) {
	case *layout.ScalarType:
		if len(args) == 0 {
			return fc.l.zero(fc.it(t))
		}
		return fc.rvAs(args[0], t)
	case *layout.VectorType, *layout.MatrixType:
		k, e, n, _ := scalarShape(t)
		_ = k
		if len(args) == 1 {
			if _, _, _, ok := scalarShape(fc.tt(args[0])); ok {
				if ak, _, _, _ := scalarShape(fc.tt(args[0])); ak == 1 {
					return fc.rvAs(args[0], t)
				}
			}
		}
		var sc []ir.Value
		for _, a := range args {
			sc = append(sc, fc.scalars(fc.rv(a))...)
		}
		if len(sc) < n {
			fc.fail(args0(args, x), "constructor has too few components")
			return fc.undef(t)
		}
		return fc.build(t, sc, fc.it(e))
	case *layout.Struct:
		ms := fc.it(t)
		vals := make([]ir.Value, len(x.Fields))
		for i, a := range args {
			if i < len(x.Fields) {
				vals[i] = fc.rvAs(a, x.Fields[i].Type)
			}
		}
		parts := fc.structParts(x, func(i int) ir.Value {
			if vals[i] == nil {
				return fc.l.zero(fc.it(x.Fields[i].Type))
			}
			return vals[i]
		})
		return fc.b.Construct(ms, parts...)
	case *layout.ArrayType:
		var parts []ir.Value
		for _, a := range args {
			parts = append(parts, fc.rvAs(a, x.Elem))
		}
		return fc.b.Construct(fc.it(t), parts...)
	}
	fc.l.fail(coreSpan{}, "unsupported constructor type %s", t.String())
	return nil
}

func args0(args []syntax.Expr, _ any) syntax.Node {
	if len(args) > 0 {
		return args[0]
	}
	return nodeNone{}
}

type nodeNone struct{}

func (nodeNone) Span() coreSpan { return coreSpan{} }

// initValue evaluates an initializer (an expression or a brace list) as a value of type t.
func (fc *fn) initValue(e syntax.Expr, t layout.Type) ir.Value {
	il, ok := e.(*syntax.InitListExpr)
	if !ok {
		return fc.rvAs(e, t)
	}
	switch x := t.(type) {
	case *layout.Struct:
		parts := fc.structParts(x, func(i int) ir.Value {
			if i < len(il.Elems) {
				return fc.initValue(il.Elems[i], x.Fields[i].Type)
			}
			return fc.l.zero(fc.it(x.Fields[i].Type))
		})
		return fc.b.Construct(fc.it(t), parts...)
	case *layout.ArrayType:
		parts := make([]ir.Value, x.Length)
		for i := range parts {
			if i < len(il.Elems) {
				parts[i] = fc.initValue(il.Elems[i], x.Elem)
			} else {
				parts[i] = fc.l.zero(fc.it(x.Elem))
			}
		}
		return fc.b.Construct(fc.it(t), parts...)
	}
	_, el, n, _ := scalarShape(t)
	if el == nil {
		fc.fail(e, "unsupported initializer")
		return fc.undef(t)
	}
	var sc []ir.Value
	for _, a := range il.Elems {
		sc = append(sc, fc.scalars(fc.rv(a))...)
	}
	for len(sc) < n {
		sc = append(sc, fc.l.zero(fc.it(el)))
	}
	return fc.build(t, sc, fc.it(el))
}

var simpleIntr = map[string]ir.Intrinsic{
	"abs": ir.IntrAbs, "sign": ir.IntrSign, "floor": ir.IntrFloor, "ceil": ir.IntrCeil, "round": ir.IntrRound,
	"trunc": ir.IntrTrunc, "frac": ir.IntrFract, "sqrt": ir.IntrSqrt, "rsqrt": ir.IntrRsqrt, "exp": ir.IntrExp,
	"exp2": ir.IntrExp2, "log": ir.IntrLog, "log2": ir.IntrLog2, "pow": ir.IntrPow, "sin": ir.IntrSin, "cos": ir.IntrCos,
	"tan": ir.IntrTan, "asin": ir.IntrAsin, "acos": ir.IntrAcos, "atan": ir.IntrAtan, "atan2": ir.IntrAtan2,
	"sinh": ir.IntrSinh, "cosh": ir.IntrCosh, "tanh": ir.IntrTanh, "min": ir.IntrMin, "max": ir.IntrMax,
	"clamp": ir.IntrClamp, "lerp": ir.IntrLerp, "step": ir.IntrStep, "smoothstep": ir.IntrSmoothstep,
	"length": ir.IntrLength, "distance": ir.IntrDistance, "cross": ir.IntrCross, "normalize": ir.IntrNormalize,
	"reflect": ir.IntrReflect, "refract": ir.IntrRefract, "faceforward": ir.IntrFaceForward,
	"determinant": ir.IntrDeterminant, "radians": ir.IntrRadians, "degrees": ir.IntrDegrees,
	"isnan": ir.IntrIsNan, "isinf": ir.IntrIsInf, "countbits": ir.IntrCountBits, "reversebits": ir.IntrReverseBits,
	"firstbitlow": ir.IntrFirstBitLow, "firstbithigh": ir.IntrFirstBitHigh,
}

var derivs = map[string]ir.Deriv{"ddx": ir.DerivDdx, "ddy": ir.DerivDdy, "ddx_coarse": ir.DerivDdxCoarse,
	"ddy_coarse": ir.DerivDdyCoarse, "ddx_fine": ir.DerivDdxFine, "ddy_fine": ir.DerivDdyFine, "fwidth": ir.DerivFwidth}

func (fc *fn) intrinsic(x *syntax.CallExpr, c *sema.Callee) ir.Value {
	name := c.Intrinsic
	if strings.Contains(name, ".") {
		return fc.method(x, c)
	}
	ret := c.Ret
	if ik, ok := simpleIntr[name]; ok {
		return fc.simpleMath(x, ik, ret)
	}
	if d, ok := derivs[name]; ok {
		return fc.b.Deriv(d, fc.rvAs(x.Args[0], fc.tt(x.Args[0])))
	}
	switch name {
	case "saturate":
		t := fc.tt(x.Args[0])
		v := fc.rvAs(x.Args[0], t)
		return fc.b.Intrinsic(ir.IntrClamp, v, fc.splat(v.Type(), 0), fc.splat(v.Type(), 1))
	case "rcp":
		v := fc.rvAs(x.Args[0], ret)
		return fc.b.Bin(ir.OpDiv, fc.splat(v.Type(), 1), v)
	case "mad":
		a, b, cc := fc.rvAs(x.Args[0], ret), fc.rvAs(x.Args[1], ret), fc.rvAs(x.Args[2], ret)
		return fc.b.Bin(ir.OpAdd, fc.b.Bin(ir.OpMul, a, b), cc)
	case "fmod":
		return fc.b.Bin(ir.OpRem, fc.rvAs(x.Args[0], ret), fc.rvAs(x.Args[1], ret))
	case "dot":
		ct := fc.commonType(fc.tt(x.Args[0]), fc.tt(x.Args[1]))
		a, b := fc.rvAs(x.Args[0], ct), fc.rvAs(x.Args[1], ct)
		if a.Type().Kind != ir.KVector { // dot of two scalars is their product
			return fc.convResult(fc.b.Bin(ir.OpMul, a, b), ret)
		}
		if a.Type().IsFloat() {
			return fc.convResult(fc.b.Bin(ir.OpDot, a, b), ret)
		}
		return fc.convResult(fc.intDot(a, b), ret)
	case "mul":
		return fc.mul(x, ret)
	case "transpose":
		if v := fc.rv(x.Args[0]); v.Type().Kind == ir.KArray {
			return fc.intTranspose(v)
		}
		return fc.b.Un(ir.OpTranspose, fc.rv(x.Args[0]))
	case "all", "any":
		v := fc.rvAs(x.Args[0], layout.Vector(layout.Scalar(layout.Bool), vecN(fc.tt(x.Args[0]))))
		if v.Type().Kind != ir.KVector {
			return v
		}
		if name == "all" {
			return fc.b.Un(ir.OpAll, v)
		}
		return fc.b.Un(ir.OpAny, v)
	case "and", "or":
		a, b := fc.rvAs(x.Args[0], ret), fc.rvAs(x.Args[1], ret)
		if name == "and" {
			return fc.b.Bin(ir.OpAnd, a, b)
		}
		return fc.b.Bin(ir.OpOr, a, b)
	case "select":
		cond := fc.rvAs(x.Args[0], layout.Vector(layout.Scalar(layout.Bool), vecN(fc.tt(x.Args[0]))))
		return fc.b.Select(cond, fc.rvAs(x.Args[1], ret), fc.rvAs(x.Args[2], ret))
	case "asfloat", "asint", "asuint":
		if len(x.Args) == 3 {
			// asuint(double, out lowbits, out highbits)
			ts := fc.m().Types
			sc := fc.scalars(fc.rv(x.Args[0]))
			lo, hi := make([]ir.Value, len(sc)), make([]ir.Value, len(sc))
			for i, d := range sc {
				w := fc.b.Bitcast(ts.Vector(ts.U32, 2), fc.convScalar(d, ts.F64))
				lo[i], hi[i] = fc.b.Extract(w, 0), fc.b.Extract(w, 1)
			}
			ut := fc.uintShape(fc.tt(x.Args[0]))
			fc.storeOut(x.Args[1], fc.build(ut, lo, ts.U32), ut)
			fc.storeOut(x.Args[2], fc.build(ut, hi, ts.U32), ut)
			return nil
		}
		v := fc.rv(x.Args[0])
		rt := fc.it(ret)
		if v.Type() == rt {
			return v
		}
		if _, isMat := fc.tt(x.Args[0]).(*layout.MatrixType); isMat && !isDegenerateMatrix(fc.tt(x.Args[0])) {
			fc.l.refuse(fc.b.Pos, "%s of a whole matrix is not supported; reinterpret one row or element at a time", name)
			return nil
		}
		if v.Type().ScalarOf().Kind == ir.KFloat == (rt.ScalarOf().Kind == ir.KFloat) && v.Type().ScalarOf().Width == rt.ScalarOf().Width && v.Type().ScalarOf().Signed == rt.ScalarOf().Signed {
			return v
		}
		return fc.b.Bitcast(rt, v)
	case "clip":
		v := fc.rv(x.Args[0])
		neg := fc.b.Bin(ir.OpLt, v, fc.splat(v.Type(), 0))
		if v.Type().Kind == ir.KVector {
			neg = fc.b.Un(ir.OpAny, neg)
		}
		kill, merge := fc.newBlock("clip"), fc.newBlock("endclip")
		fc.b.Selection(merge, ir.HintNone)
		fc.b.CondBr(neg, kill, merge)
		fc.b.SetBlock(kill)
		fc.b.Kill()
		fc.b.SetBlock(merge)
		return nil
	case "GroupMemoryBarrier":
		fc.b.Barrier(ir.BarrierGroupMemory)
		return nil
	case "GroupMemoryBarrierWithGroupSync":
		fc.b.Barrier(ir.BarrierGroupSync | ir.BarrierGroupMemory)
		return nil
	case "DeviceMemoryBarrier", "AllMemoryBarrier":
		fc.b.Barrier(ir.BarrierDevice | ir.BarrierGroupMemory)
		return nil
	case "DeviceMemoryBarrierWithGroupSync", "AllMemoryBarrierWithGroupSync":
		fc.b.Barrier(ir.BarrierGroupSync | ir.BarrierDevice | ir.BarrierGroupMemory)
		return nil
	}
	if strings.HasPrefix(name, "Interlocked") {
		return fc.interlocked(x, name)
	}
	if v, ok := fc.extraIntrinsic(x, name, ret); ok {
		return v
	}
	fc.fail(x, "intrinsic '%s' is not lowered yet", name)
	return nil
}

// convResult converts a computed result to the declared return type.
func (fc *fn) convResult(v ir.Value, ret layout.Type) ir.Value {
	rt := fc.it(ret)
	if v.Type() == rt {
		return v
	}
	if v.Type().Kind == ir.KVoid {
		return v
	}
	return fc.b.Convert(rt, v)
}

func (fc *fn) splat(t *ir.Type, f float64) ir.Value {
	s := fc.l.scalarConst(t.ScalarOf(), int64(f), f)
	if t.Kind == ir.KVector {
		els := make([]*ir.Const, t.N)
		for i := range els {
			els[i] = s
		}
		return fc.m().Composite(t, els...)
	}
	return s
}

func (fc *fn) simpleMath(x *syntax.CallExpr, ik ir.Intrinsic, ret layout.Type) ir.Value {
	// every argument is brought to the common type of the arguments (scalars splat to vectors)
	ct := fc.tt(x.Args[0])
	for _, a := range x.Args[1:] {
		ct = fc.commonType(ct, fc.tt(a))
	}
	switch ik {
	case ir.IntrCountBits, ir.IntrReverseBits, ir.IntrFirstBitLow, ir.IntrFirstBitHigh, ir.IntrIsNan, ir.IntrIsInf,
		ir.IntrLength, ir.IntrDeterminant:
		ct = fc.tt(x.Args[0])
	}
	if ik == ir.IntrSmoothstep || ik == ir.IntrStep {
		// smoothstep(min, max, x) and step(y, x) take their shape from the last argument
		ct = fc.commonType(fc.tt(x.Args[len(x.Args)-1]), fc.tt(x.Args[0]))
	}
	// Integer operands of a floating-point function (pow(2, 3)) are converted first.
	if rt, ct0 := fc.it(ret), fc.it(ct); rt.IsFloat() && !ct0.IsFloat() && rt.Components() == ct0.Components() {
		ct = ret
	}
	// A double argument of a float-only intrinsic is narrowed to float, as the front end typed the call.
	if rt, ct0 := fc.it(ret), fc.it(ct); rt.IsFloat() && ct0.IsFloat() && rt.ScalarOf().Width == 32 && ct0.ScalarOf().Width == 64 &&
		rt.Components() == ct0.Components() {
		ct = ret
	}
	args := make([]ir.Value, len(x.Args))
	for i, a := range x.Args {
		at := ct
		if ik == ir.IntrLerp && i == 2 || ik == ir.IntrRefract && i == 2 {
			at = fc.commonType(ct, fc.tt(a))
			if i == 2 && ik == ir.IntrRefract {
				at = fc.tt(a)
			}
		}
		args[i] = fc.rvAs(a, at)
	}
	return fc.convResult(fc.b.Intrinsic(ik, args...), ret)
}

func (fc *fn) intDot(a, b ir.Value) ir.Value {
	p := fc.b.Bin(ir.OpMul, a, b)
	if a.Type().Kind != ir.KVector {
		return p
	}
	sc := fc.scalars(p)
	sum := sc[0]
	for _, s := range sc[1:] {
		sum = fc.b.Bin(ir.OpAdd, sum, s)
	}
	return sum
}

func (fc *fn) mul(x *syntax.CallExpr, ret layout.Type) ir.Value {
	lt, rt := fc.tt(x.Args[0]), fc.tt(x.Args[1])
	lk, _, _, _ := scalarShape(lt)
	rk, _, _, _ := scalarShape(rt)
	if lm, ok := lt.(*layout.MatrixType); ok {
		if rm, ok := rt.(*layout.MatrixType); ok && isDegenerateMatrix(lm) != isDegenerateMatrix(rm) {
			// SPIR-V has no one-row or one-column matrices, so the product of one with a real matrix has no direct form.
			fc.l.refuse(fc.b.Pos, "mul of a matrix with a one-row or one-column matrix is not supported; use a vector (float4 instead of float4x1 or float1x4)")
			return nil
		}
	}
	// promote both to the result element type, keeping their own shapes
	_, re, _, _ := scalarShape(ret)
	shapeAs := func(t layout.Type) layout.Type {
		switch y := t.(type) {
		case *layout.VectorType:
			return layout.Vector(re, y.Count)
		case *layout.MatrixType:
			return layout.Matrix(re, y.Rows, y.Cols)
		}
		return re
	}
	a, b := fc.rvAs(x.Args[0], shapeAs(lt)), fc.rvAs(x.Args[1], shapeAs(rt))
	switch {
	case lk == 1 || rk == 1:
		return fc.b.Bin(ir.OpMul, a, b)
	case lk == 2 && rk == 2:
		if a.Type().IsFloat() {
			return fc.b.Bin(ir.OpDot, a, b)
		}
		return fc.intDot(a, b)
	}
	if a.Type().Kind == ir.KArray || b.Type().Kind == ir.KArray {
		return fc.intMatMul(a, b)
	}
	return fc.b.Bin(ir.OpMatMul, a, b)
}

// An integer matrix is an array of row vectors, which SPIR-V's matrix instructions cannot multiply, so the
// products and the transpose are written out row by row.

// splatOf makes a vector of n copies of the scalar s.
func (fc *fn) splatOf(s ir.Value, n int) ir.Value {
	parts := make([]ir.Value, n)
	for i := range parts {
		parts[i] = s
	}
	return fc.b.Construct(fc.m().Types.Vector(s.Type(), n), parts...)
}

// intMatMul is mul for integer matrices and vectors: matrix times matrix, vector times matrix, matrix times vector.
func (fc *fn) intMatMul(a, b ir.Value) ir.Value {
	at, bt := a.Type(), b.Type()
	rowsOf := func(m ir.Value) []ir.Value {
		out := make([]ir.Value, m.Type().N)
		for i := range out {
			out[i] = fc.b.Extract(m, int64(i))
		}
		return out
	}
	// combine returns sum over k of coeff[k] * rows[k], a vector of the rows' width.
	combine := func(coeff []ir.Value, rows []ir.Value) ir.Value {
		var sum ir.Value
		for k, r := range rows {
			t := fc.b.Bin(ir.OpMul, fc.splatOf(coeff[k], r.Type().N), r)
			if sum == nil {
				sum = t
			} else {
				sum = fc.b.Bin(ir.OpAdd, sum, t)
			}
		}
		return sum
	}
	switch {
	case at.Kind == ir.KArray && bt.Kind == ir.KArray:
		brows := rowsOf(b)
		out := make([]ir.Value, at.N)
		for i, ar := range rowsOf(a) {
			out[i] = combine(fc.scalars(ar), brows)
		}
		return fc.b.Construct(fc.m().Types.Array(brows[0].Type(), len(out), 0), out...)
	case at.Kind == ir.KVector:
		return combine(fc.scalars(a), rowsOf(b))
	default: // matrix times vector
		rows := rowsOf(a)
		parts := make([]ir.Value, len(rows))
		for i, r := range rows {
			parts[i] = fc.intDot(r, b)
		}
		return fc.b.Construct(fc.m().Types.Vector(b.Type().Elem, len(parts)), parts...)
	}
}

// intTranspose is transpose for an integer matrix.
func (fc *fn) intTranspose(m ir.Value) ir.Value {
	t := m.Type()
	rows, cols := t.N, t.Elem.N
	sc := fc.scalars(m)
	out := make([]ir.Value, cols)
	for j := range out {
		col := make([]ir.Value, rows)
		for i := range col {
			col[i] = sc[i*cols+j]
		}
		out[j] = fc.b.Construct(fc.m().Types.Vector(t.Elem.Elem, rows), col...)
	}
	return fc.b.Construct(fc.m().Types.Array(out[0].Type(), cols, 0), out...)
}

func (fc *fn) interlocked(x *syntax.CallExpr, name string) ir.Value {
	op := strings.TrimPrefix(name, "Interlocked")
	dest, ok := fc.place(x.Args[0])
	if !ok {
		fc.fail(x, "'%s' needs a variable or buffer element", name)
		return nil
	}
	et := fc.tt(x.Args[0])
	val := func(i int) ir.Value { return fc.rvAs(x.Args[i], et) }
	var old ir.Value
	switch op {
	case "CompareExchange", "CompareStore":
		if dest.img != nil {
			old = fc.b.Inst(ir.OpTexAtomicCompEx, 0, nil, nil, dest.img, dest.coord, val(1), val(2))
		} else {
			old = fc.b.Inst(ir.OpAtomicCompEx, 0, nil, nil, dest.ptr, val(1), val(2))
		}
		if op == "CompareExchange" && len(x.Args) > 3 {
			if p, ok := fc.place(x.Args[3]); ok {
				fc.storePlace(p, fc.convScalar(old, fc.it(fc.tt(x.Args[3]))))
			}
		}
		return nil
	}
	kinds := map[string]ir.AtomicKind{"Add": ir.AtomicAdd, "And": ir.AtomicAnd, "Or": ir.AtomicOr, "Xor": ir.AtomicXor,
		"Min": ir.AtomicMin, "Max": ir.AtomicMax, "Exchange": ir.AtomicExchange}
	k, ok := kinds[op]
	if !ok {
		fc.fail(x, "'%s' is not lowered yet", name)
		return nil
	}
	if dest.img != nil {
		old = fc.b.Inst(ir.OpTexAtomic, uint8(k), nil, nil, dest.img, dest.coord, val(1))
	} else {
		old = fc.b.Atomic(k, dest.ptr, val(1))
	}
	if len(x.Args) > 2 {
		if p, ok := fc.place(x.Args[2]); ok {
			fc.storePlace(p, fc.convScalar(old, fc.it(fc.tt(x.Args[2]))))
		}
	}
	return nil
}
