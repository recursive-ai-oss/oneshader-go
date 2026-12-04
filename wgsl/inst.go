package wgsl

import (
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/ir"
)

func intConst(v ir.Value) (int64, bool) {
	c, ok := v.(*ir.Const)
	if !ok || c.Kind != ir.ConstScalar || c.Ty.Kind != ir.KInt {
		return 0, false
	}
	if c.Ty.Signed {
		return int64(int32(uint32(c.Bits))), true
	}
	return int64(c.Bits), true
}

// place returns the memory a pointer value refers to.
func (fs *fstate) place(v ir.Value) *place {
	e := fs.e
	switch x := v.(type) {
	case *ir.Global:
		if p, ok := fs.places[x]; ok {
			return p
		}
		p := &place{ty: x.Pointee, root: x, space: x.Space}
		switch x.Space {
		case ir.SpaceUniform, ir.SpaceStorage, ir.SpacePushConstant:
			p.buf = x
		case ir.SpaceInput:
			p.expr = e.inputExpr(x, fs.isEntry)
		default:
			p.expr = e.gname[x]
		}
		fs.places[x] = p
		return p
	case *ir.Inst:
		if p, ok := fs.places[x]; ok {
			return p
		}
	case *ir.Param:
		if p, ok := fs.places[x]; ok {
			return p
		}
	}
	e.fail("pointer operand of unexpected kind in @%s", fs.f.Name)
	return &place{expr: "x", ty: e.ts.U32}
}

// atomicLeaf reports whether a scalar in the place is stored as an atomic.
func (e *emitter) atomicLeaf(p *place) bool {
	return p.root != nil && p.buf == nil && e.atomicG[p.root] && p.ty.Kind == ir.KInt
}

func (fs *fstate) load(in *ir.Inst) {
	e := fs.e
	p := fs.place(in.Args[0])
	if p.buf != nil {
		fs.def(in, e.loadBuf(p.buf, p.ty, p.off, p.mi, p.vstride))
		return
	}
	if e.atomicLeaf(p) {
		fs.def(in, "atomicLoad(&"+p.expr+")")
		return
	}
	fs.def(in, p.expr)
}

func (fs *fstate) store(in *ir.Inst) {
	e := fs.e
	p := fs.place(in.Args[0])
	if g, ok := in.Args[0].(*ir.Global); ok && g.Space == ir.SpaceOutput && g.BuiltIn == ir.BuiltInPointSize {
		return // WGSL has no point size
	}
	val := fs.val(in.Args[1])
	switch {
	case p.buf != nil:
		e.storeBuf(p.buf, p.ty, p.off, p.mi, p.vstride, val)
	case e.atomicLeaf(p):
		fs.line("atomicStore(&%s, %s);", p.expr, val)
	default:
		fs.line("%s = %s;", p.expr, val)
	}
}

func (fs *fstate) chain(in *ir.Inst) {
	e := fs.e
	base := fs.place(in.Args[0])
	p := *base
	cur := p.ty
	for _, ix := range in.Args[1:] {
		c, isConst := intConst(ix)
		var idx string
		if !isConst {
			idx = fs.val(ix)
		}
		u32idx := func() string {
			if !isConst && ix.Type().Kind == ir.KInt && ix.Type().Signed {
				return "u32(" + idx + ")"
			}
			return idx
		}
		subscript := func() string {
			if isConst {
				return "[" + strconv.FormatInt(c, 10) + "]"
			}
			return "[" + idx + "]"
		}
		switch cur.Kind {
		case ir.KStruct:
			if !isConst || c < 0 || int(c) >= len(cur.Fields) {
				e.fail("struct index in @%s is not a constant", fs.f.Name)
				return
			}
			f := cur.Fields[c]
			if p.buf != nil {
				p.off = p.off.add(int64(f.Offset))
				p.mi = matInfo{f.RowMajor, f.MatrixStride}
				p.vstride = 0
			} else {
				p.expr += "." + e.memberName(cur, int(c))
			}
			cur = f.Type
		case ir.KArray:
			if p.buf != nil {
				if isConst {
					p.off = p.off.add(c * int64(cur.Stride))
				} else {
					p.off = p.off.addTerm(u32idx(), int64(cur.Stride))
				}
			} else {
				p.expr += subscript()
			}
			cur = cur.Elem
		case ir.KVector:
			if p.buf != nil {
				step := elemSize(cur)
				if p.vstride != 0 {
					step = int64(p.vstride)
				}
				if isConst {
					p.off = p.off.add(c * step)
				} else {
					p.off = p.off.addTerm(u32idx(), step)
				}
				p.vstride = 0
			} else {
				p.expr += subscript()
			}
			cur = cur.Elem
		case ir.KMatrix:
			row := e.ts.RowType(cur)
			switch {
			case cur.Rows == 1: // the one row is the whole vector (or scalar)
			case cur.Cols == 1: // a vector of scalars
				if p.buf != nil {
					if isConst {
						p.off = p.off.add(c * elemSize(cur))
					} else {
						p.off = p.off.addTerm(u32idx(), elemSize(cur))
					}
				} else {
					p.expr += subscript()
				}
			case p.buf != nil:
				sz := elemSize(cur)
				if p.mi.rowMajor {
					if isConst {
						p.off = p.off.add(c * int64(p.mi.stride))
					} else {
						p.off = p.off.addTerm(u32idx(), int64(p.mi.stride))
					}
					p.vstride = 0
				} else {
					if isConst {
						p.off = p.off.add(c * sz)
					} else {
						p.off = p.off.addTerm(u32idx(), sz)
					}
					p.vstride = p.mi.stride
				}
			default:
				p.expr += subscript()
			}
			cur = row
		default:
			e.fail("cannot index into %s in @%s", cur, fs.f.Name)
			return
		}
	}
	p.ty = cur
	fs.places[in] = &p
}

func (fs *fstate) inst(in *ir.Inst) {
	e := fs.e
	a := in.Args
	v := fs.val
	switch in.Op {
	case ir.OpAlloca, ir.OpPhi:
	case ir.OpLoad:
		fs.load(in)
	case ir.OpStore:
		fs.store(in)
	case ir.OpAccessChain:
		fs.chain(in)
	case ir.OpAdd, ir.OpSub, ir.OpMul, ir.OpDiv, ir.OpRem:
		fs.arith(in)
	case ir.OpNeg:
		t := a[0].Type()
		switch {
		case t.Kind == ir.KMatrix && e.vecOf(t) == t:
			fs.def(in, fs.perCol(t, func(i int) string { return "-" + atom(v(a[0])) + "[" + strconv.Itoa(i) + "]" }))
		case t.ScalarOf().Kind == ir.KInt && !t.ScalarOf().Signed:
			fs.def(in, "(~"+atom(v(a[0]))+" + 1u)")
		default:
			fs.def(in, "-"+atom(v(a[0])))
		}
	case ir.OpAnd, ir.OpOr, ir.OpXor:
		op := map[ir.Op]string{ir.OpAnd: "&", ir.OpOr: "|", ir.OpXor: "^"}[in.Op]
		if in.Op == ir.OpXor && in.Ty.ScalarOf().Kind == ir.KBool {
			op = "!="
		}
		fs.def(in, v(a[0])+" "+op+" "+v(a[1]))
	case ir.OpNot:
		if in.Ty.ScalarOf().Kind == ir.KBool {
			fs.def(in, "!"+atom(v(a[0])))
		} else {
			fs.def(in, "~"+atom(v(a[0])))
		}
	case ir.OpShl, ir.OpShr:
		op := "<<"
		if in.Op == ir.OpShr {
			op = ">>"
		}
		cnt := v(a[1])
		if a[1].Type().ScalarOf().Signed {
			u := e.ts.U32
			if a[1].Type().Kind == ir.KVector {
				u = e.ts.Vector(e.ts.U32, a[1].Type().N)
			}
			cnt = e.tname(u) + "(" + cnt + ")"
		}
		fs.def(in, atom(v(a[0]))+" "+op+" "+atom(cnt))
	case ir.OpMatMul:
		fs.def(in, atom(v(a[1]))+" * "+atom(v(a[0])))
	case ir.OpTranspose:
		fs.def(in, "transpose("+v(a[0])+")")
	case ir.OpDot:
		fs.def(in, "dot("+v(a[0])+", "+v(a[1])+")")
	case ir.OpEq, ir.OpNe, ir.OpLt, ir.OpLe, ir.OpGt, ir.OpGe:
		op := map[ir.Op]string{ir.OpEq: "==", ir.OpNe: "!=", ir.OpLt: "<", ir.OpLe: "<=", ir.OpGt: ">", ir.OpGe: ">="}[in.Op]
		fs.def(in, "("+v(a[0])+" "+op+" "+v(a[1])+")")
	case ir.OpSelect:
		fs.def(in, "select("+v(a[2])+", "+v(a[1])+", "+v(a[0])+")")
	case ir.OpAny:
		fs.def(in, "any("+v(a[0])+")")
	case ir.OpAll:
		fs.def(in, "all("+v(a[0])+")")
	case ir.OpConvert:
		if a[0].Type() == in.Ty {
			fs.def(in, v(a[0]))
		} else {
			fs.def(in, e.tname(in.Ty)+"("+v(a[0])+")")
		}
	case ir.OpBitcast:
		if a[0].Type() == in.Ty {
			fs.def(in, v(a[0]))
		} else if c, ok := a[0].(*ir.Const); ok && c.Kind == ir.ConstScalar && in.Ty.Kind != ir.KVector && in.Ty.Kind != ir.KBool && in.Ty.Width == 32 && c.Ty.Width == 32 {
			// A constant reinterpreted is just the other constant; keeps NaN and infinity as named bit patterns.
			fs.def(in, e.scalarLit(in.Ty, c.Bits))
		} else {
			fs.def(in, "bitcast<"+e.tname(in.Ty)+">("+v(a[0])+")")
		}
	case ir.OpConstruct:
		fs.construct(in)
	case ir.OpExtract:
		fs.def(in, atom(v(a[0]))+fs.accessPath(a[0].Type(), in.Imm))
	case ir.OpInsert:
		n := fs.defVar(in, v(a[0]))
		fs.line("%s%s = %s;", n, fs.accessPath(a[0].Type(), in.Imm), v(a[1]))
	case ir.OpExtractDyn:
		fs.def(in, atom(v(a[0]))+"["+v(a[1])+"]")
	case ir.OpInsertDyn:
		n := fs.defVar(in, v(a[0]))
		fs.line("%s[%s] = %s;", n, v(a[2]), v(a[1]))
	case ir.OpShuffle:
		x, y := a[0].Type(), a[1].Type()
		parts := make([]string, len(in.Imm))
		for i, c := range in.Imm {
			switch {
			case c < 0:
				parts[i] = e.scalarLit(x.Elem, 0)
			case int(c) < x.N:
				parts[i] = atom(v(a[0])) + "[" + strconv.FormatInt(c, 10) + "]"
			default:
				parts[i] = atom(v(a[1])) + "[" + strconv.FormatInt(c-int64(x.N), 10) + "]"
			}
		}
		_ = y
		fs.def(in, e.tname(in.Ty)+"("+strings.Join(parts, ", ")+")")
	case ir.OpCall:
		fs.call(in)
	case ir.OpIntrinsic:
		fs.intrinsic(in)
	case ir.OpDerivative:
		name := map[ir.Deriv]string{ir.DerivDdx: "dpdx", ir.DerivDdy: "dpdy", ir.DerivDdxCoarse: "dpdxCoarse", ir.DerivDdyCoarse: "dpdyCoarse",
			ir.DerivDdxFine: "dpdxFine", ir.DerivDdyFine: "dpdyFine", ir.DerivFwidth: "fwidth"}[ir.Deriv(in.Kind)]
		fs.def(in, name+"("+v(a[0])+")")
	case ir.OpAtomic, ir.OpAtomicCompEx, ir.OpAtomicLoad, ir.OpAtomicStore:
		fs.atomic(in)
	case ir.OpBarrier:
		f := ir.BarrierFlags(in.Imm[0])
		if f&ir.BarrierDevice != 0 {
			fs.line("storageBarrier();")
		}
		if f&ir.BarrierImage != 0 {
			fs.line("textureBarrier();")
		}
		if f&(ir.BarrierGroupSync|ir.BarrierGroupMemory) != 0 {
			fs.line("workgroupBarrier();")
		}
	case ir.OpWave:
		fs.wave(in)
	case ir.OpTexSample, ir.OpTexSampleBias, ir.OpTexSampleLevel, ir.OpTexSampleGrad, ir.OpTexSampleCmp, ir.OpTexSampleCmpLvl0, ir.OpTexGather, ir.OpTexGatherCmp,
		ir.OpTexLoad, ir.OpTexStore, ir.OpTexQuerySize, ir.OpTexQueryLevels, ir.OpTexQuerySamples:
		if x := e.texInst(in); x != "" {
			fs.def(in, x)
		}
	default:
		e.fail("opcode %s in @%s has no WGSL form", in.Op, fs.f.Name)
	}
}

// accessPath writes the selectors that reach the component at idx inside a value of type t.
func (fs *fstate) accessPath(t *ir.Type, idx []int64) string {
	e := fs.e
	var sb strings.Builder
	for _, ix := range idx {
		switch t.Kind {
		case ir.KStruct:
			sb.WriteString("." + e.memberName(t, int(ix)))
			t = t.Fields[ix].Type
		case ir.KMatrix:
			if t.Rows != 1 {
				sb.WriteString("[" + strconv.FormatInt(ix, 10) + "]")
			}
			t = e.ts.RowType(t)
		default:
			sb.WriteString("[" + strconv.FormatInt(ix, 10) + "]")
			t = t.Elem
		}
	}
	return sb.String()
}

// perCol builds a matrix column by column: HLSL rows are WGSL columns, and WGSL's arithmetic on whole
// matrices is the matrix product, so elementwise operations work on the columns.
func (fs *fstate) perCol(t *ir.Type, f func(i int) string) string {
	parts := make([]string, t.Rows)
	for i := range parts {
		parts[i] = f(i)
	}
	return fs.e.tname(t) + "(" + strings.Join(parts, ", ") + ")"
}

func (fs *fstate) arith(in *ir.Inst) {
	e := fs.e
	a := in.Args
	op := map[ir.Op]string{ir.OpAdd: "+", ir.OpSub: "-", ir.OpMul: "*", ir.OpDiv: "/", ir.OpRem: "%"}[in.Op]
	x := a[0].Type()
	if x.Kind == ir.KMatrix && e.vecOf(x) == x && (in.Op == ir.OpMul && a[1].Type() == x || in.Op == ir.OpDiv) {
		x0, y0 := atom(fs.val(a[0])), atom(fs.val(a[1]))
		fs.def(in, fs.perCol(x, func(i int) string {
			s := strconv.Itoa(i)
			return x0 + "[" + s + "] " + op + " " + y0 + "[" + s + "]"
		}))
		return
	}
	fs.def(in, fs.val(a[0])+" "+op+" "+fs.val(a[1]))
}

func (fs *fstate) construct(in *ir.Inst) {
	e := fs.e
	t := in.Ty
	parts := make([]string, len(in.Args))
	for i, x := range in.Args {
		parts[i] = fs.val(x)
	}
	if t.Kind == ir.KStruct && len(parts) == 0 {
		parts = []string{"0u"}
	}
	fs.def(in, e.tname(t)+"("+strings.Join(parts, ", ")+")")
}

func (fs *fstate) call(in *ir.Inst) {
	e := fs.e
	args := make([]string, len(in.Args))
	for i, x := range in.Args {
		t := x.Type()
		if t.Kind == ir.KPointer {
			if k := t.Elem.Kind; k == ir.KImage || k == ir.KSampler {
				args[i] = e.handleName(x)
				continue
			}
			p := fs.place(x)
			if p.buf != nil {
				e.refuse(in.Pos, "a function argument that points into a buffer is not available in WGSL; copy the element to a local first")
				return
			}
			args[i] = "&" + p.expr
			continue
		}
		args[i] = fs.val(x)
	}
	call := e.fname[in.Callee] + "(" + strings.Join(args, ", ") + ")"
	if in.Ty.Kind == ir.KVoid {
		fs.line("%s;", call)
		return
	}
	fs.def(in, call)
}

var intrNames = map[ir.Intrinsic]string{
	ir.IntrAbs: "abs", ir.IntrSign: "sign", ir.IntrFloor: "floor", ir.IntrCeil: "ceil", ir.IntrRound: "round", ir.IntrTrunc: "trunc",
	ir.IntrFract: "fract", ir.IntrSqrt: "sqrt", ir.IntrRsqrt: "inverseSqrt", ir.IntrExp: "exp", ir.IntrExp2: "exp2", ir.IntrLog: "log",
	ir.IntrLog2: "log2", ir.IntrPow: "pow", ir.IntrSin: "sin", ir.IntrCos: "cos", ir.IntrTan: "tan", ir.IntrAsin: "asin",
	ir.IntrAcos: "acos", ir.IntrAtan: "atan", ir.IntrAtan2: "atan2", ir.IntrSinh: "sinh", ir.IntrCosh: "cosh", ir.IntrTanh: "tanh",
	ir.IntrMin: "min", ir.IntrMax: "max", ir.IntrClamp: "clamp", ir.IntrLerp: "mix", ir.IntrStep: "step", ir.IntrSmoothstep: "smoothstep",
	ir.IntrFma: "fma", ir.IntrLength: "length", ir.IntrDistance: "distance", ir.IntrCross: "cross", ir.IntrNormalize: "normalize",
	ir.IntrReflect: "reflect", ir.IntrRefract: "refract", ir.IntrFaceForward: "faceForward", ir.IntrDeterminant: "determinant",
	ir.IntrRadians: "radians", ir.IntrDegrees: "degrees", ir.IntrCountBits: "countOneBits", ir.IntrReverseBits: "reverseBits",
	ir.IntrFirstBitLow: "firstTrailingBit", ir.IntrFirstBitHigh: "firstLeadingBit", ir.IntrPackHalf2x16: "pack2x16float",
	ir.IntrUnpackHalf2x16: "unpack2x16float",
}

func (fs *fstate) intrinsic(in *ir.Inst) {
	e := fs.e
	a := in.Args
	k := ir.Intrinsic(in.Kind)
	args := make([]string, len(a))
	for i, x := range a {
		args[i] = fs.val(x)
	}
	switch k {
	case ir.IntrIsNan, ir.IntrIsInf:
		x := args[0]
		t := a[0].Type()
		if s := t.ScalarOf(); s.Width == 16 {
			f32 := e.ts.F32
			if t.Kind == ir.KVector {
				f32 = e.ts.Vector(e.ts.F32, t.N)
			}
			x = e.tname(f32) + "(" + x + ")"
		}
		u := e.ts.U32
		if t.Kind == ir.KVector {
			u = e.ts.Vector(e.ts.U32, t.N)
		}
		ut := e.tname(u)
		abs := "(bitcast<" + ut + ">(" + x + ") & " + ut + "(0x7fffffffu))"
		if k == ir.IntrIsNan {
			fs.def(in, "("+abs+" > "+ut+"(0x7f800000u))")
		} else {
			fs.def(in, "("+abs+" == "+ut+"(0x7f800000u))")
		}
	case ir.IntrDot4AddI8Packed:
		fs.def(in, "(dot4I8Packed("+args[0]+", "+args[1]+") + "+args[2]+")")
	case ir.IntrDot4AddU8Packed:
		fs.def(in, "(dot4U8Packed("+args[0]+", "+args[1]+") + "+args[2]+")")
	case ir.IntrInverse:
		fs.def(in, e.inverseFn(a[0].Type())+"("+args[0]+")")
	default:
		name, ok := intrNames[k]
		if !ok {
			e.fail("intrinsic %s has no WGSL form", k)
			return
		}
		fs.def(in, name+"("+strings.Join(args, ", ")+")")
	}
}
