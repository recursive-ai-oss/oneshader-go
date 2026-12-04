package msl

import (
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/ir"
)

// isAtom reports whether s is made only of name, number and member-access characters.
func isAtom(s string) bool {
	if s == "" || s[0] == '-' {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !(c == '_' || c == '.' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9') {
			return false
		}
	}
	return true
}

// paren wraps an expression that is not a plain name or literal so a member or index can follow it.
func paren(s string) string {
	if isAtom(s) {
		return s
	}
	return "(" + s + ")"
}

// comp is component i of a scalar or vector expression.
func comp(e string, t *ir.Type, i int) string {
	if t.Kind != ir.KVector {
		return e
	}
	if i < 4 {
		return paren(e) + "." + "xyzw"[i:i+1]
	}
	return paren(e) + "[" + strconv.Itoa(i) + "]"
}

func (f *fn) set(in *ir.Inst, expr string) {
	n := f.declare(in)
	f.ln("%s = %s;", n, expr)
}

// columnwise applies a binary operator to each column of matrix operands (a scalar operand broadcasts).
func (f *fn) columnwise(t *ir.Type, op string, x, y string, tx, ty *ir.Type) string {
	parts := make([]string, t.Rows)
	for r := range parts {
		a, b := x, y
		if tx.Kind == ir.KMatrix {
			a = paren(x) + "[" + strconv.Itoa(r) + "]"
		}
		if ty.Kind == ir.KMatrix {
			b = paren(y) + "[" + strconv.Itoa(r) + "]"
		}
		parts[r] = "(" + a + " " + op + " " + b + ")"
	}
	return f.u.vt(t) + "(" + strings.Join(parts, ", ") + ")"
}

func (f *fn) inst(in *ir.Inst) {
	u := f.u
	if u.err != nil {
		return
	}
	u.curPos = in.Pos
	f.linePos(in.Pos)
	a := in.Args
	arg := func(i int) string { return f.val(a[i]) }
	switch in.Op {
	case ir.OpAlloca:
		name := f.newName(in.Name)
		f.decls = append(f.decls, u.vt(in.Ty.Elem)+" "+name+";")
		f.ptrs[in] = ptrv{x: name, t: in.Ty.Elem, sp: ir.SpaceFunction}
	case ir.OpAccessChain:
		f.ptrs[in] = f.chain(f.ptr(a[0]), a[1:], in.Pos)
	case ir.OpLoad:
		p := f.ptr(a[0])
		dst := f.declare(in)
		if p.cmBase != "" {
			f.loadCMRow(dst, p)
		} else if p.mem {
			f.loadMem(dst, p.x, p.t, p.rm, p.ms)
		} else {
			f.ln("%s = %s;", dst, p.x)
		}
	case ir.OpStore:
		p := f.ptr(a[0])
		v := arg(1)
		if p.cmBase != "" {
			f.storeCMRow(p, v)
		} else if p.mem {
			f.storeMem(p.x, v, p.t, p.rm, p.ms)
		} else {
			f.ln("%s = %s;", p.x, v)
		}
	case ir.OpAdd, ir.OpSub, ir.OpMul, ir.OpDiv, ir.OpRem, ir.OpAnd, ir.OpOr, ir.OpXor, ir.OpShl, ir.OpShr:
		f.arith(in)
	case ir.OpNeg:
		if t := in.Ty; t.Kind == ir.KMatrix && !degenerate(t) {
			parts := make([]string, t.Rows)
			for r := range parts {
				parts[r] = "-" + paren(arg(0)) + "[" + strconv.Itoa(r) + "]"
			}
			f.set(in, u.vt(t)+"("+strings.Join(parts, ", ")+")")
		} else {
			f.set(in, "-"+paren(arg(0)))
		}
	case ir.OpNot:
		if in.Ty.IsBool() {
			f.set(in, "!"+paren(arg(0)))
		} else {
			f.set(in, "~"+paren(arg(0)))
		}
	case ir.OpEq, ir.OpNe, ir.OpLt, ir.OpLe, ir.OpGt, ir.OpGe:
		op := map[ir.Op]string{ir.OpEq: "==", ir.OpNe: "!=", ir.OpLt: "<", ir.OpLe: "<=", ir.OpGt: ">", ir.OpGe: ">="}[in.Op]
		f.set(in, paren(arg(0))+" "+op+" "+paren(arg(1)))
	case ir.OpSelect:
		c := a[0].Type()
		if c.Kind == ir.KVector {
			f.set(in, "select("+arg(2)+", "+arg(1)+", "+arg(0)+")")
		} else {
			f.set(in, "("+arg(0)+" ? "+arg(1)+" : "+arg(2)+")")
		}
	case ir.OpAny:
		if a[0].Type().Kind == ir.KVector {
			f.set(in, "any("+arg(0)+")")
		} else {
			f.set(in, arg(0))
		}
	case ir.OpAll:
		if a[0].Type().Kind == ir.KVector {
			f.set(in, "all("+arg(0)+")")
		} else {
			f.set(in, arg(0))
		}
	case ir.OpDot:
		f.dot(in)
	case ir.OpTranspose:
		if degenerate(a[0].Type()) {
			f.set(in, arg(0))
		} else {
			f.set(in, "transpose("+arg(0)+")")
		}
	case ir.OpMatMul:
		f.matmul(in)
	case ir.OpConvert:
		f.convert(in)
	case ir.OpBitcast:
		if a[0].Type() == in.Ty {
			f.set(in, arg(0))
		} else {
			f.set(in, "as_type<"+u.vt(in.Ty)+">("+arg(0)+")")
		}
	case ir.OpConstruct:
		f.construct(in)
	case ir.OpExtract:
		f.set(in, f.extractPath(arg(0), a[0].Type(), in.Imm))
	case ir.OpInsert:
		n := f.declare(in)
		f.ln("%s = %s;", n, arg(0))
		f.ln("%s%s = %s;", n, f.accessPath(a[0].Type(), in.Imm), arg(1))
	case ir.OpExtractDyn:
		f.set(in, paren(arg(0))+"["+arg(1)+"]")
	case ir.OpInsertDyn:
		n := f.declare(in)
		f.ln("%s = %s;", n, arg(0))
		f.ln("%s[%s] = %s;", n, arg(2), arg(1))
	case ir.OpShuffle:
		f.shuffle(in)
	case ir.OpCall:
		f.call(in)
	case ir.OpIntrinsic:
		f.set(in, f.intrinsic(in))
	case ir.OpDerivative:
		name := map[ir.Deriv]string{ir.DerivDdx: "dfdx", ir.DerivDdy: "dfdy", ir.DerivDdxCoarse: "dfdx", ir.DerivDdyCoarse: "dfdy",
			ir.DerivDdxFine: "dfdx", ir.DerivDdyFine: "dfdy", ir.DerivFwidth: "fwidth"}[ir.Deriv(in.Kind)]
		f.set(in, name+"("+arg(0)+")")
	case ir.OpAtomic, ir.OpAtomicCompEx, ir.OpAtomicLoad, ir.OpAtomicStore:
		f.atomic(in)
	case ir.OpBufferLength:
		f.bufferLength(in)
	case ir.OpBarrier:
		f.barrier(in)
	case ir.OpWave:
		f.wave(in)
	case ir.OpTexSample, ir.OpTexSampleBias, ir.OpTexSampleLevel, ir.OpTexSampleGrad, ir.OpTexSampleCmp, ir.OpTexSampleCmpLvl0,
		ir.OpTexGather, ir.OpTexLoad, ir.OpTexStore, ir.OpTexQuerySize, ir.OpTexQueryLevels, ir.OpTexQuerySamples,
		ir.OpTexGatherCmp, ir.OpTexQueryLod:
		f.tex(in)
	case ir.OpTexAtomic, ir.OpTexAtomicCompEx:
		f.u.unsupported(in.Pos, "atomic operations on a texture are not available in Metal; use a buffer")
	case ir.OpCoopLoad, ir.OpCoopStore, ir.OpCoopMulAdd, ir.OpCoopLength:
		f.coop(in)
	case ir.OpPhi:
		f.declare(in)
	default:
		u.fail(CodeInternal, in.Pos, "opcode %s is not handled", in.Op)
	}
}

func (f *fn) arith(in *ir.Inst) {
	u := f.u
	a := in.Args
	x, y := f.val(a[0]), f.val(a[1])
	tx, ty := a[0].Type(), a[1].Type()
	t := in.Ty
	op := map[ir.Op]string{ir.OpAdd: "+", ir.OpSub: "-", ir.OpMul: "*", ir.OpDiv: "/", ir.OpRem: "%", ir.OpAnd: "&",
		ir.OpOr: "|", ir.OpXor: "^", ir.OpShl: "<<", ir.OpShr: ">>"}[in.Op]
	if t.Kind == ir.KMatrix && !degenerate(t) {
		switch {
		case in.Op == ir.OpMul && (tx.Kind != ir.KMatrix || ty.Kind != ir.KMatrix):
			f.set(in, paren(x)+" * "+paren(y))
		case (in.Op == ir.OpAdd || in.Op == ir.OpSub) && tx == ty:
			f.set(in, paren(x)+" "+op+" "+paren(y))
		default:
			f.set(in, f.columnwise(t, op, x, y, tx, ty))
		}
		return
	}
	switch in.Op {
	case ir.OpRem:
		if t.IsFloat() {
			f.set(in, "fmod("+x+", "+y+")")
			return
		}
	case ir.OpDiv:
		if t.IsFloat() && in.Precise {
			f.set(in, "precise::divide("+x+", "+y+")")
			return
		}
	case ir.OpShl, ir.OpShr:
		if _, isConst := a[1].(*ir.Const); !isConst {
			mask := u.scalarLit(ty.ScalarOf(), uint64(t.ScalarOf().Width-1))
			y = paren(y) + " & " + mask
			y = "(" + y + ")"
		}
	}
	f.set(in, paren(x)+" "+op+" "+paren(y))
}

func (f *fn) dot(in *ir.Inst) {
	a := in.Args
	t := a[0].Type()
	x, y := f.val(a[0]), f.val(a[1])
	switch {
	case t.Kind != ir.KVector:
		f.set(in, paren(x)+" * "+paren(y))
	case t.IsFloat():
		f.set(in, "dot("+x+", "+y+")")
	default:
		parts := make([]string, t.N)
		for i := range parts {
			parts[i] = comp(x, t, i) + " * " + comp(y, t, i)
		}
		f.set(in, "("+f.u.vt(t.Elem)+")("+strings.Join(parts, " + ")+")")
	}
}

// matmul: HLSL mul(a, b) is b * a on MSL matrices, whose columns are HLSL rows; a vector operand is
// a row vector on the left and a column vector on the right.
func (f *fn) matmul(in *ir.Inst) {
	a := in.Args
	x, y := f.val(a[0]), f.val(a[1])
	if degenerate(a[0].Type()) || degenerate(a[1].Type()) {
		f.u.unsupported(in.Pos, "a product with a matrix of one row or column; use a vector and dot")
		return
	}
	if a[0].Type().Kind == ir.KMatrix && a[1].Type().Kind == ir.KMatrix {
		// Spelling each operand's type keeps the product readable: it shows which shapes multiply.
		f.set(in, f.u.vt(a[1].Type())+"("+y+") * "+f.u.vt(a[0].Type())+"("+x+")")
		return
	}
	f.set(in, paren(y)+" * "+paren(x))
}

func (f *fn) convert(in *ir.Inst) {
	u := f.u
	src := in.Args[0]
	st, t := src.Type(), in.Ty
	x := f.val(src)
	if st == t {
		f.set(in, x)
		return
	}
	if t.Kind == ir.KMatrix && !degenerate(t) {
		parts := make([]string, t.Rows)
		row := u.e.m.Types.RowType(t)
		for r := range parts {
			parts[r] = u.vt(row) + "(" + paren(x) + "[" + strconv.Itoa(r) + "])"
		}
		f.set(in, u.vt(t)+"("+strings.Join(parts, ", ")+")")
		return
	}
	if t.ScalarOf().Kind == ir.KBool {
		f.set(in, paren(x)+" != "+u.scalarLit(st.ScalarOf(), 0))
		return
	}
	f.set(in, u.vt(t)+"("+x+")")
}

func (f *fn) construct(in *ir.Inst) {
	u := f.u
	t := in.Ty
	parts := make([]string, len(in.Args))
	for i, a := range in.Args {
		parts[i] = f.val(a)
	}
	switch t.Kind {
	case ir.KVector:
		f.set(in, u.vt(t)+"("+strings.Join(parts, ", ")+")")
	case ir.KMatrix:
		if degenerate(t) {
			f.set(in, u.vt(t)+"("+strings.Join(parts, ", ")+")")
			return
		}
		row := u.e.m.Types.RowType(t)
		if len(parts) == t.Rows*t.Cols {
			rows := make([]string, t.Rows)
			for r := range rows {
				rows[r] = u.vt(row) + "(" + strings.Join(parts[r*t.Cols:(r+1)*t.Cols], ", ") + ")"
			}
			parts = rows
		}
		f.set(in, u.vt(t)+"("+strings.Join(parts, ", ")+")")
	case ir.KArray, ir.KStruct:
		f.set(in, u.vt(t)+"{"+strings.Join(parts, ", ")+"}")
	case ir.KCoop:
		f.coopFill(f.declare(in), t, parts[0])
	default:
		u.unsupported(in.Pos, "cannot construct %s", t)
	}
}

// accessPath is the member, index and swizzle text for a constant index path into a value of type t.
func (f *fn) accessPath(t *ir.Type, idx []int64) string {
	var sb strings.Builder
	for _, i := range idx {
		switch t.Kind {
		case ir.KStruct:
			sb.WriteString("." + memberName(t.Fields[i].Name, int(i), f.u.e.opt.DropNames))
			t = t.Fields[i].Type
		case ir.KVector:
			if i < 4 {
				sb.WriteString("." + "xyzw"[i:i+1])
			} else {
				sb.WriteString("[" + strconv.FormatInt(i, 10) + "]")
			}
			t = t.Elem
		case ir.KMatrix:
			switch {
			case degenerate(t) && t.Rows == 1:
				// the single row is the whole vector
			case degenerate(t):
				sb.WriteString("." + "xyzw"[i:i+1])
			default:
				sb.WriteString("[" + strconv.FormatInt(i, 10) + "]")
			}
			t = f.u.e.m.Types.RowType(t)
		case ir.KArray:
			sb.WriteString("[" + strconv.FormatInt(i, 10) + "]")
			t = t.Elem
		case ir.KCoop:
			sb.WriteString(".t[" + strconv.FormatInt(i/2, 10) + "].thread_elements()[" + strconv.FormatInt(i%2, 10) + "]")
			t = t.Elem
		default:
			f.u.unsupported(f.u.curPos, "cannot index into %s", t)
			return sb.String()
		}
	}
	return sb.String()
}

func (f *fn) extractPath(x string, t *ir.Type, idx []int64) string {
	return paren(x) + f.accessPath(t, idx)
}

func (f *fn) shuffle(in *ir.Inst) {
	u := f.u
	a, b := in.Args[0], in.Args[1]
	x, y := f.val(a), f.val(b)
	na := 1
	if a.Type().Kind == ir.KVector {
		na = a.Type().N
	}
	parts := make([]string, len(in.Imm))
	for i, c := range in.Imm {
		switch {
		case c < 0:
			parts[i] = u.scalarLit(in.Ty.ScalarOf(), 0)
		case int(c) < na:
			parts[i] = comp(x, a.Type(), int(c))
		default:
			parts[i] = comp(y, b.Type(), int(c)-na)
		}
	}
	if in.Ty.Kind != ir.KVector {
		f.set(in, parts[0])
		return
	}
	f.set(in, u.vt(in.Ty)+"("+strings.Join(parts, ", ")+")")
}

func (f *fn) call(in *ir.Inst) {
	u := f.u
	callee := in.Callee
	ci := u.info[callee]
	var args []string
	for i, a := range in.Args {
		if callee.Params[i].Ty.Kind == ir.KPointer {
			args = append(args, f.ptr(a).x)
		} else {
			args = append(args, f.val(a))
		}
	}
	if ci != nil {
		for _, g := range ci.globals {
			args = append(args, u.gnames[g])
		}
	}
	call := u.fnName[callee] + "(" + strings.Join(args, ", ") + ")"
	if in.HasValue() {
		f.set(in, call)
	} else {
		f.ln("%s;", call)
	}
}

// bufferLength refuses GetDimensions on a buffer: Metal does not tell a shader how long a bound buffer is.
func (f *fn) bufferLength(in *ir.Inst) {
	f.u.unsupported(in.Pos, "GetDimensions on a buffer is not available in Metal, which does not report buffer sizes; pass the element count in a constant buffer")
}

func (f *fn) barrier(in *ir.Inst) {
	if f.u.entry.Stage != ir.StageCompute {
		f.u.unsupported(in.Pos, "barriers exist only in compute shaders")
		return
	}
	fl := ir.BarrierFlags(in.Imm[0])
	var parts []string
	if fl&ir.BarrierGroupMemory != 0 {
		parts = append(parts, "mem_flags::mem_threadgroup")
	}
	if fl&ir.BarrierDevice != 0 {
		parts = append(parts, "mem_flags::mem_device")
	}
	if fl&ir.BarrierImage != 0 {
		parts = append(parts, "mem_flags::mem_texture")
	}
	if len(parts) == 0 {
		parts = append(parts, "mem_flags::mem_none")
	}
	// MSL 2.4 has no memory-only fence, so every barrier also synchronises the group.
	f.ln("threadgroup_barrier(%s);", strings.Join(parts, " | "))
}

func (f *fn) atomicPtr(p ptrv, t *ir.Type, pos ir.Pos) string {
	name := "atomic_int"
	if !t.Signed {
		name = "atomic_uint"
	}
	if t.Width == 64 {
		name = "atomic_ulong"
		if t.Signed {
			name = "atomic_long"
		}
	}
	return "(" + spaceKeyword(p.sp) + " " + name + "*)&" + paren(p.x)
}

func (f *fn) atomic(in *ir.Inst) {
	u := f.u
	a := in.Args
	p := f.ptr(a[0])
	t := p.t
	if in.WideAtomic() {
		t = a[1].Type() // the 64-bit value in the two words the pointer starts at
	}
	ap := f.atomicPtr(p, t, in.Pos)
	const rel = "memory_order_relaxed"
	if t.Width == 64 {
		k := ir.AtomicKind(in.Kind)
		if in.Op != ir.OpAtomic || t.Signed || (k != ir.AtomicMin && k != ir.AtomicMax) || p.sp != ir.SpaceStorage {
			u.unsupported(in.Pos, "Metal's only 64-bit atomics are unsigned min and max on buffers")
			return
		}
		if f.fi.uses[in] > 0 {
			u.unsupported(in.Pos, "a 64-bit atomic min or max returns nothing in Metal; its original value cannot be used")
			return
		}
		// Metal 3.1 adds these two for atomic_ulong; they return nothing.
		u.v31 = true
		fn := "atomic_max_explicit"
		if k == ir.AtomicMin {
			fn = "atomic_min_explicit"
		}
		f.ln("%s(%s, %s, %s);", fn, ap, f.val(a[1]), rel)
		return
	}
	switch in.Op {
	case ir.OpAtomic:
		name := map[ir.AtomicKind]string{ir.AtomicAdd: "atomic_fetch_add_explicit", ir.AtomicSub: "atomic_fetch_sub_explicit",
			ir.AtomicMin: "atomic_fetch_min_explicit", ir.AtomicMax: "atomic_fetch_max_explicit", ir.AtomicAnd: "atomic_fetch_and_explicit",
			ir.AtomicOr: "atomic_fetch_or_explicit", ir.AtomicXor: "atomic_fetch_xor_explicit", ir.AtomicExchange: "atomic_exchange_explicit"}[ir.AtomicKind(in.Kind)]
		f.set(in, name+"("+ap+", "+f.val(a[1])+", "+rel+")")
	case ir.OpAtomicLoad:
		f.set(in, "atomic_load_explicit("+ap+", "+rel+")")
	case ir.OpAtomicStore:
		f.ln("atomic_store_explicit(%s, %s, %s);", ap, f.val(a[1]), rel)
	case ir.OpAtomicCompEx:
		dst := f.declare(in)
		cmp := f.temp(in.Ty)
		f.ln("%s = %s;", cmp, f.val(a[1]))
		f.ln("%s = %s;", dst, cmp)
		f.ln("while (!atomic_compare_exchange_weak_explicit(%s, &%s, %s, %s, %s) && %s == %s) {}", ap, dst, f.val(a[2]), rel, rel, dst, cmp)
	}
}
