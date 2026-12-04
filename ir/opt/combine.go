package opt

import (
	"recursiveai.org/go/oneshader/ir"
)

// combine folds constants and applies exact algebraic identities to every function. It returns true when
// it changed something. Instructions it makes unused are left for dce.
func combine(m *ir.Module, f *ir.Func) bool {
	c := newFctx(f)
	repl := map[*ir.Inst]ir.Value{}
	changed := false
	for _, bi := range c.rpo {
		for _, in := range f.Blocks[bi].Insts {
			if in.Op != ir.OpPhi {
				for i, a := range in.Args {
					if x, ok := a.(*ir.Inst); ok {
						if _, hit := repl[x]; hit {
							in.Args[i] = resolve(repl, a)
						}
					}
				}
			}
			if v := simplify(m, in, repl); v != nil && v != ir.Value(in) {
				repl[in] = v
				changed = true
			}
		}
	}
	if len(repl) > 0 {
		replaceUses(f, repl)
	}
	return changed
}

// simplify returns a value that can replace in, or nil. It may also rewrite in place (returning nil)
// when a cheaper form of the same instruction exists; those rewrites count as changes through the
// returned in itself being unchanged only when nothing was rewritten.
func simplify(m *ir.Module, in *ir.Inst, repl map[*ir.Inst]ir.Value) ir.Value {
	a := in.Args
	switch in.Op {
	case ir.OpAdd, ir.OpSub, ir.OpMul, ir.OpDiv, ir.OpRem, ir.OpAnd, ir.OpOr, ir.OpXor, ir.OpShl, ir.OpShr:
		if v := foldBinary(m, in); v != nil {
			return v
		}
		if !in.Precise {
			return identity(m, in)
		}
	case ir.OpNeg, ir.OpNot:
		if v := foldUnary(m, in); v != nil {
			return v
		}
		if x, ok := a[0].(*ir.Inst); ok && x.Op == in.Op && x.Ty == in.Ty && !in.Precise {
			return x.Args[0]
		}
	case ir.OpEq, ir.OpNe, ir.OpLt, ir.OpLe, ir.OpGt, ir.OpGe:
		if v := foldCompare(m, in); v != nil {
			return v
		}
		if v := unsignedZeroCompare(m, in); v != nil {
			return v
		}
		if sameValue(a[0], a[1]) && a[0].Type().ScalarOf().Kind != ir.KFloat {
			if in.Op == ir.OpEq || in.Op == ir.OpLe || in.Op == ir.OpGe {
				return boolConst(m, in.Ty, true)
			}
			return boolConst(m, in.Ty, false)
		}
	case ir.OpSelect:
		if cc := constOf(a[0]); cc != nil {
			if bits, ok := components(cc); ok {
				if v, ok := splatBool(bits); ok {
					if v {
						return a[1]
					}
					return a[2]
				}
			}
		}
		if sameValue(a[1], a[2]) {
			return a[1]
		}
	case ir.OpConvert:
		if a[0].Type() == in.Ty {
			return a[0]
		}
		if v := foldConvert(m, in); v != nil {
			return v
		}
	case ir.OpBitcast:
		if a[0].Type() == in.Ty {
			return a[0]
		}
		if x, ok := a[0].(*ir.Inst); ok && x.Op == ir.OpBitcast && x.Args[0].Type() == in.Ty {
			return x.Args[0]
		}
		if v := foldBitcast(m, in); v != nil {
			return v
		}
	case ir.OpIntrinsic:
		return foldIntrinsic(m, in)
	case ir.OpExtract:
		return simplifyExtract(m, in)
	case ir.OpExtractDyn:
		if ix, ok := constIndex(a[1]); ok && a[0].Type().Kind == ir.KVector && ix >= 0 && ix < int64(a[0].Type().N) {
			in.Op, in.Args, in.Imm = ir.OpExtract, []ir.Value{a[0]}, []int64{ix}
			return simplifyExtract(m, in)
		}
	case ir.OpInsertDyn:
		if ix, ok := constIndex(a[2]); ok && a[0].Type().Kind == ir.KVector && ix >= 0 && ix < int64(a[0].Type().N) {
			in.Op, in.Args, in.Imm = ir.OpInsert, []ir.Value{a[0], a[1]}, []int64{ix}
		}
	case ir.OpPhi:
		var same ir.Value
		for _, x := range a {
			if x == ir.Value(in) {
				continue
			}
			if same == nil {
				same = x
				continue
			}
			if !sameValue(same, x) {
				return nil
			}
		}
		return same
	}
	return nil
}

func constIndex(v ir.Value) (int64, bool) {
	c := constOf(v)
	if c == nil || c.Kind != ir.ConstScalar || c.Ty.Kind != ir.KInt {
		return 0, false
	}
	return sext(c.Ty, c.Bits), true
}

func splatBool(bits []uint64) (bool, bool) {
	for _, b := range bits[1:] {
		if b != bits[0] {
			return false, false
		}
	}
	return bits[0] != 0, true
}

func boolConst(m *ir.Module, t *ir.Type, v bool) *ir.Const {
	n := t.Components()
	bits := make([]uint64, n)
	for i := range bits {
		bits[i] = b2u(v)
	}
	return mkConst(m, t, bits)
}

// operandBits reads a scalar or vector operand as n components, broadcasting a scalar.
func operandBits(v ir.Value, n int) ([]uint64, bool) {
	c := constOf(v)
	bits, ok := components(c)
	if !ok {
		return nil, false
	}
	if len(bits) == n {
		return bits, true
	}
	if len(bits) == 1 {
		out := make([]uint64, n)
		for i := range out {
			out[i] = bits[0]
		}
		return out, true
	}
	return nil, false
}

func scalarOrVec(t *ir.Type) bool { return t.IsScalar() || t.Kind == ir.KVector }

func foldBinary(m *ir.Module, in *ir.Inst) ir.Value {
	t := in.Ty
	if !scalarOrVec(t) {
		return nil
	}
	n := t.Components()
	x, ok1 := operandBits(in.Args[0], n)
	y, ok2 := operandBits(in.Args[1], n)
	if !ok1 || !ok2 {
		return nil
	}
	out := make([]uint64, n)
	for i := range out {
		r, ok := foldBinScalar(in.Op, t.ScalarOf(), x[i], y[i])
		if !ok {
			return nil
		}
		out[i] = r
	}
	return mkConst(m, t, out)
}

func foldUnary(m *ir.Module, in *ir.Inst) ir.Value {
	t := in.Ty
	if !scalarOrVec(t) {
		return nil
	}
	x, ok := operandBits(in.Args[0], t.Components())
	if !ok {
		return nil
	}
	out := make([]uint64, len(x))
	for i := range out {
		r, ok := foldUnaryScalar(in.Op, t.ScalarOf(), x[i])
		if !ok {
			return nil
		}
		out[i] = r
	}
	return mkConst(m, t, out)
}

func foldCompare(m *ir.Module, in *ir.Inst) ir.Value {
	ot := in.Args[0].Type()
	if !scalarOrVec(ot) {
		return nil
	}
	n := ot.Components()
	x, ok1 := operandBits(in.Args[0], n)
	y, ok2 := operandBits(in.Args[1], n)
	if !ok1 || !ok2 {
		return nil
	}
	out := make([]uint64, n)
	for i := range out {
		r, ok := foldCompareScalar(in.Op, ot.ScalarOf(), x[i], y[i])
		if !ok {
			return nil
		}
		out[i] = b2u(r)
	}
	return mkConst(m, in.Ty, out)
}

func foldConvert(m *ir.Module, in *ir.Inst) ir.Value {
	st := in.Args[0].Type()
	if !scalarOrVec(st) || !scalarOrVec(in.Ty) {
		return nil
	}
	x, ok := operandBits(in.Args[0], st.Components())
	if !ok {
		return nil
	}
	out := make([]uint64, len(x))
	for i := range out {
		r, ok := foldConvertScalar(st.ScalarOf(), in.Ty.ScalarOf(), x[i])
		if !ok {
			return nil
		}
		out[i] = r
	}
	return mkConst(m, in.Ty, out)
}

func foldBitcast(m *ir.Module, in *ir.Inst) ir.Value {
	st := in.Args[0].Type()
	if !scalarOrVec(st) || !scalarOrVec(in.Ty) || st.Components() != in.Ty.Components() || st.ScalarOf().Width != in.Ty.ScalarOf().Width {
		return nil
	}
	x, ok := operandBits(in.Args[0], st.Components())
	if !ok {
		return nil
	}
	return mkConst(m, in.Ty, x)
}

func foldIntrinsic(m *ir.Module, in *ir.Inst) ir.Value {
	k := ir.Intrinsic(in.Kind)
	t := in.Ty
	if !scalarOrVec(t) {
		return nil
	}
	want := 1
	switch k {
	case ir.IntrMin, ir.IntrMax:
		want = 2
	case ir.IntrClamp:
		want = 3
	case ir.IntrAbs, ir.IntrFloor, ir.IntrCeil, ir.IntrTrunc:
	default:
		return nil
	}
	if len(in.Args) != want {
		return nil
	}
	n := t.Components()
	cols := make([][]uint64, want)
	for i, a := range in.Args {
		if a.Type() != t {
			return nil
		}
		b, ok := operandBits(a, n)
		if !ok {
			return nil
		}
		cols[i] = b
	}
	out := make([]uint64, n)
	for i := range out {
		args := make([]uint64, want)
		for j := range args {
			args[j] = cols[j][i]
		}
		r, ok := foldIntrinsicScalar(k, t.ScalarOf(), args)
		if !ok {
			return nil
		}
		out[i] = r
	}
	return mkConst(m, t, out)
}

// identity applies identities that hold exactly for the operand type.
func identity(m *ir.Module, in *ir.Inst) ir.Value {
	t := in.Ty
	if !scalarOrVec(t) {
		return nil
	}
	st := t.ScalarOf()
	x, y := in.Args[0], in.Args[1]
	cx, cy := constOf(x), constOf(y)
	var sx, sy uint64
	var hx, hy bool
	if cx != nil {
		sx, hx = splat(cx)
	}
	if cy != nil {
		sy, hy = splat(cy)
	}
	zero := func() ir.Value { return m.Null(t) }
	same := func(v ir.Value) bool { return v.Type() == t }
	switch st.Kind {
	case ir.KInt:
		switch in.Op {
		case ir.OpAdd:
			if hy && sy == 0 && same(x) {
				return x
			}
			if hx && sx == 0 && same(y) {
				return y
			}
		case ir.OpSub:
			if hy && sy == 0 && same(x) {
				return x
			}
			if sameValue(x, y) {
				return zero()
			}
		case ir.OpMul:
			if hy && sy == 1 && same(x) {
				return x
			}
			if hx && sx == 1 && same(y) {
				return y
			}
			if (hy && sy == 0) || (hx && sx == 0) {
				return zero()
			}
		case ir.OpDiv:
			if hy && sy == 1 && same(x) {
				return x
			}
		case ir.OpAnd:
			if (hy && sy == 0) || (hx && sx == 0) {
				return zero()
			}
			if hy && sy == allOnes(st) && same(x) {
				return x
			}
			if hx && sx == allOnes(st) && same(y) {
				return y
			}
			if x == y {
				return x
			}
		case ir.OpOr:
			if hy && sy == 0 && same(x) {
				return x
			}
			if hx && sx == 0 && same(y) {
				return y
			}
			if (hy && sy == allOnes(st)) || (hx && sx == allOnes(st)) {
				return mkConst(m, t, filled(t, allOnes(st)))
			}
			if x == y {
				return x
			}
		case ir.OpXor:
			if hy && sy == 0 && same(x) {
				return x
			}
			if hx && sx == 0 && same(y) {
				return y
			}
			if x == y {
				return zero()
			}
		case ir.OpShl, ir.OpShr:
			if hy && sy == 0 && same(x) {
				return x
			}
		}
	case ir.KBool:
		switch in.Op {
		case ir.OpAnd:
			if hy && sy == 1 && same(x) {
				return x
			}
			if hx && sx == 1 && same(y) {
				return y
			}
			if (hy && sy == 0) || (hx && sx == 0) {
				return zero()
			}
		case ir.OpOr:
			if hy && sy == 0 && same(x) {
				return x
			}
			if hx && sx == 0 && same(y) {
				return y
			}
			if (hy && sy == 1) || (hx && sx == 1) {
				return mkConst(m, t, filled(t, 1))
			}
		case ir.OpXor:
			if hy && sy == 0 && same(x) {
				return x
			}
			if hx && sx == 0 && same(y) {
				return y
			}
		}
	case ir.KFloat:
		one, negZero := uint64(0), uint64(0)
		switch {
		case st.BF16:
			return nil
		case st.Width == 32:
			one, negZero = 0x3f800000, 0x80000000
		case st.Width == 64:
			one, negZero = 0x3ff0000000000000, 1<<63
		default:
			return nil
		}
		switch in.Op {
		case ir.OpMul:
			if hy && sy == one && same(x) {
				return x
			}
			if hx && sx == one && same(y) {
				return y
			}
		case ir.OpDiv:
			if hy && sy == one && same(x) {
				return x
			}
		case ir.OpSub:
			if hy && sy == 0 && same(x) {
				return x
			}
		case ir.OpAdd:
			if hy && sy == negZero && same(x) {
				return x
			}
			if hx && sx == negZero && same(y) {
				return y
			}
		}
	}
	return nil
}

func filled(t *ir.Type, v uint64) []uint64 {
	out := make([]uint64, t.Components())
	for i := range out {
		out[i] = v
	}
	return out
}

// simplifyExtract resolves an extract from a constant, an insert or a construct.
func simplifyExtract(m *ir.Module, in *ir.Inst) ir.Value {
	agg := in.Args[0]
	path := in.Imm
	if c := constOf(agg); c != nil {
		cur := c
		for _, ix := range path {
			switch cur.Kind {
			case ir.ConstComposite:
				if ix < 0 || ix >= int64(len(cur.Elems)) {
					return nil
				}
				cur = cur.Elems[ix]
			default:
				cur = nil
			}
			if cur == nil {
				break
			}
		}
		switch {
		case cur != nil && cur.Ty == in.Ty:
			return cur
		case c.Kind == ir.ConstNull:
			return m.Null(in.Ty)
		case c.Kind == ir.ConstUndef:
			return m.Undef(in.Ty)
		}
		return nil
	}
	src, ok := agg.(*ir.Inst)
	if !ok {
		return nil
	}
	switch src.Op {
	case ir.OpInsert:
		ip := src.Imm
		if equalPath(ip, path) {
			if src.Args[1].Type() == in.Ty {
				return src.Args[1]
			}
			return nil
		}
		if !prefixOf(ip, path) && !prefixOf(path, ip) {
			in.Args = []ir.Value{src.Args[0]}
			return nil
		}
	case ir.OpConstruct:
		return extractFromConstruct(m, in, src)
	}
	return nil
}

func equalPath(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func prefixOf(p, q []int64) bool {
	if len(p) > len(q) {
		return false
	}
	for i := range p {
		if p[i] != q[i] {
			return false
		}
	}
	return true
}

func extractFromConstruct(m *ir.Module, in, src *ir.Inst) ir.Value {
	t := src.Ty
	path := in.Imm
	ix := path[0]
	switch t.Kind {
	case ir.KStruct, ir.KArray:
		if len(src.Args) == 0 || ix < 0 || ix >= int64(len(src.Args)) || src.Args[ix].Type() != elemTypeOf(t, ix) {
			return nil
		}
		return finishExtract(in, src.Args[ix], path[1:])
	case ir.KVector:
		if len(path) != 1 {
			return nil
		}
		if len(src.Args) == 1 && src.Args[0].Type().IsScalar() {
			return src.Args[0]
		}
		off := ix
		for _, a := range src.Args {
			n := int64(a.Type().Components())
			if off < n {
				if a.Type().IsScalar() {
					return a
				}
				in.Args = []ir.Value{a}
				in.Imm = []int64{off}
				return nil
			}
			off -= n
		}
	case ir.KMatrix:
		rows := t.Rows
		rt := m.Types.RowType(t)
		if len(src.Args) == rows && src.Args[0].Type() == rt {
			if ix >= 0 && ix < int64(rows) {
				return finishExtract(in, src.Args[ix], path[1:])
			}
		}
		if len(src.Args) == rows*t.Cols && len(path) == 2 && path[1] >= 0 && path[1] < int64(t.Cols) && ix >= 0 && ix < int64(rows) {
			a := src.Args[int(ix)*t.Cols+int(path[1])]
			if a.Type() == in.Ty {
				return a
			}
		}
	}
	return nil
}

func elemTypeOf(t *ir.Type, ix int64) *ir.Type {
	switch t.Kind {
	case ir.KStruct:
		if ix >= 0 && ix < int64(len(t.Fields)) {
			return t.Fields[ix].Type
		}
	case ir.KArray:
		return t.Elem
	}
	return nil
}

// finishExtract returns v when the rest of the path is empty, otherwise narrows the extract in place.
func finishExtract(in *ir.Inst, v ir.Value, rest []int64) ir.Value {
	if len(rest) == 0 {
		if v.Type() == in.Ty {
			return v
		}
		return nil
	}
	in.Args = []ir.Value{v}
	in.Imm = append([]int64(nil), rest...)
	return nil
}

// unsignedZeroCompare folds comparisons against zero that unsigned integers decide by themselves: x < 0
// and 0 > x are false, x >= 0 and 0 <= x are true.
func unsignedZeroCompare(m *ir.Module, in *ir.Inst) ir.Value {
	t := in.Args[0].Type()
	if st := t.ScalarOf(); st.Kind != ir.KInt || st.Signed || !scalarOrVec(t) {
		return nil
	}
	zero := func(v ir.Value) bool {
		c := constOf(v)
		if c == nil {
			return false
		}
		b, ok := splat(c)
		return ok && b == 0
	}
	switch {
	case in.Op == ir.OpLt && zero(in.Args[1]), in.Op == ir.OpGt && zero(in.Args[0]):
		return boolConst(m, in.Ty, false)
	case in.Op == ir.OpGe && zero(in.Args[1]), in.Op == ir.OpLe && zero(in.Args[0]):
		return boolConst(m, in.Ty, true)
	}
	return nil
}
