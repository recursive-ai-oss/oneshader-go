package ir

import "fmt"

// RowType returns the type of one HLSL row of a matrix: a vector of Cols elements, or the scalar when
// there is a single column.
func (ts *Types) RowType(m *Type) *Type {
	if m.Cols == 1 {
		return m.Elem
	}
	return ts.Vector(m.Elem, m.Cols)
}

// shaped returns a type with the same component count as like but the scalar type s: a scalar for a
// scalar like, a vector for a vector.
func (ts *Types) shaped(like, s *Type) *Type {
	if like.Kind == KVector {
		return ts.Vector(s, like.N)
	}
	return s
}

// indexOf returns the type reached by indexing t with one index (constant for structs, with idx its
// value; ok false when out of range), as used by access chains, extract and insert.
func (ts *Types) indexInto(t *Type, idx int64, constant bool) (*Type, error) {
	switch t.Kind {
	case KStruct:
		if !constant {
			return nil, fmt.Errorf("struct member index must be a constant")
		}
		if idx < 0 || idx >= int64(len(t.Fields)) {
			return nil, fmt.Errorf("struct member index %d out of range (%d members)", idx, len(t.Fields))
		}
		return t.Fields[idx].Type, nil
	case KArray:
		if constant && t.N > 0 && (idx < 0 || idx >= int64(t.N)) {
			return nil, fmt.Errorf("array index %d out of range (%d elements)", idx, t.N)
		}
		return t.Elem, nil
	case KVector:
		if constant && (idx < 0 || idx >= int64(t.N)) {
			return nil, fmt.Errorf("vector index %d out of range (%d components)", idx, t.N)
		}
		return t.Elem, nil
	case KMatrix:
		if constant && (idx < 0 || idx >= int64(t.Rows)) {
			return nil, fmt.Errorf("matrix row %d out of range (%d rows)", idx, t.Rows)
		}
		return ts.RowType(t), nil
	case KCoop:
		// An element of a cooperative matrix, addressed by its per-invocation index.
		return t.Elem, nil
	}
	return nil, fmt.Errorf("cannot index into %s", t)
}

func constInt(v Value) (int64, bool) {
	c, ok := v.(*Const)
	if !ok || c.Kind != ConstScalar || c.Ty.Kind != KInt {
		return 0, false
	}
	if c.Ty.Signed {
		shift := uint(64 - c.Ty.Width)
		return int64(c.Bits<<shift) >> shift, true
	}
	return int64(c.Bits), true
}

func isIntScalar(t *Type) bool { return t.Kind == KInt }

func isNumericElem(t *Type) bool {
	s := t.ScalarOf()
	return s.Kind == KInt || s.Kind == KFloat
}

func scalarOrVector(t *Type) bool { return t.Kind == KVector || t.IsScalar() }

// Infer returns the result type an instruction must have, from its opcode, operands and immediates.
// For opcodes whose type cannot be derived (Alloca, Convert, Bitcast, Construct, Phi, CoopLoad,
// TexQuerySize) it checks the declared in.Ty for legality and returns it. The same code serves the
// builder and the verifier, so they cannot disagree. A void result is the module's Void type.
func (m *Module) Infer(in *Inst) (*Type, error) {
	ts := m.Types
	a := in.Args
	for i, v := range a {
		if nilValue(v) || v.Type() == nil {
			return nil, fmt.Errorf("%s operand %d is nil or untyped", in.Op, i)
		}
	}
	need := func(n int) error {
		if len(a) != n {
			return fmt.Errorf("%s takes %d operands, has %d", in.Op, n, len(a))
		}
		for i, v := range a {
			if v == nil || v.Type() == nil {
				return fmt.Errorf("%s operand %d is missing", in.Op, i)
			}
		}
		return nil
	}
	switch in.Op {
	case OpAlloca:
		if err := need(0); err != nil {
			return nil, err
		}
		t := in.Ty
		if t == nil || t.Kind != KPointer || t.Space != SpaceFunction {
			return nil, fmt.Errorf("alloca must have a pointer type in the function space")
		}
		if t.Elem.Kind == KImage || t.Elem.Kind == KSampler || (t.Elem.Kind == KArray && t.Elem.N == 0) {
			return nil, fmt.Errorf("alloca of %s is not allowed", t.Elem)
		}
		return t, nil
	case OpLoad:
		if err := need(1); err != nil {
			return nil, err
		}
		p := a[0].Type()
		if p.Kind != KPointer {
			return nil, fmt.Errorf("load operand is %s, not a pointer", p)
		}
		if k := p.Elem.Kind; k == KImage || k == KSampler || (k == KArray && p.Elem.N == 0) {
			return nil, fmt.Errorf("cannot load a %s", p.Elem)
		}
		return p.Elem.Plain(), nil
	case OpStore:
		if err := need(2); err != nil {
			return nil, err
		}
		p := a[0].Type()
		if p.Kind != KPointer {
			return nil, fmt.Errorf("store target is %s, not a pointer", p)
		}
		if p.Space == SpaceUniformConstant || p.Space == SpaceInput {
			return nil, fmt.Errorf("cannot store through a pointer in the %s space", p.Space)
		}
		if a[1].Type() != p.Elem.Plain() {
			return nil, fmt.Errorf("store of %s into pointer to %s", a[1].Type(), p.Elem.Plain())
		}
		return ts.Void, nil
	case OpAccessChain:
		if len(a) < 1 {
			return nil, fmt.Errorf("chain needs a base pointer")
		}
		if a[0].Type().Kind != KPointer {
			return nil, fmt.Errorf("chain base is %s, not a pointer", a[0].Type())
		}
		if len(a) == 1 {
			return nil, fmt.Errorf("chain needs at least one index")
		}
		cur := a[0].Type().Elem
		for i, ix := range a[1:] {
			if ix == nil || ix.Type() == nil || !isIntScalar(ix.Type()) {
				return nil, fmt.Errorf("chain index %d must be an integer scalar", i)
			}
			v, isC := constInt(ix)
			nt, err := ts.indexInto(cur, v, isC)
			if err != nil {
				return nil, fmt.Errorf("chain index %d: %v", i, err)
			}
			cur = nt
		}
		return ts.Pointer(a[0].Type().Space, cur), nil
	case OpAdd, OpSub, OpDiv, OpRem, OpMul:
		if err := need(2); err != nil {
			return nil, err
		}
		x, y := a[0].Type(), a[1].Type()
		if in.Op == OpMul && x != y {
			switch {
			case x.Kind == KVector && y == x.Elem && isNumericElem(x):
				return x, nil
			case y.Kind == KVector && x == y.Elem && isNumericElem(y):
				return y, nil
			case x.Kind == KMatrix && y == x.Elem:
				return x, nil
			case y.Kind == KMatrix && x == y.Elem:
				return y, nil
			}
		}
		if x != y {
			return nil, fmt.Errorf("%s operands differ: %s and %s", in.Op, x, y)
		}
		if x.Kind == KMatrix || x.Kind == KCoop {
			if !x.IsFloat() && x.Kind == KMatrix || in.Op == OpRem && x.Kind == KMatrix {
				return nil, fmt.Errorf("%s is not defined on %s", in.Op, x)
			}
			return x, nil
		}
		if !scalarOrVector(x) || !isNumericElem(x) {
			return nil, fmt.Errorf("%s needs numeric operands, has %s", in.Op, x)
		}
		return x, nil
	case OpNeg:
		if err := need(1); err != nil {
			return nil, err
		}
		x := a[0].Type()
		if !(scalarOrVector(x) || x.Kind == KMatrix || x.Kind == KCoop) || !isNumericElem(x) {
			return nil, fmt.Errorf("neg needs a numeric operand, has %s", x)
		}
		return x, nil
	case OpAnd, OpOr, OpXor:
		if err := need(2); err != nil {
			return nil, err
		}
		x := a[0].Type()
		if x != a[1].Type() || !scalarOrVector(x) || x.ScalarOf().Kind == KFloat {
			return nil, fmt.Errorf("%s needs two integer or bool operands of one type, has %s and %s", in.Op, x, a[1].Type())
		}
		return x, nil
	case OpNot:
		if err := need(1); err != nil {
			return nil, err
		}
		x := a[0].Type()
		if !scalarOrVector(x) || x.ScalarOf().Kind == KFloat {
			return nil, fmt.Errorf("not needs an integer or bool operand, has %s", x)
		}
		return x, nil
	case OpShl, OpShr:
		if err := need(2); err != nil {
			return nil, err
		}
		x := a[0].Type()
		if x != a[1].Type() || !scalarOrVector(x) || x.ScalarOf().Kind != KInt {
			return nil, fmt.Errorf("%s needs two integer operands of one type, has %s and %s", in.Op, x, a[1].Type())
		}
		return x, nil
	case OpMatMul:
		if err := need(2); err != nil {
			return nil, err
		}
		x, y := a[0].Type(), a[1].Type()
		bad := func() (*Type, error) {
			return nil, fmt.Errorf("matmul of %s and %s is not defined (shapes must agree and every dimension must be at least 2)", x, y)
		}
		switch {
		case x.Kind == KMatrix && y.Kind == KMatrix:
			if x.Elem != y.Elem || x.Cols != y.Rows || x.Rows < 2 || x.Cols < 2 || y.Cols < 2 {
				return bad()
			}
			return ts.Matrix(x.Elem, x.Rows, y.Cols), nil
		case x.Kind == KMatrix && y.Kind == KVector:
			if x.Elem != y.Elem || x.Cols != y.N || x.Rows < 2 || x.Cols < 2 {
				return bad()
			}
			return ts.Vector(x.Elem, x.Rows), nil
		case x.Kind == KVector && y.Kind == KMatrix:
			if x.Elem != y.Elem || x.N != y.Rows || y.Rows < 2 || y.Cols < 2 {
				return bad()
			}
			return ts.Vector(x.Elem, y.Cols), nil
		}
		return bad()
	case OpTranspose:
		if err := need(1); err != nil {
			return nil, err
		}
		x := a[0].Type()
		if x.Kind != KMatrix || x.Rows < 2 || x.Cols < 2 {
			return nil, fmt.Errorf("transpose needs a matrix with both dimensions at least 2, has %s", x)
		}
		return ts.Matrix(x.Elem, x.Cols, x.Rows), nil
	case OpDot:
		if err := need(2); err != nil {
			return nil, err
		}
		x := a[0].Type()
		if x != a[1].Type() || x.Kind != KVector || !x.IsFloat() {
			return nil, fmt.Errorf("dot needs two float vectors of one type, has %s and %s", x, a[1].Type())
		}
		return x.Elem, nil
	case OpEq, OpNe, OpLt, OpLe, OpGt, OpGe:
		if err := need(2); err != nil {
			return nil, err
		}
		x := a[0].Type()
		if x != a[1].Type() || !scalarOrVector(x) {
			return nil, fmt.Errorf("%s needs two scalar or vector operands of one type, has %s and %s", in.Op, x, a[1].Type())
		}
		if x.IsBool() && in.Op != OpEq && in.Op != OpNe {
			return nil, fmt.Errorf("%s is not defined on bool", in.Op)
		}
		return ts.shaped(x, ts.Bool), nil
	case OpSelect:
		if err := need(3); err != nil {
			return nil, err
		}
		c, x := a[0].Type(), a[1].Type()
		if x != a[2].Type() || !scalarOrVector(x) {
			return nil, fmt.Errorf("select arms must be scalars or vectors of one type, have %s and %s", x, a[2].Type())
		}
		if !c.IsBool() || (c.Kind == KVector && (x.Kind != KVector || x.N != c.N)) {
			return nil, fmt.Errorf("select condition %s does not fit %s", c, x)
		}
		return x, nil
	case OpAny, OpAll:
		if err := need(1); err != nil {
			return nil, err
		}
		if x := a[0].Type(); x.Kind != KVector || !x.IsBool() {
			return nil, fmt.Errorf("%s needs a bool vector, has %s", in.Op, x)
		}
		return ts.Bool, nil
	case OpConvert:
		if err := need(1); err != nil {
			return nil, err
		}
		s, d := a[0].Type(), in.Ty
		if d == nil || !scalarOrVector(s) || !scalarOrVector(d) || s.Components() != d.Components() {
			return nil, fmt.Errorf("convert between %s and %v needs scalars or vectors of equal size", s, d)
		}
		if d.ScalarOf().BF16 && s.ScalarOf().Kind != KFloat || s.ScalarOf().BF16 && d.ScalarOf().Kind != KFloat {
			return nil, fmt.Errorf("bf16 converts only to and from other floats")
		}
		return d, nil
	case OpBitcast:
		if err := need(1); err != nil {
			return nil, err
		}
		s, d := a[0].Type(), in.Ty
		if d == nil || !scalarOrVector(s) || !scalarOrVector(d) || s.IsBool() || d.IsBool() ||
			s.Components()*s.ScalarOf().Width != d.Components()*d.ScalarOf().Width {
			return nil, fmt.Errorf("bitcast between %s and %v needs numeric types of equal bit size", s, d)
		}
		return d, nil
	case OpConstruct:
		return m.inferConstruct(in)
	case OpExtract, OpInsert:
		want := 1
		if in.Op == OpInsert {
			want = 2
		}
		if err := need(want); err != nil {
			return nil, err
		}
		if len(in.Imm) == 0 {
			return nil, fmt.Errorf("%s needs at least one index", in.Op)
		}
		cur := a[0].Type()
		for _, ix := range in.Imm {
			nt, err := ts.indexInto(cur, ix, true)
			if err != nil {
				return nil, err
			}
			cur = nt
		}
		if in.Op == OpInsert {
			if a[1].Type() != cur {
				return nil, fmt.Errorf("insert of %s into a slot of type %s", a[1].Type(), cur)
			}
			return a[0].Type(), nil
		}
		return cur, nil
	case OpExtractDyn:
		if err := need(2); err != nil {
			return nil, err
		}
		if a[0].Type().Kind != KVector || !isIntScalar(a[1].Type()) {
			return nil, fmt.Errorf("extractdyn needs a vector and an integer index")
		}
		return a[0].Type().Elem, nil
	case OpInsertDyn:
		if err := need(3); err != nil {
			return nil, err
		}
		if v := a[0].Type(); v.Kind != KVector || a[1].Type() != v.Elem || !isIntScalar(a[2].Type()) {
			return nil, fmt.Errorf("insertdyn needs a vector, a scalar of its element type and an integer index")
		}
		return a[0].Type(), nil
	case OpShuffle:
		if err := need(2); err != nil {
			return nil, err
		}
		x, y := a[0].Type(), a[1].Type()
		if x.Kind != KVector || y.Kind != KVector || x.Elem != y.Elem {
			return nil, fmt.Errorf("shuffle needs two vectors with one element type")
		}
		if len(in.Imm) < 2 || len(in.Imm) > 4 {
			return nil, fmt.Errorf("shuffle makes a vector of 2 to 4 components, has %d indices", len(in.Imm))
		}
		for _, ix := range in.Imm {
			if ix < -1 || ix >= int64(x.N+y.N) {
				return nil, fmt.Errorf("shuffle index %d out of range", ix)
			}
		}
		return ts.Vector(x.Elem, len(in.Imm)), nil
	case OpCall:
		if in.Callee == nil {
			return nil, fmt.Errorf("call has no callee")
		}
		c := in.Callee
		if len(a) != len(c.Params) {
			return nil, fmt.Errorf("call to @%s passes %d operands for %d parameters", c.Name, len(a), len(c.Params))
		}
		for i, v := range a {
			if v == nil || v.Type() != c.Params[i].Ty {
				return nil, fmt.Errorf("call to @%s: operand %d has type %v, parameter wants %s", c.Name, i, typeOf(v), c.Params[i].Ty)
			}
		}
		return c.Ret, nil
	case OpIntrinsic:
		return m.inferIntrinsic(in)
	case OpDerivative:
		if err := need(1); err != nil {
			return nil, err
		}
		if Deriv(in.Kind) >= numDerivs || !scalarOrVector(a[0].Type()) || !a[0].Type().IsFloat() {
			return nil, fmt.Errorf("derivative needs a float scalar or vector")
		}
		return a[0].Type(), nil
	case OpAtomic, OpAtomicCompEx, OpAtomicLoad, OpAtomicStore:
		return m.inferAtomic(in)
	case OpBarrier:
		if err := need(0); err != nil {
			return nil, err
		}
		if len(in.Imm) != 1 || in.Imm[0] <= 0 || in.Imm[0] > int64(barrierAll) {
			return nil, fmt.Errorf("barrier needs one flags immediate in 1..%d", int64(barrierAll))
		}
		return ts.Void, nil
	case OpWave:
		return m.inferWave(in)
	case OpTexSample, OpTexSampleBias, OpTexSampleLevel, OpTexSampleGrad, OpTexSampleCmp, OpTexSampleCmpLvl0, OpTexGather,
		OpTexLoad, OpTexStore, OpTexQuerySize, OpTexQueryLevels, OpTexQuerySamples,
		OpTexGatherCmp, OpTexQueryLod, OpTexAtomic, OpTexAtomicCompEx:
		return m.inferTex(in)
	case OpBufferLength:
		if len(a) != 1 || a[0] == nil || a[0].Type() == nil {
			return nil, fmt.Errorf("bufferlength takes one pointer")
		}
		pt := a[0].Type()
		if pt.Kind != KPointer || pt.Space != SpaceStorage || pt.Elem.Kind != KStruct || len(pt.Elem.Fields) == 0 {
			return nil, fmt.Errorf("bufferlength needs a pointer to a storage block, has %s", pt)
		}
		if last := pt.Elem.Fields[len(pt.Elem.Fields)-1].Type; last.Kind != KArray || last.N != 0 {
			return nil, fmt.Errorf("bufferlength needs a block ending in a runtime array")
		}
		return ts.U32, nil
	case OpCoopLoad, OpCoopStore, OpCoopMulAdd, OpCoopLength:
		return m.inferCoop(in)
	case OpPhi:
		t := in.Ty
		if t == nil || t.Kind == KVoid || len(a) == 0 || len(a) != len(in.Targets) {
			return nil, fmt.Errorf("phi needs a type and one incoming value per predecessor")
		}
		for i, v := range a {
			if v == nil || v.Type() != t {
				return nil, fmt.Errorf("phi incoming %d has type %v, phi is %s", i, typeOf(v), t)
			}
		}
		return t, nil
	case OpBr:
		if len(a) != 0 || len(in.Targets) != 1 {
			return nil, fmt.Errorf("br takes one target and no operands")
		}
		return ts.Void, nil
	case OpCondBr:
		if len(a) != 1 || len(in.Targets) != 2 || a[0] == nil || a[0].Type() != ts.Bool {
			return nil, fmt.Errorf("condbr takes a bool condition and two targets")
		}
		return ts.Void, nil
	case OpSwitch:
		if len(a) != 1 || a[0] == nil || !isIntScalar(a[0].Type()) || len(in.Targets) < 1 || len(in.Imm) != len(in.Targets)-1 {
			return nil, fmt.Errorf("switch takes an integer selector, a default target and one target per case value")
		}
		seen := map[int64]bool{}
		for _, c := range in.Imm {
			if seen[c] {
				return nil, fmt.Errorf("switch case value %d repeats", c)
			}
			seen[c] = true
		}
		return ts.Void, nil
	case OpRet:
		if len(a) > 1 {
			return nil, fmt.Errorf("ret takes at most one operand")
		}
		return ts.Void, nil
	case OpKill, OpUnreachable:
		if len(a) != 0 {
			return nil, fmt.Errorf("%s takes no operands", in.Op)
		}
		return ts.Void, nil
	}
	return nil, fmt.Errorf("unknown opcode %d", in.Op)
}

func typeOf(v Value) any {
	if v == nil {
		return "<nil>"
	}
	if t := v.Type(); t != nil {
		return t
	}
	return "<nil>"
}

func (m *Module) inferConstruct(in *Inst) (*Type, error) {
	ts := m.Types
	t := in.Ty
	if t == nil || t.bad() {
		return nil, fmt.Errorf("construct needs a result type")
	}
	if t != t.Plain() {
		return nil, fmt.Errorf("construct cannot make the laid-out type %s; use its plain twin", t)
	}
	for i, v := range in.Args {
		if v == nil || v.Type() == nil {
			return nil, fmt.Errorf("construct operand %d is missing", i)
		}
	}
	a := in.Args
	switch t.Kind {
	case KVector:
		n := 0
		for _, v := range a {
			vt := v.Type()
			if vt.Kind == KVector && vt.Elem == t.Elem {
				n += vt.N
			} else if vt == t.Elem {
				n++
			} else {
				return nil, fmt.Errorf("construct %s: operand of type %s", t, vt)
			}
		}
		if n != t.N && !(len(a) == 1 && a[0].Type() == t.Elem) {
			return nil, fmt.Errorf("construct %s: operands supply %d components", t, n)
		}
	case KMatrix:
		row := ts.RowType(t)
		switch {
		case len(a) == t.Rows && allType(a, row):
		case len(a) == t.Rows*t.Cols && allType(a, t.Elem):
		default:
			return nil, fmt.Errorf("construct %s needs %d rows of %s or %d scalars", t, t.Rows, row, t.Rows*t.Cols)
		}
	case KArray:
		if t.N == 0 || len(a) != t.N || !allType(a, t.Elem) {
			return nil, fmt.Errorf("construct %s needs %d elements of %s", t, t.N, t.Elem)
		}
	case KStruct:
		if len(a) != len(t.Fields) {
			return nil, fmt.Errorf("construct %s needs %d members, has %d", t, len(t.Fields), len(a))
		}
		for i, f := range t.Fields {
			if a[i].Type() != f.Type {
				return nil, fmt.Errorf("construct %s member %d: operand %s, member %s", t, i, a[i].Type(), f.Type)
			}
		}
	case KCoop:
		if len(a) != 1 || a[0].Type() != t.Elem {
			return nil, fmt.Errorf("construct %s takes one %s to splat", t, t.Elem)
		}
	default:
		return nil, fmt.Errorf("cannot construct %s", t)
	}
	return t, nil
}

func allType(a []Value, t *Type) bool {
	for _, v := range a {
		if v.Type() != t {
			return false
		}
	}
	return true
}

func (m *Module) inferIntrinsic(in *Inst) (*Type, error) {
	ts := m.Types
	a := in.Args
	k := Intrinsic(in.Kind)
	if k >= numIntrinsics {
		return nil, fmt.Errorf("unknown intrinsic %d", in.Kind)
	}
	if len(a) != int(intrArity[k]) {
		return nil, fmt.Errorf("%s takes %d operands, has %d", k, intrArity[k], len(a))
	}
	for i, v := range a {
		if v == nil || v.Type() == nil {
			return nil, fmt.Errorf("%s operand %d is missing", k, i)
		}
	}
	x := a[0].Type()
	if k != IntrDeterminant && k != IntrInverse && !scalarOrVector(x) {
		return nil, fmt.Errorf("%s needs scalar or vector operands, has %s", k, x)
	}
	floatArg := func() error {
		if !x.IsFloat() || x.Kind == KMatrix {
			return fmt.Errorf("%s needs float operands, has %s", k, x)
		}
		return nil
	}
	same := func() error {
		for _, v := range a[1:] {
			if v.Type() != x {
				return fmt.Errorf("%s operands differ: %s and %s", k, x, v.Type())
			}
		}
		return nil
	}
	switch k {
	case IntrAbs, IntrSign:
		if x.ScalarOf().Kind == KBool {
			return nil, fmt.Errorf("%s is not defined on bool", k)
		}
		return x, nil
	case IntrMin, IntrMax, IntrClamp:
		if x.ScalarOf().Kind == KBool {
			return nil, fmt.Errorf("%s is not defined on bool", k)
		}
		return x, same()
	case IntrFloor, IntrCeil, IntrRound, IntrTrunc, IntrFract, IntrSqrt, IntrRsqrt, IntrExp, IntrExp2, IntrLog, IntrLog2, IntrSin, IntrCos, IntrTan,
		IntrAsin, IntrAcos, IntrAtan, IntrSinh, IntrCosh, IntrTanh, IntrRadians, IntrDegrees, IntrNormalize:
		if err := floatArg(); err != nil {
			return nil, err
		}
		return x, nil
	case IntrPow, IntrAtan2, IntrStep, IntrLerp, IntrSmoothstep, IntrFma, IntrFaceForward, IntrReflect:
		if err := floatArg(); err != nil {
			return nil, err
		}
		return x, same()
	case IntrRefract:
		if err := floatArg(); err != nil {
			return nil, err
		}
		if x.Kind != KVector || a[1].Type() != x || a[2].Type() != x.Elem {
			return nil, fmt.Errorf("refract needs two float vectors of one type and a scalar index of refraction")
		}
		return x, nil
	case IntrLength:
		if err := floatArg(); err != nil {
			return nil, err
		}
		return x.ScalarOf(), nil
	case IntrDistance:
		if err := floatArg(); err != nil {
			return nil, err
		}
		return x.ScalarOf(), same()
	case IntrCross:
		if x.Kind != KVector || x.N != 3 || !x.IsFloat() {
			return nil, fmt.Errorf("cross needs float vectors of 3 components")
		}
		return x, same()
	case IntrDeterminant, IntrInverse:
		if x.Kind != KMatrix || x.Rows != x.Cols || x.Rows < 2 {
			return nil, fmt.Errorf("%s needs a square matrix, has %s", k, x)
		}
		if k == IntrDeterminant {
			return x.Elem, nil
		}
		return x, nil
	case IntrIsNan, IntrIsInf:
		if err := floatArg(); err != nil {
			return nil, err
		}
		return ts.shaped(x, ts.Bool), nil
	case IntrCountBits, IntrReverseBits, IntrFirstBitLow, IntrFirstBitHigh:
		if x.ScalarOf().Kind != KInt || x.ScalarOf().Width != 32 {
			return nil, fmt.Errorf("%s needs 32-bit integer operands, has %s", k, x)
		}
		return x, nil
	case IntrDot4AddI8Packed, IntrDot4AddU8Packed:
		acc := ts.I32
		if k == IntrDot4AddU8Packed {
			acc = ts.U32
		}
		if a[0].Type() != ts.U32 || a[1].Type() != ts.U32 || a[2].Type() != acc {
			return nil, fmt.Errorf("%s needs (u32, u32, %s)", k, acc)
		}
		return acc, nil
	case IntrPackHalf2x16:
		if x != ts.Vector(ts.F32, 2) {
			return nil, fmt.Errorf("packhalf2x16 needs vec(f32,2)")
		}
		return ts.U32, nil
	case IntrUnpackHalf2x16:
		if x != ts.U32 {
			return nil, fmt.Errorf("unpackhalf2x16 needs u32")
		}
		return ts.Vector(ts.F32, 2), nil
	}
	return nil, fmt.Errorf("unknown intrinsic %d", in.Kind)
}

func (m *Module) inferAtomic(in *Inst) (*Type, error) {
	ts := m.Types
	a := in.Args
	want := map[Op]int{OpAtomic: 2, OpAtomicCompEx: 3, OpAtomicLoad: 1, OpAtomicStore: 2}[in.Op]
	if len(a) != want {
		return nil, fmt.Errorf("%s takes %d operands, has %d", in.Op, want, len(a))
	}
	for i, v := range a {
		if v == nil || v.Type() == nil {
			return nil, fmt.Errorf("%s operand %d is missing", in.Op, i)
		}
	}
	p := a[0].Type()
	if wide := in.WideAtomic(); wide {
		// A 64-bit atomic on the pair of 32-bit words at a byte-address buffer's word index (Imm[0] = 2): the
		// pointer is to the first word, the operands and the result are 64-bit.
		if in.Op != OpAtomic && in.Op != OpAtomicCompEx {
			return nil, fmt.Errorf("%s has no 64-bit word-pair form", in.Op)
		}
		if p.Kind != KPointer || p.Elem.Kind != KInt || p.Elem.Width != 32 || p.Space != SpaceStorage {
			return nil, fmt.Errorf("a 64-bit word-pair %s needs a pointer to a 32-bit integer in a storage buffer, has %s", in.Op, p)
		}
		w := a[1].Type()
		if w.Kind != KInt || w.Width != 64 {
			return nil, fmt.Errorf("a 64-bit word-pair %s needs 64-bit integer operands, has %s", in.Op, w)
		}
		for _, v := range a[1:] {
			if v.Type() != w {
				return nil, fmt.Errorf("%s operand of type %s, target is %s", in.Op, v.Type(), w)
			}
		}
		if in.Op == OpAtomic && AtomicKind(in.Kind) >= numAtomics {
			return nil, fmt.Errorf("unknown atomic kind %d", in.Kind)
		}
		return w, nil
	}
	if p.Kind != KPointer || p.Elem.Kind != KInt || (p.Elem.Width != 32 && p.Elem.Width != 64) {
		return nil, fmt.Errorf("%s needs a pointer to a 32- or 64-bit integer, has %s", in.Op, p)
	}
	if p.Space != SpaceWorkgroup && p.Space != SpaceStorage {
		return nil, fmt.Errorf("%s needs a workgroup or storage pointer, has the %s space", in.Op, p.Space)
	}
	for _, v := range a[1:] {
		if v.Type() != p.Elem {
			return nil, fmt.Errorf("%s operand of type %s, target is %s", in.Op, v.Type(), p.Elem)
		}
	}
	if in.Op == OpAtomic && AtomicKind(in.Kind) >= numAtomics {
		return nil, fmt.Errorf("unknown atomic kind %d", in.Kind)
	}
	if in.Op == OpAtomicStore {
		return ts.Void, nil
	}
	return p.Elem, nil
}

func (m *Module) inferWave(in *Inst) (*Type, error) {
	ts := m.Types
	a := in.Args
	k := WaveKind(in.Kind)
	if k >= numWaves {
		return nil, fmt.Errorf("unknown wave operation %d", in.Kind)
	}
	for i, v := range a {
		if v == nil || v.Type() == nil {
			return nil, fmt.Errorf("wave operand %d is missing", i)
		}
	}
	n := 1
	switch k {
	case WaveIsFirstLane:
		n = 0
	case WaveReadLaneAt, QuadReadLaneAt, WaveMultiPrefixSum, WaveMultiPrefixProduct, WaveMultiPrefixBitAnd, WaveMultiPrefixBitOr, WaveMultiPrefixBitXor, WaveMultiPrefixCountBits:
		n = 2
	}
	if len(a) != n {
		return nil, fmt.Errorf("wave %s takes %d operands, has %d", k, n, len(a))
	}
	var x *Type
	if n > 0 {
		x = a[0].Type()
	}
	switch k {
	case WaveIsFirstLane:
		return ts.Bool, nil
	case WaveAnyTrue, WaveAllTrue:
		if x != ts.Bool {
			return nil, fmt.Errorf("wave %s needs a bool", k)
		}
		return ts.Bool, nil
	case WaveBallot:
		if x != ts.Bool {
			return nil, fmt.Errorf("wave ballot needs a bool")
		}
		return ts.Vector(ts.U32, 4), nil
	case WaveMatch:
		if !scalarOrVector(x) {
			return nil, fmt.Errorf("wave match needs a scalar or vector")
		}
		return ts.Vector(ts.U32, 4), nil
	case WaveMultiPrefixSum, WaveMultiPrefixProduct, WaveMultiPrefixBitAnd, WaveMultiPrefixBitOr, WaveMultiPrefixBitXor, WaveMultiPrefixCountBits:
		if a[1].Type() != ts.Vector(ts.U32, 4) {
			return nil, fmt.Errorf("wave %s needs a vec(u32,4) partition mask, has %s", k, a[1].Type())
		}
		switch {
		case k == WaveMultiPrefixCountBits:
			if x != ts.Bool {
				return nil, fmt.Errorf("wave %s needs a bool", k)
			}
			return ts.U32, nil
		case k == WaveMultiPrefixSum || k == WaveMultiPrefixProduct:
			if !scalarOrVector(x) || !isNumericElem(x) {
				return nil, fmt.Errorf("wave %s needs numeric values", k)
			}
		default:
			if !scalarOrVector(x) || x.ScalarOf().Kind != KInt {
				return nil, fmt.Errorf("wave %s needs integers", k)
			}
		}
		return x, nil
	case WaveCountBits, WavePrefixCountBits:
		if x != ts.Bool {
			return nil, fmt.Errorf("wave %s needs a bool", k)
		}
		return ts.U32, nil
	case WaveAllEqual:
		if !scalarOrVector(x) {
			return nil, fmt.Errorf("wave allequal needs a scalar or vector")
		}
		return ts.Bool, nil
	case WaveBitAnd, WaveBitOr, WaveBitXor:
		if !scalarOrVector(x) || x.ScalarOf().Kind != KInt {
			return nil, fmt.Errorf("wave %s needs integers", k)
		}
		return x, nil
	case WaveSum, WaveProduct, WaveMin, WaveMax, WavePrefixSum, WavePrefixProduct:
		if !scalarOrVector(x) || !isNumericElem(x) {
			return nil, fmt.Errorf("wave %s needs numeric values", k)
		}
		return x, nil
	case WaveReadLaneAt, QuadReadLaneAt:
		if !scalarOrVector(x) || !isIntScalar(a[1].Type()) {
			return nil, fmt.Errorf("wave %s needs a value and an integer lane", k)
		}
		return x, nil
	}
	// ReadFirst and the quad swaps
	if !scalarOrVector(x) {
		return nil, fmt.Errorf("wave %s needs a scalar or vector", k)
	}
	return x, nil
}

// coordTypeNoLayer is the float coordinate type of an image without its array layer.
func coordTypeNoLayer(ts *Types, im *Type) *Type {
	n := texDims(im)
	if im.Dim == DimCube {
		n = 3
	}
	if n == 1 {
		return ts.F32
	}
	return ts.Vector(ts.F32, n)
}

// texDims returns the number of coordinate components an image takes (without the layer).
func texDims(t *Type) int {
	switch t.Dim {
	case Dim1D, DimBuffer:
		return 1
	case Dim2D, DimSubpass:
		return 2
	}
	return 3
}

func (m *Module) inferTex(in *Inst) (*Type, error) {
	ts := m.Types
	a := in.Args
	for i, v := range a {
		if v == nil || v.Type() == nil {
			return nil, fmt.Errorf("%s operand %d is missing", in.Op, i)
		}
	}
	if len(a) < 1 {
		return nil, fmt.Errorf("%s needs a texture", in.Op)
	}
	img := a[0].Type()
	if img.Kind != KPointer || img.Space != SpaceUniformConstant || img.Elem.Kind != KImage {
		return nil, fmt.Errorf("%s operand 0 must be a pointer to an image, has %s", in.Op, img)
	}
	im := img.Elem
	coordN := texDims(im)
	if im.Arrayed {
		coordN++
	}
	coordType := func(el *Type) *Type {
		if coordN == 1 {
			return el
		}
		return ts.Vector(el, coordN)
	}
	sampler := func(cmp bool) error {
		if len(a) < 2 {
			return fmt.Errorf("%s needs a sampler", in.Op)
		}
		s := a[1].Type()
		if s.Kind != KPointer || s.Space != SpaceUniformConstant || s.Elem.Kind != KSampler || s.Elem.Compare != cmp {
			return fmt.Errorf("%s operand 1 must be a pointer to a %s sampler, has %s", in.Op, map[bool]string{false: "plain", true: "comparison"}[cmp], s)
		}
		return nil
	}
	fc := coordType(ts.F32)
	if im.Dim == DimCube {
		fc = ts.Vector(ts.F32, 3)
		if im.Arrayed {
			fc = ts.Vector(ts.F32, 4)
		}
	}
	ic := coordType(ts.I32)
	check := func(n int, types ...*Type) error {
		if len(a) != n {
			return fmt.Errorf("%s takes %d operands, has %d", in.Op, n, len(a))
		}
		for i, t := range types {
			if t != nil && a[2+i].Type() != t {
				return fmt.Errorf("%s operand %d has type %s, want %s", in.Op, 2+i, a[2+i].Type(), t)
			}
		}
		return nil
	}
	if len(in.Imm) > 3 {
		return nil, fmt.Errorf("%s has too many immediates", in.Op)
	}
	vec4 := ts.Vector(im.Elem, 4)
	switch in.Op {
	case OpTexSample, OpTexSampleBias, OpTexSampleLevel, OpTexSampleGrad, OpTexGather:
		if err := sampler(false); err != nil {
			return nil, err
		}
		if im.Storage {
			return nil, fmt.Errorf("%s needs a sampled image, not a storage image", in.Op)
		}
		var err error
		switch in.Op {
		case OpTexSample:
			err = check(3, fc)
		case OpTexSampleBias, OpTexSampleLevel:
			err = check(4, fc, ts.F32)
		case OpTexSampleGrad:
			// Gradients have the dimensionality of the image without its array layer.
			gt := coordTypeNoLayer(ts, im)
			err = check(5, fc, gt, gt)
		case OpTexGather:
			err = check(3, fc)
			if err == nil && (len(in.Imm) < 1 || in.Imm[0] < 0 || in.Imm[0] > 3) {
				err = fmt.Errorf("gather needs a component 0..3 as its first immediate")
			}
		}
		if err != nil {
			return nil, err
		}
		return vec4, nil
	case OpTexSampleCmp, OpTexSampleCmpLvl0:
		if err := sampler(true); err != nil {
			return nil, err
		}
		if err := check(4, fc, ts.F32); err != nil {
			return nil, err
		}
		return ts.F32, nil
	case OpTexGatherCmp:
		if err := sampler(true); err != nil {
			return nil, err
		}
		if im.Storage {
			return nil, fmt.Errorf("%s needs a sampled image, not a storage image", in.Op)
		}
		if err := check(4, fc, ts.F32); err != nil {
			return nil, err
		}
		if len(in.Imm) < 1 || in.Imm[0] != 0 {
			return nil, fmt.Errorf("gathercmp needs component 0 as its first immediate")
		}
		return ts.Vector(ts.F32, 4), nil
	case OpTexQueryLod:
		if err := sampler(false); err != nil {
			return nil, err
		}
		if im.Storage || im.MS || im.Dim == DimBuffer {
			return nil, fmt.Errorf("%s needs a sampled, single-sample image", in.Op)
		}
		lc := coordTypeNoLayer(ts, im)
		if err := check(3, lc); err != nil {
			return nil, err
		}
		return ts.Vector(ts.F32, 2), nil
	case OpTexAtomic, OpTexAtomicCompEx:
		want := 3
		if in.Op == OpTexAtomicCompEx {
			want = 4
		}
		if len(a) != want || a[1].Type() != ic {
			return nil, fmt.Errorf("%s takes a storage image, a coordinate of %s and %d value operands", in.Op, ic, want-2)
		}
		if !im.Storage || im.MS || (im.Elem != ts.U32 && im.Elem != ts.I32) {
			return nil, fmt.Errorf("%s needs a single-sample storage image of 32-bit integers, has %s", in.Op, im)
		}
		for _, v := range a[2:] {
			if v.Type() != im.Elem {
				return nil, fmt.Errorf("%s operand has type %s, texel is %s", in.Op, v.Type(), im.Elem)
			}
		}
		if in.Op == OpTexAtomic && AtomicKind(in.Kind) >= numAtomics {
			return nil, fmt.Errorf("unknown atomic kind %d", in.Kind)
		}
		return im.Elem, nil
	case OpTexLoad:
		if len(a) < 2 || len(a) > 3 {
			return nil, fmt.Errorf("tex.load takes a texture, a coordinate and optionally a level or sample")
		}
		if a[1].Type() != ic {
			return nil, fmt.Errorf("tex.load coordinate has type %s, want %s", a[1].Type(), ic)
		}
		if len(a) == 3 && a[2].Type() != ts.I32 {
			return nil, fmt.Errorf("tex.load level or sample must be i32")
		}
		return vec4, nil
	case OpTexStore:
		if !im.Storage {
			return nil, fmt.Errorf("tex.store needs a storage image")
		}
		if len(a) != 3 || a[1].Type() != ic || a[2].Type() != vec4 {
			return nil, fmt.Errorf("tex.store takes a storage image, a coordinate of %s and a value of %s", ic, vec4)
		}
		return ts.Void, nil
	case OpTexQuerySize:
		if len(a) < 1 || len(a) > 2 {
			return nil, fmt.Errorf("tex.size takes a texture and optionally a level")
		}
		n := texDims(im)
		if im.Dim == DimCube {
			n = 2
		}
		if im.Arrayed {
			n++
		}
		want := ts.U32
		if n > 1 {
			want = ts.Vector(ts.U32, n)
		}
		if in.Ty != want {
			return nil, fmt.Errorf("tex.size of %s yields %s, declared %v", im, want, in.Ty)
		}
		return want, nil
	case OpTexQueryLevels, OpTexQuerySamples:
		if len(a) != 1 {
			return nil, fmt.Errorf("%s takes only a texture", in.Op)
		}
		return ts.U32, nil
	}
	return nil, fmt.Errorf("unknown texture opcode")
}

func (m *Module) inferCoop(in *Inst) (*Type, error) {
	ts := m.Types
	a := in.Args
	for i, v := range a {
		if v == nil || v.Type() == nil {
			return nil, fmt.Errorf("%s operand %d is missing", in.Op, i)
		}
	}
	layoutOK := func() error {
		if len(in.Imm) != 1 || (in.Imm[0] != 0 && in.Imm[0] != 1) {
			return fmt.Errorf("%s needs one layout immediate, 0 row-major or 1 column-major", in.Op)
		}
		return nil
	}
	switch in.Op {
	case OpCoopLoad:
		t := in.Ty
		if t == nil || t.Kind != KCoop || len(a) != 2 {
			return nil, fmt.Errorf("coop.load takes a pointer and a stride and has a cooperative matrix type")
		}
		if err := layoutOK(); err != nil {
			return nil, err
		}
		p := a[0].Type()
		if p.Kind != KPointer || (p.Space != SpaceWorkgroup && p.Space != SpaceStorage) || p.Elem.Plain() != t.Elem || !isIntScalar(a[1].Type()) {
			return nil, fmt.Errorf("coop.load needs a workgroup or storage pointer to %s and an integer stride", t.Elem)
		}
		return t, nil
	case OpCoopStore:
		if len(a) != 3 {
			return nil, fmt.Errorf("coop.store takes a pointer, a matrix and a stride")
		}
		if err := layoutOK(); err != nil {
			return nil, err
		}
		p, mt := a[0].Type(), a[1].Type()
		if mt.Kind != KCoop || p.Kind != KPointer || (p.Space != SpaceWorkgroup && p.Space != SpaceStorage) || p.Elem.Plain() != mt.Elem || !isIntScalar(a[2].Type()) {
			return nil, fmt.Errorf("coop.store needs a workgroup or storage pointer to %s, a cooperative matrix and an integer stride", mt)
		}
		return ts.Void, nil
	case OpCoopMulAdd:
		if len(a) != 3 {
			return nil, fmt.Errorf("coop.muladd takes three operands")
		}
		x, y, c := a[0].Type(), a[1].Type(), a[2].Type()
		if x.Kind != KCoop || y.Kind != KCoop || c.Kind != KCoop || x.Use != CoopA || y.Use != CoopB || c.Use != CoopAcc ||
			x.Rows != c.Rows || y.Cols != c.Cols || x.Cols != y.Rows || x.Elem != y.Elem {
			return nil, fmt.Errorf("coop.muladd needs matrices A(MxK), B(KxN), accumulator(MxN); has %s, %s, %s", x, y, c)
		}
		return c, nil
	case OpCoopLength:
		if len(a) != 1 || a[0].Type().Kind != KCoop {
			return nil, fmt.Errorf("coop.length takes a cooperative matrix")
		}
		return ts.U32, nil
	}
	return nil, fmt.Errorf("unknown cooperative matrix opcode")
}

// nilValue reports whether v is nil or holds a nil pointer.
func nilValue(v Value) bool {
	switch x := v.(type) {
	case nil:
		return true
	case *Const:
		return x == nil
	case *SpecConst:
		return x == nil
	case *Param:
		return x == nil
	case *Global:
		return x == nil
	case *Inst:
		return x == nil
	}
	return false
}

// intrArity is the operand count of each intrinsic.
var intrArity = func() (t [numIntrinsics]uint8) {
	for _, k := range []Intrinsic{IntrAbs, IntrSign, IntrFloor, IntrCeil, IntrRound, IntrTrunc, IntrFract, IntrSqrt, IntrRsqrt, IntrExp, IntrExp2,
		IntrLog, IntrLog2, IntrSin, IntrCos, IntrTan, IntrAsin, IntrAcos, IntrAtan, IntrSinh, IntrCosh, IntrTanh, IntrLength, IntrNormalize,
		IntrDeterminant, IntrInverse, IntrRadians, IntrDegrees, IntrIsNan, IntrIsInf, IntrCountBits, IntrReverseBits, IntrFirstBitLow,
		IntrFirstBitHigh, IntrPackHalf2x16, IntrUnpackHalf2x16} {
		t[k] = 1
	}
	for _, k := range []Intrinsic{IntrPow, IntrAtan2, IntrMin, IntrMax, IntrStep, IntrDistance, IntrCross, IntrReflect} {
		t[k] = 2
	}
	for _, k := range []Intrinsic{IntrClamp, IntrLerp, IntrSmoothstep, IntrFma, IntrFaceForward, IntrRefract, IntrDot4AddI8Packed, IntrDot4AddU8Packed} {
		t[k] = 3
	}
	return t
}()
