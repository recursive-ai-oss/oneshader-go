package opt_test

import (
	"fmt"
	"math"

	"recursiveai.org/go/oneshader/ir"
)

// A small interpreter for the subset of the IR the tests use: 32-bit integers, floats and bools, vectors,
// structs and arrays in memory, control flow, calls. It is written separately from the optimizer's
// folding kernels, with Go's typed arithmetic, so it can judge them. Results are the final contents of
// every storage buffer.

type cell struct{ v any }

type ptr struct {
	root *cell
	path []int
}

func (p ptr) get() any {
	v := p.root.v
	for _, i := range p.path {
		v = v.([]any)[i]
	}
	return v
}

func (p ptr) set(x any) {
	if len(p.path) == 0 {
		p.root.v = x
		return
	}
	v := p.root.v
	for _, i := range p.path[:len(p.path)-1] {
		v = v.([]any)[i]
	}
	v.([]any)[p.path[len(p.path)-1]] = x
}

type interp struct {
	m     *ir.Module
	globs map[*ir.Global]*cell
	steps int
	err   error
}

func zeroOf(t *ir.Type) any {
	switch t.Kind {
	case ir.KStruct:
		out := make([]any, len(t.Fields))
		for i, f := range t.Fields {
			out[i] = zeroOf(f.Type)
		}
		return out
	case ir.KArray:
		n := t.N
		if n == 0 {
			n = 16
		}
		out := make([]any, n)
		for i := range out {
			out[i] = zeroOf(t.Elem)
		}
		return out
	case ir.KVector:
		out := make([]any, t.N)
		for i := range out {
			out[i] = uint64(0)
		}
		return out
	case ir.KMatrix:
		out := make([]any, t.Rows)
		for i := range out {
			if t.Cols == 1 {
				out[i] = uint64(0)
			} else {
				row := make([]any, t.Cols)
				for j := range row {
					row[j] = uint64(0)
				}
				out[i] = row
			}
		}
		return out
	}
	return uint64(0)
}

func clone(v any) any {
	if s, ok := v.([]any); ok {
		out := make([]any, len(s))
		for i := range s {
			out[i] = clone(s[i])
		}
		return out
	}
	return v
}

func newInterp(m *ir.Module, init map[string][]uint64) *interp {
	it := &interp{m: m, globs: map[*ir.Global]*cell{}}
	for _, g := range m.Globals {
		c := &cell{v: zeroOf(g.Pointee)}
		if words, ok := init[g.Name]; ok {
			// fill the first array found in the buffer struct
			if st, ok := c.v.([]any); ok && len(st) > 0 {
				if arr, ok := st[0].([]any); ok {
					for i, w := range words {
						if i < len(arr) {
							arr[i] = w
						}
					}
				}
			}
		}
		it.globs[g] = c
	}
	return it
}

type frame struct {
	vals   map[*ir.Inst]any
	params []any
}

func (it *interp) fail(f string, a ...any) {
	if it.err == nil {
		it.err = fmt.Errorf(f, a...)
	}
}

func (it *interp) eval(fr *frame, v ir.Value) any {
	switch x := v.(type) {
	case *ir.Const:
		return constVal(x)
	case *ir.SpecConst:
		return x.Default
	case *ir.Param:
		return fr.params[x.Index]
	case *ir.Global:
		return ptr{root: it.globs[x]}
	case *ir.Inst:
		r, ok := fr.vals[x]
		if !ok {
			it.fail("use of undefined value %v", x.Op)
		}
		return r
	}
	return nil
}

func constVal(c *ir.Const) any {
	switch c.Kind {
	case ir.ConstScalar:
		return c.Bits
	case ir.ConstComposite:
		out := make([]any, len(c.Elems))
		for i, e := range c.Elems {
			out[i] = constVal(e)
		}
		return out
	}
	return zeroOf(c.Ty)
}

func isSigned(t *ir.Type) bool { return t.Kind == ir.KInt && t.Signed }

func scalarBin(op ir.Op, t *ir.Type, a, b uint64) uint64 {
	switch {
	case t.Kind == ir.KBool:
		switch op {
		case ir.OpAnd:
			return a & b
		case ir.OpOr:
			return a | b
		case ir.OpXor:
			return a ^ b
		}
	case t.Kind == ir.KFloat && t.Width == 32:
		x, y := math.Float32frombits(uint32(a)), math.Float32frombits(uint32(b))
		var r float32
		switch op {
		case ir.OpAdd:
			r = x + y
		case ir.OpSub:
			r = x - y
		case ir.OpMul:
			r = x * y
		case ir.OpDiv:
			r = x / y
		}
		return uint64(math.Float32bits(r))
	case t.Kind == ir.KInt && t.Width == 32 && t.Signed:
		x, y := int32(a), int32(b)
		var r int32
		switch op {
		case ir.OpAdd:
			r = x + y
		case ir.OpSub:
			r = x - y
		case ir.OpMul:
			r = x * y
		case ir.OpDiv:
			r = x / y
		case ir.OpRem:
			r = x % y
		case ir.OpAnd:
			r = x & y
		case ir.OpOr:
			r = x | y
		case ir.OpXor:
			r = x ^ y
		case ir.OpShl:
			r = x << uint(y)
		case ir.OpShr:
			r = x >> uint(y)
		}
		return uint64(uint32(r))
	case t.Kind == ir.KInt && t.Width == 32:
		x, y := uint32(a), uint32(b)
		var r uint32
		switch op {
		case ir.OpAdd:
			r = x + y
		case ir.OpSub:
			r = x - y
		case ir.OpMul:
			r = x * y
		case ir.OpDiv:
			r = x / y
		case ir.OpRem:
			r = x % y
		case ir.OpAnd:
			r = x & y
		case ir.OpOr:
			r = x | y
		case ir.OpXor:
			r = x ^ y
		case ir.OpShl:
			r = x << y
		case ir.OpShr:
			r = x >> y
		}
		return uint64(r)
	}
	panic(fmt.Sprintf("interp: unsupported %v on %v", op, t))
}

func scalarCmp(op ir.Op, t *ir.Type, a, b uint64) uint64 {
	var lt, eq bool
	switch {
	case t.Kind == ir.KFloat:
		x, y := math.Float32frombits(uint32(a)), math.Float32frombits(uint32(b))
		lt, eq = x < y, x == y
	case isSigned(t):
		lt, eq = int32(a) < int32(b), int32(a) == int32(b)
	default:
		lt, eq = a < b, a == b
	}
	var r bool
	switch op {
	case ir.OpEq:
		r = eq
	case ir.OpNe:
		r = !eq
	case ir.OpLt:
		r = lt
	case ir.OpLe:
		r = lt || eq
	case ir.OpGt:
		r = !lt && !eq
	case ir.OpGe:
		r = !lt
	}
	if r {
		return 1
	}
	return 0
}

func scalarConv(s, d *ir.Type, a uint64) uint64 {
	switch {
	case s.Kind == ir.KBool:
		return a & 1
	case d.Kind == ir.KBool:
		if a != 0 {
			return 1
		}
		return 0
	case s.Kind == ir.KInt && d.Kind == ir.KFloat:
		if s.Signed {
			return uint64(math.Float32bits(float32(int32(a))))
		}
		return uint64(math.Float32bits(float32(uint32(a))))
	case s.Kind == ir.KFloat && d.Kind == ir.KInt:
		f := math.Float32frombits(uint32(a))
		if d.Signed {
			return uint64(uint32(int32(f)))
		}
		return uint64(uint32(f))
	}
	return a & 0xffffffff
}

// lift applies f component-wise over scalars or vectors, broadcasting scalars.
func lift(args []any, f func(xs []uint64) uint64) any {
	n := -1
	for _, a := range args {
		if v, ok := a.([]any); ok {
			n = len(v)
		}
	}
	if n < 0 {
		xs := make([]uint64, len(args))
		for i, a := range args {
			xs[i] = a.(uint64)
		}
		return f(xs)
	}
	out := make([]any, n)
	for i := 0; i < n; i++ {
		xs := make([]uint64, len(args))
		for j, a := range args {
			if v, ok := a.([]any); ok {
				xs[j] = v[i].(uint64)
			} else {
				xs[j] = a.(uint64)
			}
		}
		out[i] = f(xs)
	}
	return out
}

func flatten(v any, out *[]uint64) {
	if s, ok := v.([]any); ok {
		for _, e := range s {
			flatten(e, out)
		}
		return
	}
	*out = append(*out, v.(uint64))
}

func (it *interp) call(f *ir.Func, args []any) any {
	fr := &frame{vals: map[*ir.Inst]any{}, params: args}
	b := f.Blocks[0]
	var prev *ir.Block
	for {
		var next *ir.Block
		for _, in := range b.Insts {
			it.steps++
			if it.steps > 200000 {
				it.fail("step limit")
				return nil
			}
			if it.err != nil {
				return nil
			}
			a := func(i int) any { return it.eval(fr, in.Args[i]) }
			var res any
			switch in.Op {
			case ir.OpAlloca:
				res = ptr{root: &cell{v: zeroOf(in.Ty.Elem)}}
			case ir.OpLoad:
				res = clone(a(0).(ptr).get())
			case ir.OpStore:
				a(0).(ptr).set(clone(a(1)))
			case ir.OpAccessChain:
				p := a(0).(ptr)
				np := ptr{root: p.root, path: append(append([]int(nil), p.path...), 0)}
				np.path = np.path[:len(p.path)]
				for i := 1; i < len(in.Args); i++ {
					np.path = append(np.path, int(a(i).(uint64)))
				}
				res = np
			case ir.OpAdd, ir.OpSub, ir.OpMul, ir.OpDiv, ir.OpRem, ir.OpAnd, ir.OpOr, ir.OpXor, ir.OpShl, ir.OpShr:
				t := in.Ty.ScalarOf()
				op := in.Op
				res = lift([]any{a(0), a(1)}, func(x []uint64) uint64 { return scalarBin(op, t, x[0], x[1]) })
			case ir.OpNeg:
				t := in.Ty.ScalarOf()
				res = lift([]any{a(0)}, func(x []uint64) uint64 {
					if t.Kind == ir.KFloat {
						return uint64(math.Float32bits(-math.Float32frombits(uint32(x[0]))))
					}
					return uint64(uint32(-int32(x[0])))
				})
			case ir.OpNot:
				t := in.Ty.ScalarOf()
				res = lift([]any{a(0)}, func(x []uint64) uint64 {
					if t.Kind == ir.KBool {
						return x[0] ^ 1
					}
					return uint64(^uint32(x[0]))
				})
			case ir.OpEq, ir.OpNe, ir.OpLt, ir.OpLe, ir.OpGt, ir.OpGe:
				t := in.Args[0].Type().ScalarOf()
				op := in.Op
				res = lift([]any{a(0), a(1)}, func(x []uint64) uint64 { return scalarCmp(op, t, x[0], x[1]) })
			case ir.OpSelect:
				c := a(0)
				x, y := a(1), a(2)
				if cv, ok := c.(uint64); ok {
					if cv != 0 {
						res = x
					} else {
						res = y
					}
				} else {
					cs := c.([]any)
					out := make([]any, len(cs))
					for i := range cs {
						if cs[i].(uint64) != 0 {
							out[i] = x.([]any)[i]
						} else {
							out[i] = y.([]any)[i]
						}
					}
					res = out
				}
			case ir.OpConvert:
				s, d := in.Args[0].Type().ScalarOf(), in.Ty.ScalarOf()
				res = lift([]any{a(0)}, func(x []uint64) uint64 { return scalarConv(s, d, x[0]) })
			case ir.OpBitcast:
				res = a(0)
			case ir.OpConstruct:
				switch in.Ty.Kind {
				case ir.KVector:
					var flat []uint64
					for i := range in.Args {
						flatten(a(i), &flat)
					}
					if len(flat) == 1 {
						for len(flat) < in.Ty.N {
							flat = append(flat, flat[0])
						}
					}
					out := make([]any, len(flat))
					for i, x := range flat {
						out[i] = x
					}
					res = out
				default:
					out := make([]any, len(in.Args))
					for i := range in.Args {
						out[i] = clone(a(i))
					}
					res = out
				}
			case ir.OpExtract:
				v := a(0)
				for _, ix := range in.Imm {
					v = v.([]any)[ix]
				}
				res = clone(v)
			case ir.OpInsert:
				v := clone(a(0))
				cur := v
				for _, ix := range in.Imm[:len(in.Imm)-1] {
					cur = cur.([]any)[ix]
				}
				cur.([]any)[in.Imm[len(in.Imm)-1]] = clone(a(1))
				res = v
			case ir.OpExtractDyn:
				res = a(0).([]any)[a(1).(uint64)]
			case ir.OpInsertDyn:
				v := clone(a(0)).([]any)
				v[a(2).(uint64)] = a(1)
				res = v
			case ir.OpIntrinsic:
				t := in.Ty.ScalarOf()
				k := ir.Intrinsic(in.Kind)
				args := make([]any, len(in.Args))
				for i := range args {
					args[i] = a(i)
				}
				res = lift(args, func(x []uint64) uint64 {
					less := func(p, q uint64) bool {
						if isSigned(t) {
							return int32(p) < int32(q)
						}
						return p < q
					}
					switch k {
					case ir.IntrAbs:
						if isSigned(t) && int32(x[0]) < 0 {
							return uint64(uint32(-int32(x[0])))
						}
						return x[0]
					case ir.IntrMin:
						if less(x[1], x[0]) {
							return x[1]
						}
						return x[0]
					case ir.IntrMax:
						if less(x[0], x[1]) {
							return x[1]
						}
						return x[0]
					case ir.IntrClamp:
						v := x[0]
						if less(v, x[1]) {
							v = x[1]
						}
						if less(x[2], v) {
							v = x[2]
						}
						return v
					case ir.IntrFloor:
						return uint64(math.Float32bits(float32(math.Floor(float64(math.Float32frombits(uint32(x[0])))))))
					}
					panic("interp: unsupported intrinsic " + k.String())
				})
			case ir.OpCall:
				args := make([]any, len(in.Args))
				for i := range args {
					args[i] = a(i)
				}
				res = it.call(in.Callee, args)
			case ir.OpPhi:
				for i, t := range in.Targets {
					if t == prev {
						res = clone(a(i))
					}
				}
			case ir.OpBr:
				next = in.Targets[0]
			case ir.OpCondBr:
				if a(0).(uint64) != 0 {
					next = in.Targets[0]
				} else {
					next = in.Targets[1]
				}
			case ir.OpSwitch:
				sel := a(0).(uint64)
				next = in.Targets[0]
				for i, cv := range in.Imm {
					if uint64(uint32(cv)) == sel {
						next = in.Targets[i+1]
					}
				}
			case ir.OpRet:
				if len(in.Args) == 1 {
					return a(0)
				}
				return nil
			case ir.OpKill, ir.OpUnreachable:
				it.fail("reached %v", in.Op)
				return nil
			default:
				it.fail("interp: unsupported op %v", in.Op)
				return nil
			}
			if in.HasValue() {
				fr.vals[in] = res
			}
		}
		if next == nil {
			it.fail("block without branch")
			return nil
		}
		prev, b = b, next
	}
}

// runModule runs the module's first entry point and returns the final words of every global buffer.
func runModule(m *ir.Module, init map[string][]uint64) (map[string][]uint64, error) {
	it := newInterp(m, init)
	func() {
		defer func() {
			if r := recover(); r != nil {
				it.fail("interpreter: %v", r)
			}
		}()
		it.call(m.Entries[0].Func, nil)
	}()
	if it.err != nil {
		return nil, it.err
	}
	out := map[string][]uint64{}
	for _, g := range m.Globals {
		if g.Space != ir.SpaceStorage {
			continue
		}
		var flat []uint64
		flatten(it.globs[g].v, &flat)
		out[g.Name] = flat
	}
	return out, nil
}
