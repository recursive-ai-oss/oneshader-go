package opt

import (
	"strconv"

	"recursiveai.org/go/oneshader/ir"
)

type cseKeys struct {
	insts   map[*ir.Inst]int
	globals map[*ir.Global]int
}

func (k *cseKeys) value(b []byte, v ir.Value) []byte {
	switch x := v.(type) {
	case *ir.Inst:
		id, ok := k.insts[x]
		if !ok {
			id = len(k.insts)
			k.insts[x] = id
		}
		b = append(b, 'i')
		return strconv.AppendInt(b, int64(id), 10)
	case *ir.Global:
		id, ok := k.globals[x]
		if !ok {
			id = len(k.globals)
			k.globals[x] = id
		}
		b = append(b, 'g')
		return strconv.AppendInt(b, int64(id), 10)
	case *ir.Param:
		b = append(b, 'p')
		return strconv.AppendInt(b, int64(x.Index), 10)
	case *ir.SpecConst:
		b = append(b, 's')
		return strconv.AppendInt(b, int64(x.ID), 10)
	case *ir.Const:
		return constKey(b, x)
	}
	return append(b, '?')
}

func constKey(b []byte, c *ir.Const) []byte {
	b = append(b, 'c')
	b = strconv.AppendInt(b, int64(c.Ty.ID()), 10)
	b = append(b, ':')
	b = strconv.AppendInt(b, int64(c.Kind), 10)
	switch c.Kind {
	case ir.ConstScalar:
		b = append(b, ':')
		b = strconv.AppendUint(b, c.Bits, 16)
	case ir.ConstComposite:
		b = append(b, '[')
		for _, e := range c.Elems {
			b = constKey(b, e)
			b = append(b, ',')
		}
		b = append(b, ']')
	}
	return b
}

// cseable reports whether two equal instructions always compute the same value, wherever the second
// one sits below the first in the dominator tree.
func cseable(in *ir.Inst) bool {
	switch in.Op {
	case ir.OpLoad:
		switch in.Args[0].Type().Space {
		case ir.SpaceUniform, ir.SpaceUniformConstant, ir.SpacePushConstant, ir.SpaceInput:
			return true
		}
		return false
	case ir.OpAccessChain,
		ir.OpAdd, ir.OpSub, ir.OpMul, ir.OpDiv, ir.OpRem, ir.OpNeg, ir.OpAnd, ir.OpOr, ir.OpXor, ir.OpNot, ir.OpShl, ir.OpShr,
		ir.OpMatMul, ir.OpTranspose, ir.OpDot, ir.OpEq, ir.OpNe, ir.OpLt, ir.OpLe, ir.OpGt, ir.OpGe, ir.OpSelect, ir.OpAny, ir.OpAll,
		ir.OpConvert, ir.OpBitcast, ir.OpConstruct, ir.OpExtract, ir.OpInsert, ir.OpExtractDyn, ir.OpInsertDyn, ir.OpShuffle,
		ir.OpIntrinsic:
		return true
	}
	return false
}

// cse removes repeated pure computations along the dominator tree. Loads count when they read memory no
// invocation writes: constant buffers, resource handles, push constants and stage inputs.
func cse(m *ir.Module, f *ir.Func) bool {
	if len(f.Blocks) == 0 {
		return false
	}
	c := newFctx(f)
	keys := &cseKeys{insts: map[*ir.Inst]int{}, globals: map[*ir.Global]int{}}
	table := map[string]*ir.Inst{}
	repl := map[*ir.Inst]ir.Value{}
	type frame struct {
		b    int
		next int
		ins  []string
	}
	var buf []byte
	visit := func(fr *frame) {
		for _, in := range f.Blocks[fr.b].Insts {
			for i, a := range in.Args {
				if x, ok := a.(*ir.Inst); ok {
					if _, hit := repl[x]; hit {
						in.Args[i] = resolve(repl, a)
					}
				}
			}
			if !cseable(in) {
				continue
			}
			buf = buf[:0]
			buf = strconv.AppendInt(buf, int64(in.Op), 10)
			buf = append(buf, '.')
			buf = strconv.AppendInt(buf, int64(in.Kind), 10)
			buf = append(buf, '.')
			buf = strconv.AppendInt(buf, int64(in.Ty.ID()), 10)
			if in.Precise {
				buf = append(buf, 'P')
			}
			if in.NonUniform {
				buf = append(buf, 'N')
			}
			for _, v := range in.Imm {
				buf = append(buf, '#')
				buf = strconv.AppendInt(buf, v, 10)
			}
			for _, a := range in.Args {
				buf = append(buf, ' ')
				buf = keys.value(buf, a)
			}
			k := string(buf)
			if prev, ok := table[k]; ok {
				repl[in] = prev
				continue
			}
			table[k] = in
			fr.ins = append(fr.ins, k)
		}
	}
	stack := []frame{{b: 0}}
	visit(&stack[0])
	for len(stack) > 0 {
		top := &stack[len(stack)-1]
		if top.next < len(c.kids[top.b]) {
			k := c.kids[top.b][top.next]
			top.next++
			stack = append(stack, frame{b: k})
			visit(&stack[len(stack)-1])
			continue
		}
		for _, k := range top.ins {
			delete(table, k)
		}
		stack = stack[:len(stack)-1]
	}
	if len(repl) == 0 {
		return false
	}
	replaceUses(f, repl)
	return true
}
