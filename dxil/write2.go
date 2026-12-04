package dxil

import (
	"fmt"
	"sort"
)

func (e *enc) id(v lval) int {
	if id, ok := e.fnID[v]; ok {
		return id
	}
	if id, ok := e.modID[v]; ok {
		return id
	}
	e.fail(fmt.Errorf("value %T has no id", v))
	return 0
}

func (e *enc) fail(err error) {
	if e.err == nil {
		e.err = err
	}
}

// writeMetadata writes the module's named metadata with every node, string and value they reach.
func (e *enc) writeMetadata() {
	if len(e.m.named) == 0 {
		return
	}
	w := e.w
	w.enter(blkMetadata, 3)
	strID := map[string]int{}
	valID := map[lval]int{}
	tupID := map[*mdTuple]int{}
	next := 0
	var emit func(n mdnode) int
	emit = func(n mdnode) int {
		switch n := n.(type) {
		case mdStr:
			if id, ok := strID[string(n)]; ok {
				return id
			}
			w.record(1, chars(string(n))...)
			strID[string(n)] = next
			next++
			return next - 1
		case mdVal:
			if id, ok := valID[n.v]; ok {
				return id
			}
			w.record(2, uint64(n.v.lt().id), uint64(e.id(n.v)))
			valID[n.v] = next
			next++
			return next - 1
		case *mdTuple:
			if id, ok := tupID[n]; ok {
				return id
			}
			ops := make([]uint64, len(n.ops))
			for i, o := range n.ops {
				if o == nil {
					continue
				}
				ops[i] = uint64(emit(o)) + 1
			}
			w.record(3, ops...)
			tupID[n] = next
			next++
			return next - 1
		}
		return 0
	}
	for _, nm := range e.m.named {
		ids := make([]uint64, len(nm.ops))
		for i, t := range nm.ops {
			ids[i] = uint64(emit(t))
		}
		w.record(4, chars(nm.name)...)
		w.record(10, ids...)
	}
	w.leave()
}

func (e *enc) writeVST() {
	w := e.w
	w.enter(blkVST, 4)
	for _, g := range e.m.globals {
		if g.name == "" {
			continue
		}
		w.record(1, append([]uint64{uint64(g.id)}, chars(g.name)...)...)
	}
	for _, f := range e.m.funcs {
		w.record(1, append([]uint64{uint64(f.id)}, chars(f.name)...)...)
	}
	w.leave()
}

// writeFunction writes a function body: its block count, its constants and its instructions.
func (e *enc) writeFunction(f *lfunc) {
	w := e.w
	e.fnID = map[lval]int{}
	n := e.nModVal
	for _, a := range f.args {
		e.fnID[a] = n
		n++
	}
	var consts []*lconst
	seen := map[*lconst]bool{}
	var use func(v lval)
	use = func(v lval) {
		if c, ok := v.(*lconst); ok {
			if _, mod := e.modID[c]; !mod && !seen[c] {
				seen[c] = true
				consts = append(consts, c)
				for _, el := range c.elems {
					use(el)
				}
			}
		}
	}
	for bi, b := range f.blocks {
		b.idx = bi
		for _, in := range b.insts {
			for _, o := range in.ops {
				use(o)
			}
			for _, c := range in.cases {
				use(c)
			}
		}
	}
	sort.SliceStable(consts, func(a, b int) bool { return consts[a].t.id < consts[b].t.id })
	for i, c := range consts {
		e.fnID[c] = n + i
	}
	n += len(consts)
	for _, b := range f.blocks {
		for _, in := range b.insts {
			in.id = -1
			if in.t != nil && in.t.k != tVoid {
				in.id = n
				e.fnID[in] = n
				n++
			}
		}
	}
	w.enter(blkFunction, 4)
	w.record(1, uint64(len(f.blocks)))
	e.writeConstList(consts)
	num := e.nModVal + len(f.args) + len(consts)
	for _, b := range f.blocks {
		for _, in := range b.insts {
			e.writeInst(in, num)
			if in.id >= 0 {
				num++
			}
		}
	}
	w.leave()
	e.fnID = nil
}

func (e *enc) vt(ops []uint64, v lval, num int) []uint64 {
	id := e.id(v)
	ops = append(ops, uint64(uint32(num-id)))
	if id >= num {
		ops = append(ops, uint64(v.lt().id))
	}
	return ops
}

func (e *enc) rel(ops []uint64, v lval, num int) []uint64 {
	return append(ops, uint64(uint32(num-e.id(v))))
}

func (e *enc) writeInst(in *linst, num int) {
	w := e.w
	var ops []uint64
	switch in.k {
	case kBin:
		ops = e.vt(ops, in.ops[0], num)
		ops = e.rel(ops, in.ops[1], num)
		ops = append(ops, uint64(in.sub))
		if in.flags != 0 {
			ops = append(ops, uint64(in.flags))
		}
		w.record(2, ops...)
	case kCast:
		ops = e.vt(ops, in.ops[0], num)
		ops = append(ops, uint64(in.t.id), uint64(in.sub))
		w.record(3, ops...)
	case kGEP:
		ops = append(ops, 1, uint64(in.ops[0].lt().elem.id))
		for _, o := range in.ops {
			ops = e.vt(ops, o, num)
		}
		w.record(43, ops...)
	case kSelect:
		ops = e.vt(ops, in.ops[1], num)
		ops = e.rel(ops, in.ops[2], num)
		ops = e.vt(ops, in.ops[0], num)
		w.record(29, ops...)
	case kCmp:
		ops = e.vt(ops, in.ops[0], num)
		ops = e.rel(ops, in.ops[1], num)
		ops = append(ops, uint64(in.sub))
		w.record(28, ops...)
	case kRet:
		if len(in.ops) > 0 {
			ops = e.vt(ops, in.ops[0], num)
		}
		w.record(10, ops...)
	case kBr:
		ops = append(ops, uint64(in.blocks[0].idx))
		if len(in.blocks) > 1 {
			ops = append(ops, uint64(in.blocks[1].idx))
			ops = e.rel(ops, in.ops[0], num)
		}
		w.record(11, ops...)
	case kSwitch:
		ops = append(ops, uint64(in.ops[0].lt().id))
		ops = e.rel(ops, in.ops[0], num)
		ops = append(ops, uint64(in.blocks[0].idx))
		for i, c := range in.cases {
			ops = append(ops, uint64(e.id(c)), uint64(in.blocks[i+1].idx))
		}
		w.record(12, ops...)
	case kPhi:
		ops = append(ops, uint64(in.t.id))
		for i, o := range in.ops {
			ops = append(ops, signedVBR(int64(num)-int64(e.id(o))), uint64(in.blocks[i].idx))
		}
		w.record(16, ops...)
	case kAlloca:
		// [allocated type, size type, size value, alignment | explicit-type bit]
		ops = append(ops, uint64(in.t.elem.id), uint64(e.m.tt.i32.id), uint64(e.id(in.ops[0])), log2p1(in.align)|1<<6)
		w.record(19, ops...)
	case kLoad:
		ops = e.vt(ops, in.ops[0], num)
		ops = append(ops, uint64(in.t.id), log2p1(in.align), 0)
		w.record(20, ops...)
	case kStore:
		ops = e.vt(ops, in.ops[0], num)
		ops = e.vt(ops, in.ops[1], num)
		ops = append(ops, log2p1(in.align), 0)
		w.record(44, ops...)
	case kCall:
		ops = append(ops, uint64(in.callee.attr), 1<<15, uint64(in.callee.ft.id))
		ops = e.vt(ops, in.callee, num)
		for _, a := range in.ops {
			ops = e.rel(ops, a, num)
		}
		w.record(34, ops...)
	case kExtractVal:
		ops = e.vt(ops, in.ops[0], num)
		for _, i := range in.idx {
			ops = append(ops, uint64(i))
		}
		w.record(26, ops...)
	case kAtomicRMW:
		// [pointer, value, operation, volatile, ordering, synchronization scope]
		ops = e.vt(ops, in.ops[0], num)
		ops = e.rel(ops, in.ops[1], num)
		ops = append(ops, uint64(in.sub), 0, 6, 1)
		w.record(38, ops...)
	case kCmpXchg:
		// [pointer, comparand, new value, volatile, success ordering, scope, failure ordering]
		ops = e.vt(ops, in.ops[0], num)
		ops = e.vt(ops, in.ops[1], num)
		ops = e.rel(ops, in.ops[2], num)
		ops = append(ops, 0, 6, 1, 6, 0)
		w.record(46, ops...)
	case kUnreachable:
		w.record(15)
	}
}
