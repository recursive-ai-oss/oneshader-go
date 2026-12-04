package dxil

import (
	"math"
	"sort"
)

// LLVM 3.7 bitcode block and record numbers (the published bitcode format).
const (
	blkModule     = 8
	blkParamAttr  = 9
	blkParamGroup = 10
	blkConstants  = 11
	blkFunction   = 12
	blkIdent      = 13
	blkVST        = 14
	blkMetadata   = 15
	blkType       = 17
)

// enc numbers the values of one module and writes it.
type enc struct {
	m         *lmodule
	w         *bitWriter
	modID     map[lval]int // global values and module constants
	fnID      map[lval]int // arguments, function constants and instructions of the current function
	nModVal   int
	modConsts []*lconst
	err       error
}

// bitcode returns the module as LLVM 3.7 bitcode, starting with the "BC" 0xC0DE magic.
func (m *lmodule) bitcode() ([]byte, error) {
	e := &enc{m: m, w: newBitWriter(), modID: map[lval]int{}}
	w := e.w
	w.emit('B', 8)
	w.emit('C', 8)
	w.emit(0xC0, 8)
	w.emit(0xDE, 8)

	w.enter(blkModule, 3)
	w.record(1, 1) // version 1: relative value ids
	e.writeTypes()
	e.writeAttrs()
	w.record(2, chars("dxil-ms-dx")...)
	w.record(3, chars("e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64")...)
	e.numberModule()
	for _, g := range m.globals {
		e.writeGlobal(g)
	}
	for _, f := range m.funcs {
		e.writeFuncRec(f)
	}
	e.writeModuleConsts()
	e.writeMetadata()
	for _, f := range m.funcs {
		if !f.proto {
			e.writeFunction(f)
		}
	}
	e.writeVST()
	w.leave()
	return w.bytes(), e.err
}

func chars(s string) []uint64 {
	o := make([]uint64, len(s))
	for i := 0; i < len(s); i++ {
		o[i] = uint64(s[i])
	}
	return o
}

func (e *enc) writeTypes() {
	w := e.w
	w.enter(blkType, 4)
	w.record(1, uint64(len(e.m.tt.all)))
	for _, t := range e.m.tt.all {
		switch t.k {
		case tVoid:
			w.record(2)
		case tHalf:
			w.record(10)
		case tFloat:
			w.record(3)
		case tDouble:
			w.record(4)
		case tLabel:
			w.record(5)
		case tMeta:
			w.record(16)
		case tInt:
			w.record(7, uint64(t.w))
		case tPtr:
			w.record(8, uint64(t.elem.id), uint64(t.as))
		case tArray:
			w.record(11, uint64(t.n), uint64(t.elem.id))
		case tStruct:
			ops := []uint64{0}
			for _, f := range t.fields {
				ops = append(ops, uint64(f.id))
			}
			if t.name == "" {
				w.record(18, ops...)
				break
			}
			w.record(19, chars(t.name)...)
			w.record(20, ops...)
		case tFunc:
			ops := []uint64{0, uint64(t.ret.id)}
			for _, p := range t.params {
				ops = append(ops, uint64(p.id))
			}
			w.record(21, ops...)
		}
	}
	w.leave()
}

// Attribute kinds of the bitcode attribute encoding.
const (
	attrNoDuplicate = 12
	attrNoUnwind    = 18
	attrReadNone    = 20
	attrReadOnly    = 21
)

func (e *enc) writeAttrs() {
	if len(e.m.attrs) == 0 {
		return
	}
	w := e.w
	w.enter(blkParamGroup, 3)
	for i, set := range e.m.attrs {
		ops := []uint64{uint64(i + 1), 0xFFFFFFFF}
		for _, a := range set {
			if a.key == "" {
				ops = append(ops, 0, uint64(a.kind))
				continue
			}
			if a.val == "" {
				ops = append(ops, 3)
				ops = append(ops, chars(a.key)...)
				ops = append(ops, 0)
				continue
			}
			ops = append(ops, 4)
			ops = append(ops, chars(a.key)...)
			ops = append(ops, 0)
			ops = append(ops, chars(a.val)...)
			ops = append(ops, 0)
		}
		w.record(3, ops...)
	}
	w.leave()
	w.enter(blkParamAttr, 3)
	for i := range e.m.attrs {
		w.record(2, uint64(i+1))
	}
	w.leave()
}

// numberModule assigns ids to globals, functions and module-level constants. Module constants are the
// initializers of globals and the constants metadata refers to, grouped by type.
func (e *enc) numberModule() {
	n := 0
	for _, g := range e.m.globals {
		e.modID[g] = n
		g.id = n
		n++
	}
	for _, f := range e.m.funcs {
		e.modID[f] = n
		f.id = n
		n++
	}
	e.nModVal = n
	seen := map[*lconst]bool{}
	var add func(c *lconst)
	add = func(c *lconst) {
		if seen[c] {
			return
		}
		seen[c] = true
		e.modConsts = append(e.modConsts, c)
		for _, el := range c.elems {
			add(el)
		}
	}
	for _, g := range e.m.globals {
		if g.init != nil {
			add(g.init)
		}
	}
	var walk func(t *mdTuple)
	done := map[*mdTuple]bool{}
	walk = func(t *mdTuple) {
		if done[t] {
			return
		}
		done[t] = true
		for _, o := range t.ops {
			switch o := o.(type) {
			case mdVal:
				if c, ok := o.v.(*lconst); ok {
					add(c)
				}
			case *mdTuple:
				walk(o)
			}
		}
	}
	for _, nm := range e.m.named {
		for _, t := range nm.ops {
			walk(t)
		}
	}
	sort.SliceStable(e.modConsts, func(a, b int) bool { return e.modConsts[a].t.id < e.modConsts[b].t.id })
	for i, c := range e.modConsts {
		e.modID[c] = n + i
	}
	e.nModVal = n + len(e.modConsts)
}

func (e *enc) writeGlobal(g *lglobal) {
	init := uint64(0)
	if g.init != nil {
		init = uint64(e.modID[g.init]) + 1
	}
	link := uint64(0) // external
	if g.internal {
		link = 3
	}
	constBit := uint64(0)
	if g.isConst {
		constBit = 1
	}
	// [value type, isconst | explicit type << 1 | address space << 2, initializer, linkage, alignment]
	e.w.record(7, uint64(g.t.id), constBit|2|uint64(g.as)<<2, init, link, log2p1(g.align), 0, 0, 0, 0)
}

func (e *enc) writeModuleConsts() { e.writeConstList(e.modConsts) }

func (e *enc) writeFuncRec(f *lfunc) {
	w := e.w
	proto := uint64(0)
	if f.proto {
		proto = 1
	}
	w.record(8, uint64(f.ft.id), 0, proto, 0, uint64(f.attr), 0, 0, 0, 0, 0)
}

func log2p1(a int) uint64 {
	n := uint64(0)
	for a > 0 {
		n++
		a >>= 1
	}
	return n
}

func sext(c *lconst) int64 {
	w := uint(c.t.w)
	if w == 0 || w >= 64 {
		return int64(c.bits)
	}
	return int64(c.bits<<(64-w)) >> (64 - w)
}

func signedVBR(v int64) uint64 {
	if v == math.MinInt64 {
		return 1
	}
	return signed(v)
}

// writeConstList writes a constants block for an already numbered, type-sorted list.
func (e *enc) writeConstList(list []*lconst) {
	if len(list) == 0 {
		return
	}
	w := e.w
	w.enter(blkConstants, 4)
	var cur *ltype
	for _, c := range list {
		if c.t != cur {
			w.record(1, uint64(c.t.id))
			cur = c.t
		}
		switch c.k {
		case cInt:
			w.record(4, signedVBR(sext(c)))
		case cFloat:
			w.record(6, c.bits)
		case cNull:
			w.record(2)
		case cUndef:
			w.record(3)
		case cAgg:
			ops := make([]uint64, len(c.elems))
			for i, el := range c.elems {
				ops[i] = uint64(e.id(el))
			}
			w.record(7, ops...)
		}
	}
	w.leave()
}
