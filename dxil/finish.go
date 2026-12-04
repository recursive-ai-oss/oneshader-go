package dxil

import (
	"sort"
	"strings"
)

func mdI32(m *lmodule, v int) mdnode { return mdVal{m.i32(v)} }
func mdI8(m *lmodule, v int) mdnode  { return mdVal{m.i8(v)} }
func mdI1(m *lmodule, v bool) mdnode { return mdVal{m.i1(v)} }
func mdI64(m *lmodule, v uint64) mdnode {
	return mdVal{m.ci(m.tt.i64, v)}
}

func tup(ops ...mdnode) *mdTuple { return &mdTuple{ops: ops} }

// finish builds the metadata, computes the flags and the dependency tables, and assembles the container.
func (x *fx) finish() []byte {
	m := x.b.m
	tt := m.tt
	si := x.si
	sm := x.needSM
	si.minor = max(sm, x.o.ShaderModel)
	x.dropDeadInputs()
	x.dropUnusedDecls()
	x.computeDeps()
	if x.wideUAVLoad && x.bindingHandles() {
		x.flags |= 1 << 13
	}
	si.flags = x.flags
	// A pixel shader runs per sample when it reads the sample index or an input interpolated at the sample.
	for _, e := range si.inputs {
		if si.kind == kindPixel && (e.kind == 12 || e.interp == 6 || e.interp == 7) {
			si.sampleFreq = true
		}
	}
	for _, e := range si.outputs {
		switch e.kind {
		case 3:
			si.posPresent = true
		case 17, 18, 19, 20:
			si.depthOut = 1
		}
	}
	for _, ri := range x.res {
		if ri.class == rcUAV && ri.size > 1 {
			// arrays of UAVs count by range size below
		}
	}
	nUAV := 0
	for _, ri := range x.res {
		if ri.class == rcUAV {
			nUAV += int(min(ri.size, 64))
		}
	}
	if nUAV > 8 {
		si.flags |= 1 << 15
	}
	if si.kind != kindPixel && si.kind != kindCompute && nUAV > 0 {
		si.flags |= 1 << 16
	}
	if x.e.EarlyFragmentTests && si.kind == kindPixel {
		si.flags |= 1 << 3
	}
	// resources
	var lists [4][]mdnode
	for _, ri := range x.res {
		var sym mdnode
		name := "struct." + ri.name
		st := tt.named(name, tt.i32)
		size := ri.size
		sym = mdVal{m.undef(tt.ptr(st, 0))}
		if ri.array {
			// A descriptor array's symbol is a pointer to an array of the record type; unbounded arrays have length 0.
			n := max(int(int32(size)), 0)
			sym = mdVal{m.undef(tt.ptr(tt.array(st, n), 0))}
		}
		common := []mdnode{mdI32(m, ri.id), sym, mdStr(ri.name), mdI32(m, int(ri.space)), mdI32(m, int(ri.lower)), mdI32(m, int(size))}
		switch ri.class {
		case rcSRV:
			rec := append(common, mdI32(m, ri.kind), mdI32(m, 0))
			rec = append(rec, x.resTags(ri))
			si.res = append(si.res, psvRes{typ: x.psvType(ri), space: ri.space, lower: ri.lower, upper: ri.upperBound(), kind: uint32(ri.kind), flags: ri.psvFlags})
			lists[rcSRV] = append(lists[rcSRV], tup(rec...))
		case rcUAV:
			rec := append(common, mdI32(m, ri.kind), mdI1(m, false), mdI1(m, false), mdI1(m, false))
			rec = append(rec, x.resTags(ri))
			si.res = append(si.res, psvRes{typ: x.psvType(ri), space: ri.space, lower: ri.lower, upper: ri.upperBound(), kind: uint32(ri.kind), flags: ri.psvFlags})
			lists[rcUAV] = append(lists[rcUAV], tup(rec...))
		case rcCBV:
			rec := append(common, mdI32(m, ri.bytes), nilMD)
			si.res = append(si.res, psvRes{typ: 2, space: ri.space, lower: ri.lower, upper: ri.upperBound(), kind: rkCBuffer})
			lists[rcCBV] = append(lists[rcCBV], tup(rec...))
		case rcSampler:
			k := 0
			if ri.cmp {
				k = 1
			}
			rec := append(common, mdI32(m, k), nilMD)
			si.res = append(si.res, psvRes{typ: 1, space: ri.space, lower: ri.lower, upper: ri.upperBound(), kind: rkSampler})
			lists[rcSampler] = append(lists[rcSampler], tup(rec...))
		}
	}
	// PSV lists resources by class order: CBVs, samplers, SRVs, UAVs in DXC's output. Keep metadata order.
	sort.SliceStable(si.res, func(a, b int) bool { return psvClass(si.res[a].typ) < psvClass(si.res[b].typ) })
	resNode := func(l []mdnode) mdnode {
		if len(l) == 0 {
			return nilMD
		}
		return tup(l...)
	}
	var resList mdnode = nilMD
	if len(x.res) > 0 {
		resList = tup(resNode(lists[rcSRV]), resNode(lists[rcUAV]), resNode(lists[rcCBV]), resNode(lists[rcSampler]))
	}
	// signatures
	var sigs mdnode = nilMD
	if si.kind != kindCompute {
		sigList := func(els []*sigElem, out bool) mdnode {
			if len(els) == 0 {
				return nilMD
			}
			var ns []mdnode
			for _, e := range els {
				idx := make([]mdnode, e.rows)
				for r := range idx {
					idx[r] = mdI32(m, e.index+r)
				}
				ns = append(ns, tup(mdI32(m, e.id), mdStr(e.name), mdI8(m, e.comp), mdI8(m, e.kind), tup(idx...), mdI8(m, e.interp),
					mdI32(m, e.rows), mdI8(m, e.cols), mdI32(m, e.startRow), mdI8(m, e.startCol), tup(mdI32(m, 3), mdI32(m, usage(e, out)))))
			}
			return tup(ns...)
		}
		sigs = tup(sigList(si.inputs, false), sigList(si.outputs, true), nilMD)
	}
	var props mdnode = nilMD
	if si.kind == kindCompute {
		props = tup(mdI32(m, 0), mdI64(m, si.flags), mdI32(m, 4), tup(mdI32(m, int(si.threads[0])), mdI32(m, int(si.threads[1])), mdI32(m, int(si.threads[2]))))
	} else if si.flags != 0 {
		props = tup(mdI32(m, 0), mdI64(m, si.flags))
	}
	stage := [...]string{kindPixel: "ps", kindVertex: "vs", kindCompute: "cs"}[si.kind]
	entry := tup(mdVal{x.lf}, mdStr(x.e.Name), sigs, resList, props)
	add := func(name string, ops ...*mdTuple) { m.named = append(m.named, &namedMD{name: name, ops: ops}) }
	add("dx.version", tup(mdI32(m, 1), mdI32(m, si.minor)))
	add("dx.valver", tup(mdI32(m, 1), mdI32(m, 9)))
	add("dx.shaderModel", tup(mdStr(stage), mdI32(m, 6), mdI32(m, si.minor)))
	if rl, ok := resList.(*mdTuple); ok && rl != nil {
		add("dx.resources", rl)
	}
	if si.kind != kindCompute {
		add("dx.viewIdState", tup(mdVal{x.viewIDArray()}))
	}
	add("dx.entryPoints", entry)
	if x.o.DropNames {
		for _, g := range m.globals {
			g.name = ""
		}
	}
	bc, err := m.bitcode()
	if err != nil {
		x.fail(CodeInternal, "bitcode: %v", err)
		return nil
	}
	return assemble(si, bc)
}

func (ri *resInfo) upperBound() uint32 {
	if ri.size == 0xFFFFFFFF {
		return 0xFFFFFFFF
	}
	return ri.lower + ri.size - 1
}

func psvClass(t uint32) int {
	switch t {
	case 2:
		return 0
	case 1:
		return 1
	case 3, 4, 5:
		return 2
	}
	return 3
}

// psvType is the PSV resource type: sampler 1, CBV 2, SRV typed 3, raw 4, structured 5, UAV typed 6, raw 7.
func (x *fx) psvType(ri *resInfo) uint32 {
	srv := ri.class == rcSRV
	switch ri.kind {
	case rkRawBuffer:
		if srv {
			return 4
		}
		return 7
	case rkStructured:
		if srv {
			return 5
		}
		return 8
	}
	if srv {
		return 3
	}
	return 6
}

func (x *fx) resTags(ri *resInfo) mdnode {
	m := x.b.m
	switch ri.kind {
	case rkRawBuffer:
		return nilMD
	case rkStructured:
		return tup(mdI32(m, 1), mdI32(m, 4))
	}
	return tup(mdI32(m, 0), mdI32(m, ri.comp))
}

// viewIDArray is the value of dx.viewIdState: the input and output scalar counts, then for every output
// scalar the set of input scalars it depends on.
func (x *fx) viewIDArray() *lconst {
	m := x.b.m
	si := x.si
	words := []*lconst{m.i32(si.nIn), m.i32(si.nOut)}
	for _, row := range si.dep {
		for _, w := range row {
			words = append(words, m.i32(int(int32(w))))
		}
	}
	return m.agg(x.b.tt.array(x.b.tt.i32, len(words)), words)
}

// computeDeps fills the input-to-output dependency table of vertex and pixel shaders.
func (x *fx) computeDeps() {
	si := x.si
	if si.kind == kindCompute {
		return
	}
	grid := func(els []*sigElem) int {
		n := 0
		for _, e := range els {
			if e.startRow < 0 {
				continue
			}
			if v := (e.startRow+e.rows-1)*4 + e.startCol + e.cols; v > n {
				n = v
			}
		}
		return n
	}
	si.nIn, si.nOut = grid(si.inputs), grid(si.outputs)
	words := (si.nOut + 31) / 32
	si.dep = make([][]uint32, si.nIn)
	for i := range si.dep {
		si.dep[i] = make([]uint32, words)
	}
	x.depAnalysis()
}

// usage is the component mask a signature element's metadata reports: what the shader reads of an input, and
// what it writes of an output (all of it: every output component is written at the return).
func usage(e *sigElem, out bool) int {
	sh := max(e.startCol, 0) // the metadata mask counts from the element first column
	if out {
		return e.mask >> uint(sh)
	}
	return e.use >> uint(sh)
}

// dropDeadInputs removes the signature reads nothing uses (the entry point's wrapper reads every parameter, DXC reads
// only what the shader needs) and recomputes the components each input element reports as read.
func (x *fx) dropDeadInputs() {
	uses := map[*linst]int{}
	count := func(delta int) {
		for _, b := range x.lf.blocks {
			for _, in := range b.insts {
				for _, o := range in.ops {
					if d, ok := o.(*linst); ok {
						uses[d] += delta
					}
				}
			}
		}
	}
	count(1)
	pure := func(in *linst) bool {
		switch in.k {
		case kBin, kCast, kSelect, kCmp, kExtractVal:
			return true
		case kCall:
			// Reads without effects: a result nobody uses is dropped, as DXC does (a struct copy loads every member, and a long run
			// of unused resource loads is not worth emitting).
			return in.callee != nil && pureCall(in.callee.name)
		}
		return false
	}
	for changed := true; changed; {
		changed = false
		for _, b := range x.lf.blocks {
			kept := b.insts[:0]
			for _, in := range b.insts {
				if pure(in) && in.t != nil && in.t.k != tVoid && uses[in] == 0 {
					for _, o := range in.ops {
						if d, ok := o.(*linst); ok {
							uses[d]--
						}
					}
					changed = true
					continue
				}
				kept = append(kept, in)
			}
			b.insts = kept
		}
	}
	if x.si.kind == kindCompute {
		return
	}
	for _, e := range x.si.inputs {
		e.use = 0
	}
	for _, b := range x.lf.blocks {
		for _, in := range b.insts {
			if in.k != kCall || in.callee == nil || !strings.HasPrefix(in.callee.name, "dx.op.loadInput") {
				continue
			}
			// operands: opcode, element id, row, column, vertex id
			id, col := int(in.ops[1].(*lconst).bits), int(in.ops[3].(*lconst).bits)
			for _, e := range x.si.inputs {
				if e.id == id {
					e.use |= 1 << uint(col+max(e.startCol, 0))
				}
			}
		}
	}
}

// pureCall reports whether a DXIL operation only reads: input, buffer, texture and constant-buffer loads.
func pureCall(name string) bool {
	for _, p := range [...]string{"dx.op.loadInput", "dx.op.bufferLoad", "dx.op.cbufferLoad", "dx.op.textureLoad"} {
		if strings.HasPrefix(name, p) {
			return true
		}
	}
	return false
}

// dropUnusedDecls removes the dx.op declarations no call refers to any more: the validator rejects an unused external function.
func (x *fx) dropUnusedDecls() {
	m := x.b.m
	used := map[*lfunc]bool{}
	for _, f := range m.funcs {
		for _, b := range f.blocks {
			for _, in := range b.insts {
				if in.k == kCall && in.callee != nil {
					used[in.callee] = true
				}
			}
		}
	}
	kept := m.funcs[:0]
	for _, f := range m.funcs {
		if f.proto && !used[f] && strings.HasPrefix(f.name, "dx.op.") {
			delete(m.decls, f.name)
			continue
		}
		kept = append(kept, f)
	}
	m.funcs = kept
}
