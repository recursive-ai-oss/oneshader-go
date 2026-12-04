package spirv

import (
	"recursiveai.org/go/oneshader/ir"
)

type fstate struct {
	f        *ir.Func
	vals     map[ir.Value]uint32
	blocks   map[*ir.Block]uint32
	blockPtr map[*ir.Inst]bool // the pointer value is the descriptor-bound form of its pointee
	body     []uint32
	budget   int // instructions left for member-by-member aggregate copies
	// fused maps the empty back-edge block of a do-while to its condition block; backTo maps the condition
	// block to the loop header (see fusableLoop).
	fused  map[*ir.Block]*ir.Block
	backTo map[*ir.Block]*ir.Block
	pos    ir.Pos
	// lastPos is the position of the last OpLine in the current block.
	lastPos ir.Pos
	// dfn is the DebugFunction of the function being emitted; scope and inlined are the DebugScope in force.
	dfn, scope, inlined uint32
}

const aggregateBudget = 1 << 16

func (e *emitter) emit(o op, words ...uint32) { put(&e.fs.body, o, words...) }

// emitR emits an instruction with a fresh result id of type rt and returns the id.
func (e *emitter) emitR(o op, rt uint32, args ...uint32) uint32 {
	id := e.newID()
	e.emit(o, append([]uint32{rt, id}, args...)...)
	return id
}

func (e *emitter) val(v ir.Value) uint32 {
	switch x := v.(type) {
	case *ir.Const:
		return e.constant(x)
	case *ir.SpecConst:
		return e.spec(x)
	case *ir.Global:
		return e.globalID[x]
	}
	if id, ok := e.fs.vals[v]; ok {
		return id
	}
	e.fail(e.fs.pos, "operand has no id (internal error)")
	return 1
}

func (e *emitter) isBlockPtr(v ir.Value) bool {
	switch x := v.(type) {
	case *ir.Global:
		return isBlockSpace(x.Space)
	case *ir.Inst:
		return e.fs.blockPtr[x]
	}
	return false
}

func (e *emitter) rtype(in *ir.Inst) uint32 {
	if in.Ty.Kind == ir.KPointer {
		return e.ptrType(in.Ty, e.fs.blockPtr[in])
	}
	return e.typ(in.Ty)
}

func (e *emitter) function(f *ir.Func, fids map[*ir.Func]uint32) {
	fs := &fstate{f: f, vals: map[ir.Value]uint32{}, blocks: map[*ir.Block]uint32{}, blockPtr: map[*ir.Inst]bool{}, budget: aggregateBudget}
	e.fs = fs
	defer func() { e.fs = nil }()
	var ptys []uint32
	for _, p := range f.Params {
		if p.Ty.Kind == ir.KPointer {
			block := isBlockSpace(p.Ty.Space)
			if p.Ty.Space == ir.SpaceStorage {
				// A storage buffer passed to a function needs VariablePointersStorageBuffer (SPIR-V 3.31).
				e.cap(capVariablePointersStorageBuffer)
				if e.ver < uint32(V13) {
					e.ext("SPV_KHR_variable_pointers")
				}
			}
			ptys = append(ptys, e.ptrType(p.Ty, block))
		} else {
			ptys = append(ptys, e.typ(p.Ty))
		}
	}
	ret := e.typ(f.Ret)
	fty := e.fnType(ret, ptys)
	fid := fids[f]
	e.name(fid, f.Name)
	put(&fs.body, opFunction, ret, fid, 0, fty)
	for i, p := range f.Params {
		id := e.newID()
		put(&fs.body, opFunctionParameter, ptys[i], id)
		fs.vals[p] = id
		e.name(id, p.Name)
	}
	for _, b := range f.Blocks {
		fs.blocks[b] = e.newID()
		for _, in := range b.Insts {
			if in.HasValue() {
				fs.vals[in] = e.newID()
			}
		}
	}
	fs.fused, fs.backTo = map[*ir.Block]*ir.Block{}, map[*ir.Block]*ir.Block{}
	var only map[*ir.Block]*ir.Block
	merges := map[*ir.Block]bool{}
	for _, b := range f.Blocks {
		if b.Structure == ir.StructSelection {
			merges[b.Merge] = true
		}
	}
	for _, h := range f.Blocks {
		if h.Structure != ir.StructLoop {
			continue
		}
		if only == nil {
			only = soleSuccessors(f)
		}
		if p := fusableLoop(h, only, merges); p != nil {
			fs.fused[h.Continue], fs.backTo[p] = p, h
			fs.blocks[h.Continue] = fs.blocks[p]
		}
	}
	marked := map[uint32]bool{}
	for bi, b := range f.Blocks {
		if _, skip := fs.fused[b]; skip {
			continue
		}
		put(&fs.body, opLabel, fs.blocks[b])
		fs.lastPos = ir.Pos{}
		if bi == 0 {
			for _, in := range b.Insts {
				if in.Op == ir.OpAlloca {
					put(&fs.body, opVariable, e.ptrType(in.Ty, false), fs.vals[in], scFunction)
					e.name(fs.vals[in], in.Name)
				}
			}
			if e.opt.Debug == DebugFull {
				e.diFunctionBody(f, fid, b)
			}
		}
		for _, in := range b.Insts {
			if e.err != nil {
				return
			}
			fs.pos = in.Pos
			if in.Op == ir.OpAlloca {
				continue
			}
			e.line(in)
			if in.Op.IsTerminator() {
				e.merge(b)
			}
			e.inst(in)
			if in.Relaxed && in.HasValue() {
				e.decorate(fs.vals[in], decRelaxed)
			}
			if in.NonUniform && in.HasValue() {
				e.cap(capShaderNonUniform)
				e.ext("SPV_EXT_descriptor_indexing")
				e.nonUniform(fs.vals[in], marked)
				if in.Op == ir.OpAccessChain {
					// The index of a non-uniform access chain is non-uniform too.
					for _, ix := range in.Args[1:] {
						if iv, ok := ix.(*ir.Inst); ok {
							e.nonUniform(fs.vals[iv], marked)
						}
					}
				}
			} else if in.Op == ir.OpLoad {
				// A value loaded through a non-uniform chain is non-uniform (SPIR-V: NonUniform on the index, the access
				// chain and the loaded object, as Vulkan's descriptor indexing rules ask).
				if ch, ok := in.Args[0].(*ir.Inst); ok && ch.Op == ir.OpAccessChain && ch.NonUniform {
					e.nonUniform(fs.vals[in], marked)
				}
			}
		}
	}
	put(&fs.body, opFunctionEnd)
	e.funcs = append(e.funcs, fs.body...)
}

// fusableLoop reports the condition block of a do-while that can serve as the loop's continue target and
// back-edge block at once. A do-while keeps its condition in a block of its own that ends in a conditional
// branch to an empty continue block (a plain branch back to the header) or to the loop's merge. A continue
// statement jumps to the condition block, and SPIR-V 2.11 only lets a continue construct leave through the
// merge when the continue target is itself the back-edge block, so the two blocks are emitted as one:
// OpBranchConditional condition header merge.
func fusableLoop(h *ir.Block, only map[*ir.Block]*ir.Block, merges map[*ir.Block]bool) *ir.Block {
	c := h.Continue
	if len(c.Insts) != 1 || c.Terminator() == nil || c.Terminator().Op != ir.OpBr || c.Terminator().Targets[0] != h {
		return nil
	}
	p := only[c]
	if p == nil || p == h || merges[p] { // a selection's merge block cannot be a continue target
		return nil
	}
	t := p.Terminator()
	if t == nil || t.Op != ir.OpCondBr || t.Targets[0] != c || t.Targets[1] != h.Merge {
		return nil
	}
	return p
}

// soleSuccessors maps each block with exactly one predecessor block to that predecessor.
func soleSuccessors(f *ir.Func) map[*ir.Block]*ir.Block {
	only := map[*ir.Block]*ir.Block{}
	many := map[*ir.Block]bool{}
	for _, b := range f.Blocks {
		for _, s := range b.Successors() {
			if p, ok := only[s]; ok && p != b {
				many[s] = true
			}
			only[s] = b
		}
	}
	for s := range many {
		delete(only, s)
	}
	return only
}

func (e *emitter) merge(b *ir.Block) {
	hint := func(sel bool) uint32 {
		switch b.Hint {
		case ir.HintUnroll:
			if !sel {
				return 1
			}
		case ir.HintDontUnroll:
			if !sel {
				return 2
			}
		case ir.HintFlatten:
			if sel {
				return 1
			}
		case ir.HintDontFlatten:
			if sel {
				return 2
			}
		}
		return 0
	}
	switch b.Structure {
	case ir.StructSelection:
		e.emit(opSelectionMerge, e.fs.blocks[b.Merge], hint(true))
	case ir.StructLoop:
		e.emit(opLoopMerge, e.fs.blocks[b.Merge], e.fs.blocks[b.Continue], hint(false))
	}
}

func (e *emitter) entryPoint(en *ir.EntryPoint, fid uint32, used map[*ir.Global]bool) {
	model := map[ir.Stage]uint32{ir.StageVertex: modelVertex, ir.StageFragment: modelFragment, ir.StageCompute: modelGLCompute}[en.Stage]
	// the interface: the globals this entry point's call tree uses
	_, local := e.reach([]*ir.EntryPoint{en})
	var iface []uint32
	writesDepth := false
	for _, g := range e.m.Globals {
		if !used[g] || !local[g] {
			continue
		}
		if e.ver >= uint32(V14) || g.Space == ir.SpaceInput || g.Space == ir.SpaceOutput {
			iface = append(iface, e.globalID[g])
		}
		if g.BuiltIn == ir.BuiltInFragDepth && g.Space == ir.SpaceOutput {
			writesDepth = true
		}
	}
	for _, g := range e.wideOrder {
		if used[g] && local[g] && e.ver >= uint32(V14) {
			iface = append(iface, e.globalID[e.wide[g]])
		}
	}
	put(&e.entries, opEntryPoint, append([]uint32{model, fid}, append(strWords(en.Name), iface...)...)...)
	switch en.Stage {
	case ir.StageCompute:
		put(&e.modes, opExecutionMode, fid, modeLocalSize, uint32(en.WorkgroupSize[0]), uint32(en.WorkgroupSize[1]), uint32(en.WorkgroupSize[2]))
	case ir.StageFragment:
		put(&e.modes, opExecutionMode, fid, modeOriginUpperLeft)
		if en.EarlyFragmentTests {
			put(&e.modes, opExecutionMode, fid, modeEarlyFragmentTests)
		}
		if writesDepth {
			put(&e.modes, opExecutionMode, fid, modeDepthReplacing)
			switch en.Depth {
			case ir.DepthGreater:
				put(&e.modes, opExecutionMode, fid, modeDepthGreater)
			case ir.DepthLess:
				put(&e.modes, opExecutionMode, fid, modeDepthLess)
			case ir.DepthUnchanged:
				put(&e.modes, opExecutionMode, fid, modeDepthUnchanged)
			}
		}
	}
	if e.vmm {
		e.cap(capVulkanMemoryModel)
		if e.ver < uint32(V15) {
			e.ext("SPV_KHR_vulkan_memory_model")
		}
	}
}

// nonUniform decorates id NonUniform once.
func (e *emitter) nonUniform(id uint32, done map[uint32]bool) {
	if id == 0 || done[id] {
		return
	}
	done[id] = true
	e.decorate(id, decNonUniform)
}
