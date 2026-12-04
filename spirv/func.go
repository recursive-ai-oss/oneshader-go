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
	pos      ir.Pos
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
			ptys = append(ptys, e.ptrType(p.Ty, false))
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
	for bi, b := range f.Blocks {
		put(&fs.body, opLabel, fs.blocks[b])
		if bi == 0 {
			for _, in := range b.Insts {
				if in.Op == ir.OpAlloca {
					put(&fs.body, opVariable, e.ptrType(in.Ty, false), fs.vals[in], scFunction)
					e.name(fs.vals[in], in.Name)
				}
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
			if in.Op.IsTerminator() {
				e.merge(b)
			}
			e.inst(in)
			if in.NonUniform && in.HasValue() {
				e.cap(capShaderNonUniform)
				if e.ver < uint32(V15) {
					e.ext("SPV_EXT_descriptor_indexing")
				}
				e.decorate(fs.vals[in], decNonUniform)
			}
		}
	}
	put(&fs.body, opFunctionEnd)
	e.funcs = append(e.funcs, fs.body...)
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
