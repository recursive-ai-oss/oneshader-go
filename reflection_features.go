package oneshader

import "recursiveai.org/go/oneshader/ir"

// featureScan collects what the code an entry point reaches needs from the device.
type featureScan struct {
	features DeviceFeatures
	subgroup SubgroupOps
	seen     map[*ir.Type]bool
}

// typeFeatures records the 16-bit, 64-bit and bfloat16 scalars and cooperative matrices inside t.
func (s *featureScan) typeFeatures(t *ir.Type) {
	if t == nil || s.seen[t] {
		return
	}
	s.seen[t] = true
	switch t.Kind {
	case ir.KFloat:
		switch {
		case t.BF16:
			s.features |= FeatureBFloat16
		case t.Width == 16:
			s.features |= FeatureFloat16
		case t.Width == 64:
			s.features |= FeatureFloat64
		}
	case ir.KInt:
		switch t.Width {
		case 16:
			s.features |= FeatureInt16
		case 64:
			s.features |= FeatureInt64
		}
	case ir.KCoop:
		s.features |= FeatureCooperativeMatrix | FeatureVulkanMemoryModel
		if t.Elem != nil && t.Elem.BF16 {
			s.features |= FeatureBFloat16CooperativeMatrix
		}
	}
	s.typeFeatures(t.Elem)
	for _, f := range t.Fields {
		s.typeFeatures(f.Type)
	}
}

// has16 reports whether t holds a 16-bit scalar of any kind.
func has16(t *ir.Type, seen map[*ir.Type]bool) bool {
	if t == nil || seen[t] {
		return false
	}
	seen[t] = true
	if (t.Kind == ir.KFloat || t.Kind == ir.KInt) && t.Width == 16 {
		return true
	}
	if has16(t.Elem, seen) {
		return true
	}
	for _, f := range t.Fields {
		if has16(f.Type, seen) {
			return true
		}
	}
	return false
}

// scanFeatures walks the entry point's reachable code and the globals it uses.
func scanFeatures(e *ir.EntryPoint, uses map[ir.Value]bool, heapKinds int) (DeviceFeatures, SubgroupOps) {
	s := &featureScan{seen: map[*ir.Type]bool{}}
	done := map[*ir.Func]bool{}
	var walk func(f *ir.Func)
	walk = func(f *ir.Func) {
		if done[f] {
			return
		}
		done[f] = true
		for _, b := range f.Blocks {
			for _, in := range b.Insts {
				s.typeFeatures(in.Ty)
				for _, a := range in.Args {
					if a != nil && a.Type() != nil && in.Op != ir.OpStore {
						s.typeFeatures(a.Type())
					}
				}
				switch in.Op {
				case ir.OpAtomic:
					if len(in.Args) > 1 && in.Args[1] != nil && in.Args[1].Type() != nil && in.Args[1].Type().Width == 64 {
						s.features |= FeatureInt64Atomics
					}
				case ir.OpWave:
					s.subgroup |= waveClass(ir.WaveKind(in.Kind))
				case ir.OpIntrinsic:
					if k := ir.Intrinsic(in.Kind); k == ir.IntrDot4AddI8Packed || k == ir.IntrDot4AddU8Packed {
						s.features |= FeatureIntegerDotProduct
					}
				case ir.OpCoopLoad, ir.OpCoopStore, ir.OpCoopMulAdd, ir.OpCoopLength:
					s.features |= FeatureCooperativeMatrix | FeatureVulkanMemoryModel | FeatureFullSubgroups
				}
				if in.NonUniform {
					s.features |= FeatureNonUniformIndexing
				}
				if in.Callee != nil {
					walk(in.Callee)
				}
			}
		}
	}
	walk(e.Func)
	if e.FullSubgroups {
		s.features |= FeatureFullSubgroups
	}
	for v := range uses {
		g, ok := v.(*ir.Global)
		if !ok {
			continue
		}
		s.typeFeatures(g.Pointee)
		switch g.Space {
		case ir.SpaceStorage, ir.SpaceUniform, ir.SpacePushConstant, ir.SpaceInput, ir.SpaceOutput:
			if has16(g.Pointee, map[*ir.Type]bool{}) {
				switch g.Space {
				case ir.SpaceStorage:
					s.features |= FeatureStorageBuffer16
				case ir.SpaceUniform:
					s.features |= FeatureUniformBuffer16
				case ir.SpacePushConstant:
					s.features |= FeaturePushConstant16
				default:
					s.features |= FeatureInputOutput16
				}
			}
		}
		if g.Pointee != nil && g.Pointee.Kind == ir.KArray && g.Pointee.N == 0 && g.Space != ir.SpaceInput && g.Space != ir.SpaceOutput {
			s.features |= FeatureRuntimeDescriptorArray
		}
		if g.BuiltIn == ir.BuiltInSubgroupLocalInvocationID || g.BuiltIn == ir.BuiltInSubgroupSize {
			s.subgroup |= SubgroupBasic
		}
	}
	if heapKinds > 1 {
		s.features |= FeatureMutableDescriptorType
	}
	return s.features, s.subgroup
}

// waveClass maps a subgroup operation to the class of subgroup capability it needs.
func waveClass(k ir.WaveKind) SubgroupOps {
	switch k {
	case ir.WaveIsFirstLane:
		return SubgroupBasic
	case ir.WaveAnyTrue, ir.WaveAllTrue, ir.WaveAllEqual:
		return SubgroupVote
	case ir.WaveBallot, ir.WaveReadFirst, ir.WaveCountBits, ir.WavePrefixCountBits:
		return SubgroupBallot
	case ir.WaveReadLaneAt:
		return SubgroupShuffle
	case ir.QuadSwapX, ir.QuadSwapY, ir.QuadSwapDiagonal, ir.QuadReadLaneAt:
		return SubgroupQuad
	}
	return SubgroupArithmetic
}
