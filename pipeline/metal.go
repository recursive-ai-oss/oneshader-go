package pipeline

import (
	"recursiveai.org/go/oneshader/shader"
)

// MetalKind is the Metal argument class of a resource.
type MetalKind uint8

// Metal argument classes.
const (
	MetalBuffer MetalKind = iota
	MetalTexture
	MetalSampler
)

// String returns "Buffer", "Texture" or "Sampler".
func (k MetalKind) String() string {
	switch k {
	case MetalTexture:
		return "Texture"
	case MetalSampler:
		return "Sampler"
	}
	return "Buffer"
}

// DescriptorStride is the size in bytes of one descriptor in a bindless argument buffer.
const DescriptorStride = 8

// MetalArgument is the Metal index of one resource in one stage.
type MetalArgument struct {
	Name         string
	Set, Binding uint32
	Kind         MetalKind
	// Index is the [[buffer(n)]], [[texture(n)]] or [[sampler(n)]] number; an array of N takes Index..Index+N-1.
	Index uint32
	Count uint32
	// IsArgumentBuffer marks a bindless array or heap: one buffer of DescriptorStride-byte descriptors, each
	// read as one of ElementKinds.
	IsArgumentBuffer bool
	DescriptorStride uint32
	ElementKinds     []shader.ResourceKind
}

// MetalPush says where to pass a stage's push-constant bytes (setVertexBytes, setFragmentBytes, setBytes).
type MetalPush struct {
	Name        string
	BufferIndex uint32
	Size        uint32
}

// MetalStage is one stage's arguments in declaration order.
type MetalStage struct {
	Stage     shader.Stage
	Arguments []MetalArgument
	Push      *MetalPush
}

// Find returns the argument at a Vulkan-style slot.
func (s *MetalStage) Find(set, binding uint32) (MetalArgument, bool) {
	for _, a := range s.Arguments {
		if a.Set == set && a.Binding == binding {
			return a, true
		}
	}
	return MetalArgument{}, false
}

// MetalLayout is the per-stage Metal view of a layout.
type MetalLayout struct {
	Stages    []MetalStage
	Subgroups shader.SubgroupOps
}

// Stage returns the layout of a stage, or nil when no entry point runs in it.
func (m *MetalLayout) Stage(s shader.Stage) *MetalStage {
	for i := range m.Stages {
		if m.Stages[i].Stage == s {
			return &m.Stages[i]
		}
	}
	return nil
}

func metalKind(r Resource) MetalKind {
	switch r.Kind {
	case shader.Sampler:
		return MetalSampler
	case shader.SampledTexture, shader.StorageTexture, shader.UniformTexelBuffer, shader.StorageTexelBuffer:
		return MetalTexture
	}
	return MetalBuffer
}

// Metal converts the layout to Metal argument indices per stage. It fails with MissingTarget when the shader
// was not compiled for MSL, and with ResourceConflict when two entry points of one stage disagree about a
// slot's index or two resources of a stage take one index (entry points of different files number their
// resources independently).
func (l *Layout) Metal() (*MetalLayout, error) {
	out := &MetalLayout{Subgroups: l.Subgroups}
	for _, st := range []shader.Stage{shader.Vertex, shader.Pixel, shader.Compute} {
		var ms *MetalStage
		for _, e := range l.Entries {
			if e.Stage != st {
				continue
			}
			if ms == nil {
				out.Stages = append(out.Stages, MetalStage{Stage: st})
				ms = &out.Stages[len(out.Stages)-1]
			}
			for _, r := range e.Resources {
				if r.MetalIndex == NoIndex {
					return nil, errf(MissingTarget, "pipeline: resource '%s' of entry point '%s' has no Metal index; compile the shader with the MSL target", r.Name, e.Name)
				}
				a := MetalArgument{Name: r.Name, Set: r.Set, Binding: r.Binding, Kind: metalKind(r), Index: r.MetalIndex, Count: r.Count}
				if r.Unbounded {
					a.Kind, a.Count, a.IsArgumentBuffer, a.DescriptorStride = MetalBuffer, 1, true, DescriptorStride
					a.ElementKinds = append([]shader.ResourceKind(nil), r.HeapKinds...)
					if len(a.ElementKinds) == 0 {
						a.ElementKinds = []shader.ResourceKind{r.Kind}
					}
				}
				if old, ok := ms.Find(r.Set, r.Binding); ok {
					if old.Index != a.Index || old.Kind != a.Kind {
						return nil, errf(ResourceConflict, "pipeline: set %d binding %d ('%s') takes Metal index %d in one %s entry point and %d in '%s'; compile the entry points together so they number resources alike",
							r.Set, r.Binding, r.Name, old.Index, st, a.Index, e.Name)
					}
					continue
				}
				for _, o := range ms.Arguments {
					if o.Kind == a.Kind && o.Index < a.Index+max(a.Count, 1) && a.Index < o.Index+max(o.Count, 1) {
						return nil, errf(ResourceConflict, "pipeline: '%s' and '%s' both take Metal %s index %d in the %s stage; compile the entry points together so they number resources alike",
							o.Name, a.Name, a.Kind, max(o.Index, a.Index), st)
					}
				}
				ms.Arguments = append(ms.Arguments, a)
			}
			if p := e.Push; p != nil {
				if p.MetalIndex == NoIndex {
					return nil, errf(MissingTarget, "pipeline: push-constant block '%s' of entry point '%s' has no Metal index; compile the shader with the MSL target", p.Name, e.Name)
				}
				if ms.Push != nil && ms.Push.BufferIndex != p.MetalIndex {
					return nil, errf(ResourceConflict, "pipeline: the %s stage's push constants are at Metal buffer %d in one entry point and %d in '%s'",
						st, ms.Push.BufferIndex, p.MetalIndex, e.Name)
				}
				if ms.Push == nil {
					ms.Push = &MetalPush{Name: p.Name, BufferIndex: p.MetalIndex, Size: p.Size}
				} else {
					ms.Push.Size = max(ms.Push.Size, p.Size)
				}
			}
		}
	}
	return out, nil
}
