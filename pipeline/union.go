package pipeline

import (
	"slices"

	"recursiveai.org/go/oneshader/shader"
)

// Limits on what a layout accepts, so hostile reflection cannot make a merge quadratic or huge.
const (
	maxEntries   = 4096
	maxResources = 1 << 16
)

// New merges the entry points of one pipeline: at most one per stage. Bindings at one slot must agree on
// kind, count and type and get the union of their stages; push-constant blocks of equal name and size are
// shared, others stay separate ranges.
func New(entries ...*EntryLayout) (*Layout, error) {
	seen := [3]string{}
	for _, e := range entries {
		if e == nil {
			return nil, errf(IncompleteReflection, "pipeline: nil entry layout")
		}
		if int(e.Stage) < len(seen) {
			if seen[e.Stage] != "" {
				return nil, errf(DuplicateStage, "pipeline: entry points %q and %q are both %s shaders; a pipeline has one per stage (NewUnion builds one layout for several)",
					seen[e.Stage], e.Name, stageName(e.Stage))
			}
			seen[e.Stage] = e.Name
		}
	}
	return build(entries, UnionOptions{}, false)
}

// NewUnion builds one layout for any number of entry points, several per stage. Resources at one slot that
// agree merge with united stages; a disagreement is a ResourceConflict naming both entry points and the slot.
// Push-constant blocks of equal name and size are shared; blocks of different structs merge into one range
// covering all their stages, sized to the largest, when the members that overlap in bytes have the same type
// at the same offset (this needs the Members an entry layout made from reflection carries).
func NewUnion(entries []*EntryLayout, opt UnionOptions) (*Layout, error) {
	return build(entries, opt, true)
}

type slotRes struct {
	r     Resource
	owner string
}

func build(entries []*EntryLayout, opt UnionOptions, union bool) (*Layout, error) {
	if len(entries) == 0 {
		return nil, errf(NoEntryPoints, "pipeline: no entry points; give at least one entry layout")
	}
	if len(entries) > maxEntries {
		return nil, errf(Unsupported, "pipeline: %d entry points exceed the limit of %d", len(entries), maxEntries)
	}
	l := &Layout{Entries: slices.Clone(entries)}
	bySlot := map[Slot]*slotRes{}
	var order []Slot
	total := 0
	for _, e := range entries {
		if e == nil {
			return nil, errf(IncompleteReflection, "pipeline: nil entry layout")
		}
		l.Features |= e.Features
		l.Subgroups |= e.Subgroups
		total += len(e.Resources)
		if total > maxResources {
			return nil, errf(Unsupported, "pipeline: more than %d resources", maxResources)
		}
		for _, r := range e.Resources {
			s := Slot{r.Set, r.Binding}
			cur, ok := bySlot[s]
			if !ok {
				c := r
				c.HeapKinds = slices.Clone(r.HeapKinds)
				if c.Dimension != DimNone {
					c.Dimensions = []Dimension{c.Dimension}
				}
				bySlot[s] = &slotRes{c, e.Name}
				order = append(order, s)
				continue
			}
			if err := merge(&cur.r, cur.owner, r, e.Name, opt); err != nil {
				return nil, err
			}
		}
		if e.Push != nil {
			if err := addPush(l, e, union); err != nil {
				return nil, err
			}
		}
	}
	slices.SortFunc(order, func(a, b Slot) int {
		if a.Set != b.Set {
			return cmp32(a.Set, b.Set)
		}
		return cmp32(a.Binding, b.Binding)
	})
	for _, s := range order {
		if n := len(l.Groups); n == 0 || l.Groups[n-1].Set != s.Set {
			l.Groups = append(l.Groups, Group{Set: s.Set})
		}
		g := &l.Groups[len(l.Groups)-1]
		g.Resources = append(g.Resources, bySlot[s].r)
	}
	return l, nil
}

func cmp32(a, b uint32) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}

func describe(r Resource) string {
	s := r.Kind.String()
	switch {
	case r.Unbounded:
		s += " x unbounded"
	case r.Count != 1:
		s += " x" + itoa(r.Count)
	}
	if r.Dimension != DimNone {
		s += ", " + r.Dimension.String()
	}
	if r.Texel != TexelNone {
		s += ", " + r.Texel.String()
	}
	if r.Comparison {
		s += ", comparison"
	}
	if r.StorageFormat != "" {
		s += ", format " + r.StorageFormat
	}
	return s
}

func itoa(v uint32) string {
	var b [10]byte
	i := len(b)
	for {
		i--
		b[i] = byte('0' + v%10)
		v /= 10
		if v == 0 {
			break
		}
	}
	return string(b[i:])
}

func conflict(a Resource, ao string, b Resource, bo string, hint string) *Error {
	return errf(ResourceConflict, "pipeline: set %d binding %d is '%s' (%s) in entry point '%s' and '%s' (%s) in entry point '%s'. %s",
		a.Set, a.Binding, a.Name, describe(a), ao, b.Name, describe(b), bo, hint)
}

func isStorageBuf(k shader.ResourceKind) bool {
	return k == shader.ReadOnlyStorageBuffer || k == shader.StorageBuffer
}

func merge(cur *Resource, owner string, r Resource, ro string, opt UnionOptions) error {
	const same = "Entry points that run in one pipeline must declare the same resource at one slot; give one of them another [[vk::binding]] or register."
	a, b := *cur, r
	if a.Kind != b.Kind {
		if opt.MergeStorageAccess && isStorageBuf(a.Kind) && isStorageBuf(b.Kind) {
			cur.Kind = shader.StorageBuffer
			cur.MergedAccess = true
		} else {
			hint := same
			if isStorageBuf(a.Kind) && isStorageBuf(b.Kind) {
				hint += " UnionOptions.MergeStorageAccess merges read-only and read-write buffers."
			}
			return conflict(a, owner, b, ro, hint)
		}
	}
	if a.Count != b.Count || a.Unbounded != b.Unbounded || a.Heap != b.Heap {
		return conflict(a, owner, b, ro, same)
	}
	if a.Dimension != b.Dimension {
		if !opt.IgnoreTextureDimension {
			return conflict(a, owner, b, ro, same+" UnionOptions.IgnoreTextureDimension lets differing texture dimensions share a slot.")
		}
		if !slices.Contains(cur.Dimensions, b.Dimension) {
			cur.Dimensions = append(cur.Dimensions, b.Dimension)
		}
	}
	if a.Texel != b.Texel || a.Comparison != b.Comparison || a.StorageFormat != b.StorageFormat {
		return conflict(a, owner, b, ro, same)
	}
	cur.Stages |= b.Stages
	cur.DynamicOffset = cur.DynamicOffset || b.DynamicOffset
	return nil
}

func addPush(l *Layout, e *EntryLayout, union bool) error {
	p := *e.Push
	p.Stages |= 1 << e.Stage
	p.Members = slices.Clone(p.Members)
	for i := range l.Push {
		q := &l.Push[i]
		if q.Name == p.Name && q.Size == p.Size {
			if union && q.Members != nil && p.Members != nil {
				if err := mergeMembers(q, p, e.Name); err != nil {
					return err
				}
			}
			q.Stages |= p.Stages
			fillSlots(q, p)
			return nil
		}
	}
	if !union || len(l.Push) == 0 {
		l.Push = append(l.Push, p)
		return nil
	}
	q := &l.Push[0]
	if q.Members == nil || p.Members == nil {
		return errf(PushConstantConflict, "pipeline: push-constant blocks '%s' (%d bytes) and '%s' (%d bytes, entry point '%s') have different names or sizes, and a layout built by hand does not know its block's type; use the entry layout from the compiler's reflection, or give both blocks one name and size",
			q.Name, q.Size, p.Name, p.Size, e.Name)
	}
	if err := mergeMembers(q, p, e.Name); err != nil {
		return err
	}
	q.Size = max(q.Size, p.Size)
	q.Stages |= p.Stages
	fillSlots(q, p)
	return nil
}

func fillSlots(q *PushBlock, p PushBlock) {
	if q.MetalIndex == NoIndex {
		q.MetalIndex = p.MetalIndex
	}
	if !q.HasWGSL && p.HasWGSL {
		q.HasWGSL, q.WGSLGroup, q.WGSLBinding = true, p.WGSLGroup, p.WGSLBinding
	}
}

// mergeMembers checks that the members of two blocks that overlap in bytes have the same type at the same
// offset and adds p's members to q.
func mergeMembers(q *PushBlock, p PushBlock, entry string) error {
	for _, x := range q.Members {
		for _, y := range p.Members {
			if x.Offset < y.Offset+y.Size && y.Offset < x.Offset+x.Size && (x.Offset != y.Offset || x.Type != y.Type) {
				return errf(PushConstantConflict, "pipeline: push-constant blocks '%s' and '%s' (entry point '%s') overlap with different types: %s at byte %d against %s at byte %d. Make the members that share bytes the same type at the same offset",
					q.Name, p.Name, entry, x.Type, x.Offset, y.Type, y.Offset)
			}
		}
	}
	for _, y := range p.Members {
		if !slices.Contains(q.Members, y) {
			q.Members = append(q.Members, y)
		}
	}
	if len(q.Members) > 8192 {
		return errf(PushConstantConflict, "pipeline: push-constant block types are too large to merge")
	}
	return nil
}

func stageNames(s shader.StageSet) []string {
	var out []string
	for _, st := range []shader.Stage{shader.Vertex, shader.Pixel, shader.Compute} {
		if s.Has(st) {
			out = append(out, st.String())
		}
	}
	return out
}

// StageNames lists the stages of a set by name, in stage order.
func StageNames(s shader.StageSet) []string { return stageNames(s) }
