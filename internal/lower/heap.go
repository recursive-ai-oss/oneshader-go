package lower

import (
	"errors"
	"recursiveai.org/go/oneshader/internal/core"
	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/layout"
	"strconv"
)

// Heap is a descriptor heap (ResourceDescriptorHeap or SamplerDescriptorHeap) as DXC's emulated mapping
// lays it out: one unbounded array global per resource type read from it, all at one binding.
type Heap struct {
	// Pos is where the heap is first used.
	Pos      ir.Pos
	Samplers bool
	Name     string
	Globals  []*ir.Global
	// Types lists the resource types read, in order of first use.
	Types   []layout.Type
	Set     int
	Binding int
}

// heapElement returns the unbounded array global of the heap for the resource type t.
func (l *lowerer) heapElement(samplers bool, t layout.Type, at ir.Pos) *ir.Global {
	i := 0
	if samplers {
		i = 1
	}
	h := l.heaps[i]
	if h == nil {
		h = &Heap{Samplers: samplers, Name: "ResourceDescriptorHeap"}
		if samplers {
			h.Name = "SamplerDescriptorHeap"
		}
		l.heaps[i] = h
	}
	for k, ty := range h.Types {
		if layout.Equal(ty, t) {
			return h.Globals[k]
		}
	}
	v := &sema.Var{Name: h.Name + "_" + sanitize(t.String()), Type: layout.Array(t, 0), Kind: sema.VarResource}
	n := len(l.res.Resources)
	l.declareResource(v)
	if len(l.res.Resources) == n+1 {
		l.res.Resources = l.res.Resources[:n] // the heap, not the element array, is the resource
	}
	g := l.globals[v]
	if g == nil {
		return nil
	}
	if h.Pos.Line == 0 {
		h.Pos = at // every element array of one heap is reported at the heap's first use
	}
	g.Pos = h.Pos
	h.Types = append(h.Types, t)
	h.Globals = append(h.Globals, g)
	return g
}

func sanitize(s string) string {
	b := []byte(s)
	for i, c := range b {
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9') {
			b[i] = '_'
		}
	}
	return string(b)
}

// placeHeaps gives each heap a binding: the requested one, else the first binding of set 0 that nothing
// else uses, after every other resource. A requested binding another resource uses is a collision.
func (l *lowerer) placeHeaps() {
	taken := map[[2]int]bool{}
	isHeap := map[*ir.Global]bool{}
	for _, h := range l.heaps {
		if h != nil {
			for _, g := range h.Globals {
				isHeap[g] = true
			}
		}
	}
	for _, g := range l.m.Globals {
		if !isHeap[g] && (g.Space == ir.SpaceUniform || g.Space == ir.SpaceStorage || g.Space == ir.SpaceUniformConstant) {
			taken[[2]int{g.Set, g.Binding}] = true
		}
	}
	req := [2]*[2]int{l.opts.ResourceHeap, l.opts.SamplerHeap}
	for i, h := range l.heaps {
		if h == nil {
			continue
		}
		var key [2]int
		if r := req[i]; r != nil {
			key = [2]int{r[1], r[0]}
			if taken[key] {
				l.bag.Add(core.Diagnostic{Severity: core.Error, Code: core.SemBindingCollision,
					Message: h.Name + " is bound at binding " + strconv.Itoa(key[1]) + " of set " + strconv.Itoa(key[0]) + ", which another resource uses; choose a free binding"})
				l.err = errCollision
			}
		} else {
			for taken[key] {
				key[1]++
			}
		}
		taken[key] = true
		h.Set, h.Binding = key[0], key[1]
		for _, g := range h.Globals {
			g.Set, g.Binding = key[0], key[1]
		}
	}
}

var errCollision = errors.New("lower: descriptor heap binding collision")
