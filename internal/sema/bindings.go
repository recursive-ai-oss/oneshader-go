package sema

import (
	"recursiveai.org/go/oneshader/internal/core"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

// globalsName is the name of the implicit constant buffer that holds uniform globals declared outside any cbuffer.
const globalsName = "Globals"

// implicitGlobals gathers the plain uniform globals (neither static, groupshared, push constants, specialization
// constants nor folded constants) into one implicit constant buffer, as HLSL does. Run it before function bodies
// are checked, so every use sees a constant-buffer member.
func (c *checker) implicitGlobals() {
	var members []*Var
	for _, v := range c.info.Globals {
		if v.Kind != VarGlobal || v.PushConstant || v.Mods&(syntax.ModStatic|syntax.ModGroupShared) != 0 {
			continue
		}
		if containsResource(v.Type) || v.Mods&syntax.ModConst != 0 && v.Const != nil {
			continue
		}
		members = append(members, v)
	}
	if len(members) == 0 {
		return
	}
	cb := &CBuffer{Name: globalsName}
	st := layout.NewStruct(globalsName, nil)
	cb.Struct = st
	fields := make([]layout.Field, 0, len(members))
	for _, v := range members {
		v.Kind = VarCBufferItem
		v.CBuffer = cb
		cb.Members = append(cb.Members, v)
		f := layout.Field{Name: v.Name, Type: v.Type}
		switch {
		case v.Mods&syntax.ModRowMajor != 0:
			f.Packing = layout.PackRowMajor
		case v.Mods&syntax.ModColumnMajor != 0:
			f.Packing = layout.PackColumnMajor
		}
		fields = append(fields, f)
	}
	st.SetFields(fields)
	opts := layout.Options{Enable16BitTypes: c.opts.Enable16BitTypes, DefaultMatrixPacking: c.packing}
	lay, err := layout.Compute(st, layout.RulesConstant, opts)
	if err != nil {
		c.errorf(core.SemBadLayout, members[0].Span, "%s", err.Error())
		return
	}
	cb.Layout = lay
	c.info.CBuffers = append(c.info.CBuffers, cb)
}

// numberBindings gives every resource and constant buffer with neither a register nor [[vk::binding]] the lowest
// binding of set 0 that no explicit binding uses, in declaration order, and every append or consume counter
// without [[vk::counter_binding]] the next binding after all of those in its buffer's set. The numbers are stored
// as VkBinding / CounterBinding so every later stage reads one source of truth.
func (c *checker) numberBindings() {
	type item struct {
		v  *Var
		cb *CBuffer
	}
	var items []item
	seen := map[*CBuffer]bool{}
	for _, v := range c.info.Globals {
		switch {
		case v.Kind == VarResource && !v.PushConstant:
			items = append(items, item{v: v})
		case v.Kind == VarCBufferItem && v.CBuffer != nil && !seen[v.CBuffer]:
			seen[v.CBuffer] = true
			items = append(items, item{cb: v.CBuffer})
		}
	}
	taken := map[[2]int]bool{}
	explicit := func(vk *VkBinding, reg *syntax.RegisterAnnotation) (set, binding int, ok bool) {
		switch {
		case vk != nil:
			return vk.Set, vk.Binding, true
		case reg != nil:
			return reg.Space, reg.Index, true
		}
		return 0, 0, false
	}
	maxIn := map[int]int{}
	note := func(set, b int) {
		taken[[2]int{set, b}] = true
		if m, ok := maxIn[set]; !ok || b > m {
			maxIn[set] = b
		}
	}
	for _, it := range items {
		var s, b int
		var ok bool
		if it.v != nil {
			s, b, ok = explicit(it.v.VkBinding, it.v.Register)
			if it.v.CounterBinding != nil {
				note(s, it.v.CounterBinding.Binding)
			}
		} else {
			s, b, ok = explicit(it.cb.VkBinding, it.cb.Register)
		}
		if ok {
			note(s, b)
		}
	}
	next := 0
	for _, it := range items {
		var vk **VkBinding
		var has bool
		if it.v != nil {
			vk, has = &it.v.VkBinding, it.v.VkBinding != nil || it.v.Register != nil
		} else {
			vk, has = &it.cb.VkBinding, it.cb.VkBinding != nil || it.cb.Register != nil
		}
		if has {
			continue
		}
		for taken[[2]int{0, next}] {
			next++
		}
		*vk = &VkBinding{Binding: next}
		note(0, next)
	}
	for _, it := range items {
		if it.v == nil {
			continue
		}
		t, ok := it.v.Type.(*layout.ResourceType)
		if !ok || (t.Resource != layout.AppendStructuredBuffer && t.Resource != layout.ConsumeStructuredBuffer) {
			continue
		}
		s, _, _ := explicit(it.v.VkBinding, it.v.Register)
		if it.v.CounterBinding == nil {
			n := 0
			if m, ok := maxIn[s]; ok {
				n = m + 1
			}
			it.v.CounterBinding = &VkBinding{Binding: n}
			note(s, n)
		}
		it.v.CounterBinding.Set = s
	}
}
