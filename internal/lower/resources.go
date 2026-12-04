package lower

import (
	"strings"

	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

func (fc *fn) resourceIndexPlace(x *syntax.IndexExpr, t *layout.ResourceType) (place, bool) {
	switch t.Resource {
	case layout.StructuredBuffer, layout.RWStructuredBuffer:
		h := fc.handle(x.X)
		return place{ptr: fc.b.Chain(h, fc.m().Int(0), fc.indexValue(x.Index))}, true
	case layout.ConstantBuffer:
		return place{}, false
	}
	if t.Resource.IsTexture() || t.Resource == layout.BufferResource || t.Resource == layout.RWBuffer {
		h := fc.handle(x.X)
		return place{img: h, coord: fc.coordFor(h, x.Index, false), imgT: t.Element}, true
	}
	return place{}, false
}

// fitVec cuts a vector result to the HLSL type ret (a scalar or shorter vector).
func (fc *fn) fitVec(v ir.Value, ret layout.Type) ir.Value {
	rt := fc.it(ret)
	if v == nil || v.Type() == rt {
		return v
	}
	vt := v.Type()
	if vt.Kind == ir.KVector {
		if rt.Kind == ir.KVector && rt.N < vt.N {
			idx := make([]int64, rt.N)
			for i := range idx {
				idx[i] = int64(i)
			}
			v = fc.b.Shuffle(v, v, idx...)
		} else if rt.Kind != ir.KVector {
			v = fc.b.Extract(v, 0)
		}
		if v.Type() != rt {
			v = fc.b.Convert(rt, v)
		}
	}
	return v
}

func (fc *fn) texLoadPlace(p place, t layout.Type) ir.Value {
	v := fc.b.Inst(ir.OpTexLoad, 0, nil, nil, p.img, fc.texCoord(p.img, p.coord))
	return fc.fitVec(v, t)
}

// texCoord converts a coordinate to the integer type texel fetches take.
func (fc *fn) texCoord(img, c ir.Value) ir.Value { return fc.intCoord(c) }

// intCoord converts a texel coordinate to signed 32-bit integers.
func (fc *fn) intCoord(c ir.Value) ir.Value {
	t := c.Type()
	i32 := fc.m().Types.I32
	if t.ScalarOf() == i32 {
		return c
	}
	if t.Kind == ir.KVector {
		return fc.b.Convert(fc.m().Types.Vector(i32, t.N), c)
	}
	return fc.b.Convert(i32, c)
}

func (fc *fn) offsetImm(e syntax.Expr) []int64 {
	if e == nil {
		return nil
	}
	if c := fc.body.Consts[e]; c != nil {
		return []int64{intOf(c)}
	}
	var out []int64
	if ce, ok := e.(*syntax.ConstructExpr); ok {
		for _, a := range ce.Args {
			if c := fc.body.Consts[a]; c != nil {
				out = append(out, intOf(c))
			} else {
				return nil
			}
		}
	}
	if call, ok := e.(*syntax.CallExpr); ok {
		for _, a := range call.Args {
			if c := fc.body.Consts[a]; c != nil {
				out = append(out, intOf(c))
			} else {
				return nil
			}
		}
	}
	return out
}

func (fc *fn) method(x *syntax.CallExpr, c *sema.Callee) ir.Value {
	i := strings.IndexByte(c.Intrinsic, '.')
	kind, name := c.Intrinsic[:i], c.Intrinsic[i+1:]
	if kind == "CooperativeMatrix" {
		return fc.coop(x, c, name)
	}
	recv := c.Receiver
	rt, _ := fc.tt(recv).(*layout.ResourceType)
	if rt == nil {
		fc.fail(x, "method on a non-resource")
		return nil
	}
	h := fc.handle(recv)
	arg := func(i int) syntax.Expr { return x.Args[i] }
	switch rt.Resource {
	case layout.ByteAddressBuffer, layout.RWByteAddressBuffer:
		return fc.byteAddress(x, h, name, c.Ret)
	case layout.AppendStructuredBuffer, layout.ConsumeStructuredBuffer:
		if name == "GetDimensions" {
			return fc.getDimensions(x, rt, h)
		}
		return fc.appendConsume(x, rt, recv, h, name)
	case layout.StructuredBuffer, layout.RWStructuredBuffer, layout.BufferResource, layout.RWBuffer:
		if name == "Load" {
			p, _ := fc.resourceIndexPlace(&syntax.IndexExpr{X: recv, Index: arg(0)}, rt)
			return fc.loadPlace(p, c.Ret)
		}
	}
	switch name {
	case "Sample", "SampleBias", "SampleLevel", "SampleGrad", "SampleCmp", "SampleCmpLevelZero":
		smp := fc.handle(arg(0))
		coord := fc.coordFor(h, arg(1), true)
		ops := map[string]ir.Op{"Sample": ir.OpTexSample, "SampleBias": ir.OpTexSampleBias, "SampleLevel": ir.OpTexSampleLevel,
			"SampleGrad": ir.OpTexSampleGrad, "SampleCmp": ir.OpTexSampleCmp, "SampleCmpLevelZero": ir.OpTexSampleCmpLvl0}
		args := []ir.Value{h, smp, coord}
		next := 2
		extra := map[string]int{"SampleBias": 1, "SampleLevel": 1, "SampleGrad": 2, "SampleCmp": 1, "SampleCmpLevelZero": 1}[name]
		f32 := fc.m().Types.F32
		for k := 0; k < extra; k++ {
			a := fc.rv(arg(next + k))
			if name == "SampleGrad" {
				args = append(args, a)
				continue
			}
			args = append(args, fc.convScalar(a, f32))
		}
		var imm []int64
		if next+extra < len(x.Args) {
			imm = fc.offsetImm(arg(next + extra))
		}
		v := fc.b.Inst(ops[name], 0, nil, imm, args...)
		return fc.fitVec(v, c.Ret)
	case "GatherCmp", "GatherCmpRed", "GatherCmpGreen", "GatherCmpBlue", "GatherCmpAlpha":
		// A comparison gather always reads the first component; the others are the same call in HLSL.
		imm := []int64{0}
		if len(x.Args) > 3 {
			imm = append(imm, fc.offsetImm(arg(3))...)
		}
		ref := fc.convScalar(fc.rv(arg(2)), fc.m().Types.F32)
		return fc.b.Inst(ir.OpTexGatherCmp, 0, nil, imm, h, fc.handle(arg(0)), fc.coordFor(h, arg(1), true), ref)
	case "CalculateLevelOfDetail", "CalculateLevelOfDetailUnclamped":
		d := h.Type().Elem
		n := map[ir.Dim]int{ir.Dim1D: 1, ir.Dim2D: 2, ir.Dim3D: 3, ir.DimCube: 3}[d.Dim]
		f32 := fc.m().Types.F32
		var want *ir.Type = f32
		if n > 1 {
			want = fc.m().Types.Vector(f32, n)
		}
		lod := fc.b.Inst(ir.OpTexQueryLod, 0, nil, nil, h, fc.handle(arg(0)), fc.fitTo(fc.rv(arg(1)), want))
		i := int64(0)
		if name == "CalculateLevelOfDetailUnclamped" {
			i = 1
		}
		return fc.b.Extract(lod, i)
	case "Gather", "GatherRed", "GatherGreen", "GatherBlue", "GatherAlpha":
		comp := map[string]int64{"Gather": 0, "GatherRed": 0, "GatherGreen": 1, "GatherBlue": 2, "GatherAlpha": 3}[name]
		imm := []int64{comp}
		if len(x.Args) > 2 {
			imm = append(imm, fc.offsetImm(arg(2))...)
		}
		return fc.b.Inst(ir.OpTexGather, 0, nil, imm, h, fc.handle(arg(0)), fc.coordFor(h, arg(1), true))
	case "Load":
		isMS := rt.Resource == layout.Texture2DMS || rt.Resource == layout.Texture2DMSArray
		extra := 1
		if rt.Resource.IsReadWrite() || rt.Resource == layout.BufferResource || isMS {
			extra = 0
		}
		coord := fc.coordForN(h, arg(0), false, extra)
		var args []ir.Value
		switch {
		case rt.Resource.IsReadWrite() || rt.Resource == layout.BufferResource:
			args = []ir.Value{h, coord}
		case isMS:
			args = []ir.Value{h, coord, fc.convScalar(fc.rv(arg(1)), fc.m().Types.I32)}
		default:
			ct := coord.Type()
			n := ct.N
			idx := make([]int64, n-1)
			for k := range idx {
				idx[k] = int64(k)
			}
			var pc ir.Value = coord
			if n-1 == 1 {
				pc = fc.b.Extract(coord, 0)
			} else {
				pc = fc.b.Shuffle(coord, coord, idx...)
			}
			args = []ir.Value{h, pc, fc.b.Extract(coord, int64(n-1))}
		}
		var imm []int64
		if !isMS && len(x.Args) > 1 {
			imm = fc.offsetImm(arg(len(x.Args) - 1))
		}
		return fc.fitVec(fc.b.Inst(ir.OpTexLoad, 0, nil, imm, args...), c.Ret)
	case "GetDimensions":
		return fc.getDimensions(x, rt, h)
	}
	fc.fail(x, "method '%s.%s' is not lowered yet", kind, name)
	return nil
}

func (fc *fn) getDimensions(x *syntax.CallExpr, rt *layout.ResourceType, h ir.Value) ir.Value {
	ts := fc.m().Types
	if rt.Resource.IsTexture() || rt.Resource == layout.BufferResource || rt.Resource == layout.RWBuffer {
		args := x.Args
		var level ir.Value
		hasLevels := false
		withMip := len(args) >= 3 && !rt.Resource.IsReadWrite() && rt.Resource != layout.Texture2DMS && rt.Resource != layout.Texture2DMSArray
		if withMip {
			level = fc.rvAs(args[0], layout.Scalar(layout.UInt))
			args = args[1:]
			hasLevels = true
		}
		var size ir.Value
		sty := ts.U32
		if im := h.Type(); im != nil && im.Kind == ir.KPointer && im.Elem.Kind == ir.KImage {
			n := 1
			switch im.Elem.Dim {
			case ir.Dim2D, ir.DimSubpass, ir.DimCube:
				n = 2
			case ir.Dim3D:
				n = 3
			}
			if im.Elem.Arrayed {
				n++
			}
			if n > 1 {
				sty = ts.Vector(ts.U32, n)
			}
		}
		if level != nil {
			size = fc.b.Inst(ir.OpTexQuerySize, 0, sty, nil, h, level)
		} else {
			size = fc.b.Inst(ir.OpTexQuerySize, 0, sty, nil, h)
		}
		comps := fc.scalars(size)
		for i, a := range args {
			var v ir.Value
			switch {
			case i < len(comps):
				v = comps[i]
			case hasLevels && i == len(comps):
				v = fc.b.Inst(ir.OpTexQueryLevels, 0, ts.U32, nil, h)
			default:
				v = fc.b.Inst(ir.OpTexQuerySamples, 0, ts.U32, nil, h)
			}
			if p, ok := fc.place(a); ok {
				fc.storePlace(p, fc.convScalar(v, fc.it(fc.tt(a))))
			}
		}
		return nil
	}
	// Structured and byte-address buffers: element count and stride, or the byte size.
	n := fc.b.Inst(ir.OpBufferLength, 0, nil, nil, h)
	bt := h.Type().Elem
	arr := bt.Fields[len(bt.Fields)-1].Type
	var vals []ir.Value
	if rt.Resource == layout.ByteAddressBuffer || rt.Resource == layout.RWByteAddressBuffer {
		vals = []ir.Value{fc.b.Bin(ir.OpMul, n, fc.m().Uint(4))}
	} else {
		vals = []ir.Value{n, fc.m().Uint(uint32(arr.Stride))}
	}
	for i, a := range x.Args {
		if p, ok := fc.place(a); ok && i < len(vals) {
			fc.storePlace(p, fc.convScalar(vals[i], fc.it(fc.tt(a))))
		}
	}
	return nil
}

func (fc *fn) byteAddress(x *syntax.CallExpr, h ir.Value, name string, ret layout.Type) ir.Value {
	ts := fc.m().Types
	addr := fc.rvAs(x.Args[0], layout.Scalar(layout.UInt))
	word := fc.b.Bin(ir.OpShr, addr, fc.m().Uint(2))
	at := func(k int) ir.Value {
		w := word
		if k > 0 {
			w = fc.b.Bin(ir.OpAdd, word, fc.m().Uint(uint32(k)))
		}
		return fc.b.Chain(h, fc.m().Int(0), w)
	}
	if name == "Load" && ret != nil && !isPlainUint(ret) {
		return fc.byteLoadTyped(x, ret, at)
	}
	if name == "Store" && !isPlainUint(fc.tt(x.Args[1])) {
		fc.byteStoreTyped(x, at)
		return nil
	}
	switch name {
	case "Load", "Load2", "Load3", "Load4":
		n := 1
		if len(name) > 4 {
			n = int(name[4] - '0')
		}
		parts := make([]ir.Value, n)
		for k := range parts {
			parts[k] = fc.b.Load(at(k))
		}
		if n == 1 {
			return parts[0]
		}
		return fc.b.Construct(ts.Vector(ts.U32, n), parts...)
	case "Store", "Store2", "Store3", "Store4":
		n := 1
		if len(name) > 5 {
			n = int(name[5] - '0')
		}
		vt := layout.Type(layout.Scalar(layout.UInt))
		if n > 1 {
			vt = layout.Vector(layout.Scalar(layout.UInt), n)
		}
		v := fc.rvAs(x.Args[1], vt)
		sc := fc.scalars(v)
		for k := 0; k < n && k < len(sc); k++ {
			fc.b.Store(at(k), sc[k])
		}
		return nil
	}
	if strings.HasPrefix(name, "Interlocked") && strings.HasSuffix(name, "64") {
		// SM 6.6: the 64-bit value in the two words at the byte offset, which must be a multiple of 8.
		wide := []int64{2}
		u := layout.Scalar(layout.UInt64)
		var old ir.Value
		switch base := strings.TrimSuffix(name, "64"); base {
		case "InterlockedCompareExchange", "InterlockedCompareStore":
			old = fc.b.Inst(ir.OpAtomicCompEx, 0, nil, wide, at(0), fc.rvAs(x.Args[1], u), fc.rvAs(x.Args[2], u))
			if base == "InterlockedCompareExchange" && len(x.Args) > 3 {
				if p, ok := fc.place(x.Args[3]); ok {
					fc.storePlace(p, fc.convScalar(old, fc.it(fc.tt(x.Args[3]))))
				}
			}
		default:
			kinds := map[string]ir.AtomicKind{"InterlockedAdd": ir.AtomicAdd, "InterlockedAnd": ir.AtomicAnd, "InterlockedOr": ir.AtomicOr,
				"InterlockedXor": ir.AtomicXor, "InterlockedMin": ir.AtomicMin, "InterlockedMax": ir.AtomicMax, "InterlockedExchange": ir.AtomicExchange}
			k, ok := kinds[base]
			if !ok {
				fc.fail(x, "byte-address method '%s' is not lowered yet", name)
				return nil
			}
			old = fc.b.Inst(ir.OpAtomic, uint8(k), nil, wide, at(0), fc.rvAs(x.Args[1], u))
			if len(x.Args) > 2 {
				if p, ok := fc.place(x.Args[2]); ok {
					fc.storePlace(p, fc.convScalar(old, fc.it(fc.tt(x.Args[2]))))
				}
			}
		}
		return nil
	}
	if strings.HasPrefix(name, "Interlocked") {
		kinds := map[string]ir.AtomicKind{"InterlockedAdd": ir.AtomicAdd, "InterlockedAnd": ir.AtomicAnd, "InterlockedOr": ir.AtomicOr,
			"InterlockedXor": ir.AtomicXor, "InterlockedMin": ir.AtomicMin, "InterlockedMax": ir.AtomicMax, "InterlockedExchange": ir.AtomicExchange}
		if name == "InterlockedCompareExchange" || name == "InterlockedCompareStore" {
			u := layout.Scalar(layout.UInt)
			old := fc.b.Inst(ir.OpAtomicCompEx, 0, nil, nil, at(0), fc.rvAs(x.Args[1], u), fc.rvAs(x.Args[2], u))
			if name == "InterlockedCompareExchange" && len(x.Args) > 3 {
				if p, ok := fc.place(x.Args[3]); ok {
					fc.storePlace(p, fc.convScalar(old, fc.it(fc.tt(x.Args[3]))))
				}
			}
			return nil
		}
		if k, ok := kinds[name]; ok {
			old := fc.b.Atomic(k, at(0), fc.rvAs(x.Args[1], layout.Scalar(layout.UInt)))
			if len(x.Args) > 2 {
				if p, ok := fc.place(x.Args[2]); ok {
					fc.storePlace(p, fc.convScalar(old, fc.it(fc.tt(x.Args[2]))))
				}
			}
			return nil
		}
	}
	fc.fail(x, "byte-address method '%s' is not lowered yet", name)
	return nil
}

func (fc *fn) appendConsume(x *syntax.CallExpr, rt *layout.ResourceType, recv syntax.Expr, h ir.Value, name string) ir.Value {
	var counter *ir.Global
	if ne, ok := recv.(*syntax.NameExpr); ok {
		if v, ok := fc.body.Refs[ne].(*sema.Var); ok {
			for _, r := range fc.l.res.Resources {
				if r.Var == v {
					counter = r.Counter
				}
			}
		}
	}
	if counter == nil {
		fc.fail(x, "append and consume buffers must be plain globals")
		return nil
	}
	cp := fc.b.Chain(counter, fc.m().Int(0))
	switch name {
	case "Append":
		idx := fc.b.Atomic(ir.AtomicAdd, cp, fc.m().Uint(1))
		fc.b.Store(fc.b.Chain(h, fc.m().Int(0), idx), fc.rvAs(x.Args[0], rt.Element))
		return nil
	case "Consume":
		old := fc.b.Atomic(ir.AtomicSub, cp, fc.m().Uint(1))
		idx := fc.b.Bin(ir.OpSub, old, fc.m().Uint(1))
		return fc.b.Load(fc.b.Chain(h, fc.m().Int(0), idx))
	}
	fc.fail(x, "method '%s' is not lowered yet", name)
	return nil
}

// coordFor evaluates e as the coordinate of the image h: floating point for sampling, 32-bit signed for
// loads and stores, with as many components as the image has dimensions (plus one for arrays; cubes sample
// with three).
func (fc *fn) coordFor(h ir.Value, e syntax.Expr, float bool) ir.Value {
	return fc.coordForN(h, e, float, 0)
}

// coordForN is coordFor with extra trailing components (the mip level of Load).
func (fc *fn) coordForN(h ir.Value, e syntax.Expr, float bool, extra int) ir.Value {
	v := fc.rv(e)
	ts := fc.m().Types
	im := h.Type()
	if im == nil || im.Kind != ir.KPointer || im.Elem.Kind != ir.KImage {
		return v
	}
	d := im.Elem
	n := 1
	switch d.Dim {
	case ir.Dim2D, ir.DimSubpass:
		n = 2
	case ir.Dim3D:
		n = 3
	case ir.DimCube:
		n = 3
		if !float {
			n = 2
		}
	}
	if d.Arrayed {
		n++
	}
	n += extra
	el := ts.I32
	if float {
		el = ts.F32
	}
	want := el
	if n > 1 {
		want = ts.Vector(el, n)
	}
	return fc.fitTo(v, want)
}

// fitTo converts a scalar or vector value to the scalar or vector type want: a scalar splats, a longer vector
// loses its trailing components.
func (fc *fn) fitTo(v ir.Value, want *ir.Type) ir.Value {
	t := v.Type()
	if t == want {
		return v
	}
	el := want.ScalarOf()
	switch {
	case t.Kind != ir.KVector && want.Kind != ir.KVector:
		return fc.convScalar(v, el)
	case t.Kind != ir.KVector:
		s := fc.convScalar(v, el)
		parts := make([]ir.Value, want.N)
		for i := range parts {
			parts[i] = s
		}
		return fc.b.Construct(want, parts...)
	case want.Kind != ir.KVector:
		return fc.convScalar(fc.b.Extract(v, 0), el)
	}
	if t.N > want.N {
		idx := make([]int64, want.N)
		for i := range idx {
			idx[i] = int64(i)
		}
		v = fc.b.Shuffle(v, v, idx...)
		t = v.Type()
	}
	if t.ScalarOf() != el {
		v = fc.b.Convert(ts(fc).Vector(el, t.N), v)
	}
	if t.N < want.N {
		// Image texels are always four wide; unused lanes are zero.
		parts := make([]ir.Value, want.N)
		for i := range parts {
			if i < t.N {
				parts[i] = fc.b.Extract(v, int64(i))
			} else {
				parts[i] = fc.l.m.Null(el)
			}
		}
		return fc.b.Construct(want, parts...)
	}
	return v
}

func ts(fc *fn) *ir.Types { return fc.m().Types }

func isPlainUint(t layout.Type) bool {
	st, ok := t.(*layout.ScalarType)
	return ok && st.ScalarKind() == layout.UInt
}

// byteLoadTyped reads a scalar or vector of 32- or 64-bit elements from a byte-address buffer: Load<T>.
func (fc *fn) byteLoadTyped(x *syntax.CallExpr, t layout.Type, at func(int) ir.Value) ir.Value {
	ts := fc.m().Types
	_, et, n, ok := scalarShape(t)
	if !ok || (fc.it(et).Width != 32 && fc.it(et).Width != 64) || n < 1 {
		fc.l.refuse(fc.b.Pos, "Load<T> on a byte-address buffer supports scalars and vectors of 32- and 64-bit elements")
		return nil
	}
	elem := fc.it(et)
	vals := make([]ir.Value, n)
	k := 0
	for i := range vals {
		if fc.it(et).Width == 64 {
			w := fc.b.Construct(ts.Vector(ts.U32, 2), fc.b.Load(at(k)), fc.b.Load(at(k+1)))
			vals[i] = fc.b.Bitcast(elem, w)
			k += 2
			continue
		}
		w := ir.Value(fc.b.Load(at(k)))
		if elem != ts.U32 {
			w = fc.b.Bitcast(elem, w)
		}
		vals[i] = w
		k++
	}
	return fc.build(t, vals, elem)
}

// byteStoreTyped is byteLoadTyped's counterpart: Store<T>.
func (fc *fn) byteStoreTyped(x *syntax.CallExpr, at func(int) ir.Value) {
	ts := fc.m().Types
	t := fc.tt(x.Args[1])
	_, et, _, ok := scalarShape(t)
	if !ok || (fc.it(et).Width != 32 && fc.it(et).Width != 64) {
		fc.l.refuse(fc.b.Pos, "Store<T> on a byte-address buffer supports scalars and vectors of 32- and 64-bit elements")
		return
	}
	k := 0
	for _, s := range fc.scalars(fc.rv(x.Args[1])) {
		if fc.it(et).Width == 64 {
			w := fc.b.Bitcast(ts.Vector(ts.U32, 2), s)
			fc.b.Store(at(k), fc.b.Extract(w, 0))
			fc.b.Store(at(k+1), fc.b.Extract(w, 1))
			k += 2
			continue
		}
		if s.Type() != ts.U32 {
			s = fc.b.Bitcast(ts.U32, s)
		}
		fc.b.Store(at(k), s)
		k++
	}
}
