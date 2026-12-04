package msl

import (
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/ir"
)

// imgType is the MSL type of an image global given how the entry point uses it.
func (u *unit) imgType(t *ir.Type, acc imgAccess, pos ir.Pos) string {
	el := u.scalarName(t.Elem)
	depth := t.Depth || acc.cmp
	if depth {
		if t.Storage {
			u.unsupported(pos, "a read-write texture cannot be a depth texture")
		}
		var base string
		switch {
		case t.Dim == ir.Dim2D && t.MS && t.Arrayed:
			base = "depth2d_ms_array"
		case t.Dim == ir.Dim2D && t.MS:
			base = "depth2d_ms"
		case t.Dim == ir.Dim2D && t.Arrayed:
			base = "depth2d_array"
		case t.Dim == ir.Dim2D:
			base = "depth2d"
		case t.Dim == ir.DimCube && t.Arrayed:
			base = "depthcube_array"
		case t.Dim == ir.DimCube:
			base = "depthcube"
		default:
			u.unsupported(pos, "comparison sampling needs a 2D or cube texture, not a %s texture", t.Dim)
			base = "depth2d"
		}
		if t.MS {
			return base + "<" + el + ", access::read>"
		}
		return base + "<" + el + ">"
	}
	var base string
	switch t.Dim {
	case ir.Dim1D:
		base = "texture1d"
	case ir.Dim2D:
		base = "texture2d"
	case ir.Dim3D:
		base = "texture3d"
	case ir.DimCube:
		base = "texturecube"
	case ir.DimBuffer:
		base = "texture_buffer"
	default:
		u.unsupported(pos, "%s textures have no MSL type", t.Dim)
		base = "texture2d"
	}
	if t.MS {
		base += "_ms"
	}
	if t.Arrayed {
		base += "_array"
	}
	mode := "sample"
	switch {
	case t.Storage:
		switch {
		case acc.read && acc.write:
			mode = "read_write"
		case acc.write:
			mode = "write"
		case acc.read:
			mode = "read"
		default:
			mode = "read_write"
		}
	case t.MS || t.Dim == ir.DimBuffer:
		mode = "read"
	}
	return base + "<" + el + ", access::" + mode + ">"
}

func swz(n int) string { return "xyzw"[:n] }

// coordParts splits a texture coordinate into its n-component position and its array layer.
func (f *fn) coordParts(coord string, ct *ir.Type, im *ir.Type, isFloat bool) (pos, layer string) {
	n := texCoordDims(im)
	if ct.Kind != ir.KVector {
		return coord, ""
	}
	if n == 1 {
		pos = comp(coord, ct, 0)
	} else {
		pos = paren(coord) + "." + swz(n)
	}
	if im.Arrayed {
		layer = comp(coord, ct, n)
		if isFloat {
			layer = "round(" + layer + ")"
		}
		layer = "uint(" + layer + ")"
	}
	return pos, layer
}

// texCoordDims is the number of position components of an image's coordinate, without the layer.
func texCoordDims(t *ir.Type) int {
	switch t.Dim {
	case ir.Dim1D, ir.DimBuffer:
		return 1
	case ir.Dim2D, ir.DimSubpass:
		return 2
	}
	return 3
}

func (f *fn) texOffset(in *ir.Inst, im *ir.Type, skip int) string {
	u := f.u
	imm := in.Imm
	if len(imm) <= skip {
		return ""
	}
	imm = imm[skip:]
	allZero := true
	for _, v := range imm {
		if v != 0 {
			allZero = false
		}
	}
	if allZero {
		return ""
	}
	if im.Dim == ir.Dim1D || im.Dim == ir.DimCube || im.Dim == ir.DimBuffer {
		u.unsupported(in.Pos, "texel offsets are not available on %s textures in Metal", im.Dim)
		return ""
	}
	n := texCoordDims(im)
	parts := make([]string, n)
	for i := range parts {
		v := int64(0)
		if i < len(imm) {
			v = imm[i]
		}
		parts[i] = strconv.FormatInt(v, 10)
	}
	return "int" + strconv.Itoa(n) + "(" + strings.Join(parts, ", ") + ")"
}

func (f *fn) tex(in *ir.Inst) {
	u := f.u
	a := in.Args
	img := f.ptr(a[0])
	im := img.t
	g := rootGlobal(a[0])
	acc := imgAccess{}
	if g != nil {
		acc = u.access[g]
	}
	depthTex := im.Depth || acc.cmp
	t := img.x
	vec4 := func(call string) string {
		if depthTex {
			return u.vt(u.e.m.Types.Vector(im.Elem, 4)) + "(" + call + ", 0, 0, 1)"
		}
		return call
	}
	isFloatCoord := func(i int) bool { return a[i].Type().ScalarOf().Kind == ir.KFloat }
	args := func(parts ...string) string {
		var out []string
		for _, p := range parts {
			if p != "" {
				out = append(out, p)
			}
		}
		return strings.Join(out, ", ")
	}
	switch in.Op {
	case ir.OpTexSample, ir.OpTexSampleBias, ir.OpTexSampleLevel, ir.OpTexSampleGrad:
		smp := f.ptr(a[1]).x
		coord := f.val(a[2])
		pos, layer := f.coordParts(coord, a[2].Type(), im, true)
		off := f.texOffset(in, im, 0)
		var lod string
		switch in.Op {
		case ir.OpTexSampleBias:
			lod = "bias(" + f.val(a[3]) + ")"
		case ir.OpTexSampleLevel:
			lod = "level(" + f.val(a[3]) + ")"
		case ir.OpTexSampleGrad:
			kind := map[ir.Dim]string{ir.Dim2D: "gradient2d", ir.Dim3D: "gradient3d", ir.DimCube: "gradientcube"}[im.Dim]
			if kind == "" {
				u.unsupported(in.Pos, "gradient sampling of a %s texture is not available in Metal", im.Dim)
			}
			dx, dy := f.val(a[3]), f.val(a[4])
			if im.Arrayed && a[3].Type().Kind == ir.KVector {
				n := texCoordDims(im)
				if n == 1 {
					dx, dy = comp(dx, a[3].Type(), 0), comp(dy, a[4].Type(), 0)
				} else {
					dx, dy = paren(dx)+"."+swz(n), paren(dy)+"."+swz(n)
				}
			}
			lod = kind + "(" + dx + ", " + dy + ")"
		}
		if im.Dim == ir.Dim1D && (in.Op == ir.OpTexSampleBias || in.Op == ir.OpTexSampleLevel) {
			// MSL 2.4 (metal_texture1d, texture1d_array): 1D textures have no mipmaps and their sample overloads take no level
			// or bias, so the argument is left out; the one level is the only one a level or bias could pick.
			lod = ""
		}
		f.set(in, vec4(t+".sample("+args(smp, pos, layer, lod, off)+")"))
	case ir.OpTexSampleCmp, ir.OpTexSampleCmpLvl0:
		if im.Dim != ir.Dim2D && im.Dim != ir.DimCube {
			u.unsupported(in.Pos, "comparison sampling needs a 2D or cube texture, not a %s texture", im.Dim)
			return
		}
		smp := f.ptr(a[1]).x
		pos, layer := f.coordParts(f.val(a[2]), a[2].Type(), im, true)
		ref := f.val(a[3])
		lod := ""
		if in.Op == ir.OpTexSampleCmpLvl0 {
			lod = "level(0)"
		}
		off := f.texOffset(in, im, 0)
		f.set(in, t+".sample_compare("+args(smp, pos, layer, ref, lod, off)+")")
	case ir.OpTexGather:
		smp := f.ptr(a[1]).x
		pos, layer := f.coordParts(f.val(a[2]), a[2].Type(), im, true)
		off := f.texOffset(in, im, 1)
		cmpnt := "component::" + swz(4)[in.Imm[0]:in.Imm[0]+1]
		switch {
		case im.Dim == ir.DimCube:
			if depthTex {
				f.set(in, t+".gather("+args(smp, pos, layer)+")")
			} else {
				f.set(in, t+".gather("+args(smp, pos, layer, cmpnt)+")")
			}
		case depthTex:
			f.set(in, t+".gather("+args(smp, pos, layer, off)+")")
		default:
			if off == "" {
				off = "int2(0)"
			}
			f.set(in, t+".gather("+args(smp, pos, layer, off, cmpnt)+")")
		}
	case ir.OpTexGatherCmp:
		smp := f.ptr(a[1]).x
		pos, layer := f.coordParts(f.val(a[2]), a[2].Type(), im, true)
		off := f.texOffset(in, im, 1)
		f.set(in, t+".gather_compare("+args(smp, pos, layer, f.val(a[3]), off)+")")
	case ir.OpTexQueryLod:
		smp := f.ptr(a[1]).x
		pos, _ := f.coordParts(f.val(a[2]), a[2].Type(), im, true)
		f.set(in, "float2("+t+".calculate_clamped_lod("+smp+", "+pos+"), "+t+".calculate_unclamped_lod("+smp+", "+pos+"))")
	case ir.OpTexLoad:
		ct := a[1].Type()
		pos, layer := f.coordParts(f.val(a[1]), ct, im, false)
		if off := f.texOffset(in, im, 0); off != "" {
			pos = "(" + pos + " + " + off + ")"
		}
		n := texCoordDims(im)
		conv := "uint"
		if n > 1 {
			conv += strconv.Itoa(n)
		}
		pos = conv + "(" + pos + ")"
		extra := ""
		if len(a) == 3 {
			extra = "uint(" + f.val(a[2]) + ")"
		} else if !im.Storage && !im.MS && im.Dim != ir.DimBuffer {
			extra = "0"
		}
		if im.Storage || im.Dim == ir.DimBuffer {
			extra = ""
		}
		f.set(in, vec4(t+".read("+args(pos, layer, extra)+")"))
	case ir.OpTexStore:
		pos, layer := f.coordParts(f.val(a[1]), a[1].Type(), im, false)
		n := texCoordDims(im)
		conv := "uint"
		if n > 1 {
			conv += strconv.Itoa(n)
		}
		f.ln("%s.write(%s);", t, args(f.val(a[2]), conv+"("+pos+")", layer))
		// A read-write texture does not show a thread its own write to a later read without a fence (MSL 2.4, texture
		// member functions).
		if g, ok := a[0].(*ir.Global); ok {
			if acc := f.u.access[g]; acc.read && acc.write {
				f.ln("%s.fence();", t)
			}
		}
	case ir.OpTexQuerySize:
		f.querySize(in, t, im)
	case ir.OpTexQueryLevels:
		f.set(in, t+".get_num_mip_levels()")
	case ir.OpTexQuerySamples:
		f.set(in, t+".get_num_samples()")
	}
	_ = isFloatCoord
}

func (f *fn) querySize(in *ir.Inst, t string, im *ir.Type) {
	lvl := ""
	if len(in.Args) > 1 && !im.MS && !im.Storage && im.Dim != ir.DimBuffer {
		lvl = "uint(" + f.val(in.Args[1]) + ")"
	}
	n := texCoordDims(im)
	if im.Dim == ir.DimCube {
		n = 2
	}
	var parts []string
	for i, d := range []string{"get_width", "get_height", "get_depth"}[:n] {
		_ = i
		parts = append(parts, t+"."+d+"("+lvl+")")
	}
	if im.Arrayed {
		parts = append(parts, t+".get_array_size()")
	}
	want := 1
	if in.Ty.Kind == ir.KVector {
		want = in.Ty.N
	}
	elem := f.u.vt(in.Ty.ScalarOf())
	for i := range parts {
		parts[i] = elem + "(" + parts[i] + ")"
	}
	for len(parts) < want {
		parts = append(parts, elem+"(0)")
	}
	parts = parts[:want]
	if want == 1 {
		f.set(in, parts[0])
		return
	}
	f.set(in, f.u.vt(in.Ty)+"("+strings.Join(parts, ", ")+")")
}
