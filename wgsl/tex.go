package wgsl

import (
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/ir"
)

// texAccess is how an entry point uses a storage texture.
type texAccess uint8

const (
	accessNone texAccess = iota
	accessRead
	accessWrite
	accessReadWrite
)

func (a texAccess) String() string {
	switch a {
	case accessRead:
		return "read"
	case accessReadWrite:
		return "read_write"
	}
	return "write"
}

// storageFormats maps the names a shader gives with [[vk::image_format]] to WGSL's storage texel
// formats; formats WGSL lacks are absent.
var storageFormats = map[string]string{
	"rgba32f": "rgba32float", "rgba16f": "rgba16float", "r32f": "r32float", "rgba8": "rgba8unorm", "rgba8snorm": "rgba8snorm",
	"rg32f": "rg32float", "rgba32i": "rgba32sint", "rgba16i": "rgba16sint", "rgba8i": "rgba8sint", "r32i": "r32sint",
	"rg32i": "rg32sint", "rgba32ui": "rgba32uint", "rgba16ui": "rgba16uint", "rgba8ui": "rgba8uint", "r32ui": "r32uint",
	"rg32ui": "rg32uint",
	// WGSL's own names are accepted as they are
	"rgba32float": "rgba32float", "rgba16float": "rgba16float", "r32float": "r32float", "rgba8unorm": "rgba8unorm",
	"rg32float": "rg32float", "rgba32sint": "rgba32sint", "rgba16sint": "rgba16sint", "rgba8sint": "rgba8sint",
	"r32sint": "r32sint", "rg32sint": "rg32sint", "rgba32uint": "rgba32uint", "rgba16uint": "rgba16uint", "rgba8uint": "rgba8uint",
	"r32uint": "r32uint", "rg32uint": "rg32uint",
}

// asciiLower folds ASCII upper case; format names are ASCII.
func asciiLower(s string) string {
	b := []byte(s)
	for i, c := range b {
		if c >= 'A' && c <= 'Z' {
			b[i] = c + 32
		}
	}
	return string(b)
}

func storageFormat(f string) (string, bool) {
	w, ok := storageFormats[asciiLower(f)]
	return w, ok
}

// readWriteFormats are the only formats WGSL lets a shader both read and write.
func readWriteFormat(w string) bool { return w == "r32float" || w == "r32uint" || w == "r32sint" }

func sampledElem(img *ir.Type) string {
	switch {
	case img.Elem.Kind == ir.KInt && img.Elem.Signed:
		return "i32"
	case img.Elem.Kind == ir.KInt:
		return "u32"
	}
	return "f32"
}

// handleType is the WGSL type of a texture or sampler.
func (e *emitter) handleType(t *ir.Type, depth bool, acc texAccess) string {
	if t.Kind == ir.KSampler {
		if t.Compare {
			return "sampler_comparison"
		}
		return "sampler"
	}
	depth = depth || t.Depth
	var dim string
	switch t.Dim {
	case ir.Dim1D:
		dim = "1d"
	case ir.Dim2D, ir.DimSubpass:
		dim = "2d"
	case ir.Dim3D:
		dim = "3d"
	case ir.DimCube:
		dim = "cube"
	default:
		dim = "2d"
	}
	if t.Arrayed {
		dim += "_array"
	}
	switch {
	case t.Storage:
		f, _ := storageFormat(t.Format)
		return "texture_storage_" + dim + "<" + f + ", " + acc.String() + ">"
	case t.MS && depth:
		return "texture_depth_multisampled_2d"
	case t.MS:
		return "texture_multisampled_2d<" + sampledElem(t) + ">"
	case depth:
		return "texture_depth_" + dim
	}
	return "texture_" + dim + "<" + sampledElem(t) + ">"
}

// globalHandleType is the declaration type of a texture or sampler global, using what the entry point does with it.
func (e *emitter) globalHandleType(g *ir.Global) string {
	t := g.Pointee
	if t.Kind == ir.KSampler {
		return e.handleType(t, false, accessNone)
	}
	if t.Storage && g.ImageFormat != "" {
		cp := *t
		cp.Format = g.ImageFormat
		return e.handleType(&cp, false, e.texUse[g])
	}
	return e.handleType(t, e.depthG[g], e.texUse[g])
}

func (e *emitter) handleName(v ir.Value) string {
	switch x := v.(type) {
	case *ir.Global:
		return e.gname[x]
	case *ir.Param:
		return e.fs.vals[x]
	}
	e.fail("texture or sampler operand is not a variable or parameter")
	return "x"
}

func (e *emitter) isDepthHandle(v ir.Value) bool {
	t := v.Type().Elem
	if t.Depth {
		return true
	}
	if g, ok := v.(*ir.Global); ok {
		return e.depthG[g]
	}
	return false
}

// atom writes x so it can take a member selector or an index: names stay as they are, anything else
// gets parentheses.
func atom(x string) string {
	for i := 0; i < len(x); i++ {
		c := x[i]
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c == '_' || isDigit(c)) {
			return "(" + x + ")"
		}
	}
	return x
}

func (e *emitter) offsetVec(imm []int64) string {
	parts := make([]string, len(imm))
	for i, v := range imm {
		parts[i] = strconv.FormatInt(v, 10) + "i"
	}
	if len(imm) == 1 {
		return parts[0]
	}
	return "vec" + strconv.Itoa(len(imm)) + "<i32>(" + strings.Join(parts, ", ") + ")"
}

// texInst writes a texture operation. Operations that yield a value return its expression; a store
// writes its own statement and returns "".
func (e *emitter) texInst(in *ir.Inst) string {
	fs := e.fs
	a := in.Args
	img := a[0].Type().Elem
	tex := e.handleName(a[0])
	depth := e.isDepthHandle(a[0])
	var smp string
	if len(a) > 1 && a[1].Type().Kind == ir.KPointer && a[1].Type().Elem.Kind == ir.KSampler {
		smp = e.handleName(a[1])
	}
	fix := func(res string) string { // a depth texture yields one float; HLSL reads a float4
		if depth && !in.Ty.IsScalar() {
			return "vec4<f32>(" + res + ", 0.0f, 0.0f, 1.0f)"
		}
		return res
	}
	// coordinate pieces for float coordinates of sampling operations
	split := func(coord string, layerFloat bool) (c, layer string) {
		switch {
		case img.Arrayed && img.Dim == ir.DimCube:
			c = atom(coord) + ".xyz"
			layer = atom(coord) + ".w"
		case img.Arrayed && img.Dim == ir.Dim1D:
			c = atom(coord) + ".x"
			layer = atom(coord) + ".y"
		case img.Arrayed:
			c = atom(coord) + ".xy"
			layer = atom(coord) + ".z"
		default:
			return coord, ""
		}
		if layerFloat {
			layer = "i32(round(" + layer + "))"
		}
		return c, layer
	}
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
	case ir.OpTexQueryLevels:
		return "textureNumLevels(" + tex + ")"
	case ir.OpTexQuerySamples:
		return "textureNumSamples(" + tex + ")"
	case ir.OpTexQuerySize:
		lvl := ""
		if !img.Storage && !img.MS && len(a) == 2 {
			lvl = fs.val(a[1])
		} else if !img.Storage && !img.MS {
			lvl = "0"
		}
		dims := "textureDimensions(" + args(tex, lvl) + ")"
		if img.Arrayed {
			n := ir.Dim(img.Dim)
			_ = n
			if in.Ty.Kind == ir.KVector && in.Ty.N == 2 {
				return "vec2<u32>(" + dims + ", textureNumLayers(" + tex + "))" // 1D array
			}
			return "vec3<u32>(" + dims + ", textureNumLayers(" + tex + "))"
		}
		return dims
	case ir.OpTexStore:
		c, layer := split(fs.val(a[1]), false)
		fs.line("textureStore(%s);", args(tex, c, layer, fs.val(a[2])))
		return ""
	case ir.OpTexLoad:
		coord := fs.val(a[1])
		if len(in.Imm) > 0 {
			if img.Arrayed {
				// the offset applies to the texel coordinates, not the layer
				c, layer := split(coord, false)
				c = c + " + " + e.offsetVec(in.Imm)
				return fix(e.loadCall(img, tex, c, layer, a, fs))
			}
			coord = atom(coord) + " + " + e.offsetVec(in.Imm)
		}
		c, layer := split(coord, false)
		return fix(e.loadCall(img, tex, c, layer, a, fs))
	}
	// sampling and gathering
	coord, layer := split(fs.val(a[2]), true)
	off := ""
	imm := in.Imm
	if (in.Op == ir.OpTexGather || in.Op == ir.OpTexGatherCmp) && len(imm) > 0 {
		imm = imm[1:]
	}
	if len(imm) > 0 {
		off = e.offsetVec(imm)
	}
	switch in.Op {
	case ir.OpTexSample:
		return fix("textureSample(" + args(tex, smp, coord, layer, off) + ")")
	case ir.OpTexSampleBias:
		return fix("textureSampleBias(" + args(tex, smp, coord, layer, fs.val(a[3]), off) + ")")
	case ir.OpTexSampleLevel:
		lvl := fs.val(a[3])
		if depth {
			lvl = "i32(" + lvl + ")"
		}
		return fix("textureSampleLevel(" + args(tex, smp, coord, layer, lvl, off) + ")")
	case ir.OpTexSampleGrad:
		gx, gy := fs.val(a[3]), fs.val(a[4])
		if img.Arrayed {
			// gradients carry no layer component
			n := map[ir.Dim]int{ir.Dim1D: 1, ir.Dim2D: 2, ir.Dim3D: 3, ir.DimCube: 3}[img.Dim]
			sw := ".xyz"[:n+1]
			if n == 1 {
				sw = ".x"
			}
			gx, gy = atom(gx)+sw, atom(gy)+sw
		}
		return fix("textureSampleGrad(" + args(tex, smp, coord, layer, gx, gy, off) + ")")
	case ir.OpTexSampleCmp:
		return "textureSampleCompare(" + args(tex, smp, coord, layer, fs.val(a[3]), off) + ")"
	case ir.OpTexSampleCmpLvl0:
		return "textureSampleCompareLevel(" + args(tex, smp, coord, layer, fs.val(a[3]), off) + ")"
	case ir.OpTexGatherCmp:
		return "textureGatherCompare(" + args(tex, smp, coord, layer, fs.val(a[3]), off) + ")"
	case ir.OpTexGather:
		comp := ""
		if !depth {
			comp = strconv.FormatInt(in.Imm[0], 10)
		}
		return "textureGather(" + args(comp, tex, smp, coord, layer, off) + ")"
	}
	e.fail("unknown texture operation %s", in.Op)
	return "x"
}

func (e *emitter) loadCall(img *ir.Type, tex, c, layer string, a []ir.Value, fs *fstate) string {
	switch {
	case img.Storage:
		if layer != "" {
			return "textureLoad(" + tex + ", " + c + ", " + layer + ")"
		}
		return "textureLoad(" + tex + ", " + c + ")"
	case img.MS:
		return "textureLoad(" + tex + ", " + c + ", " + fs.val(a[2]) + ")"
	}
	lvl := "0i"
	if len(a) == 3 {
		lvl = fs.val(a[2])
	}
	if layer != "" {
		return "textureLoad(" + tex + ", " + c + ", " + layer + ", " + lvl + ")"
	}
	return "textureLoad(" + tex + ", " + c + ", " + lvl + ")"
}
