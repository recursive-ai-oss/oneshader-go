package sema

import (
	"strings"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

const maxBindingNumber = 65535

// maxSpecID is the largest specialization constant id: SPIR-V takes 32 bits and Vulkan any of them; WGSL stops at 65535 and refuses larger ones.
const maxSpecID = 1<<31 - 1

func attrName(a *syntax.Attribute) string {
	var parts []string
	for _, p := range a.Name.Parts {
		parts = append(parts, p.Text)
	}
	return strings.Join(parts, "::")
}

var knownPlainAttrs = map[string]bool{
	"numthreads": true, "shader": true, "unroll": true, "loop": true, "branch": true, "flatten": true,
	"forcecase": true, "call": true, "fastopt": true, "allow_uav_condition": true, "earlydepthstencil": true,
	"domain": true, "partitioning": true, "outputtopology": true, "outputcontrolpoints": true,
	"patchconstantfunc": true, "maxtessfactor": true, "maxvertexcount": true, "instance": true, "WaveSize": true,
	"RootSignature": true, "noinline": true, "experimental": true,
}

var knownVkAttrs = map[string]bool{
	"vk::binding": true, "vk::set": true, "vk::location": true, "vk::offset": true, "vk::push_constant": true,
	"vk::constant_id": true, "vk::counter_binding": true, "vk::image_format": true, "vk::input_attachment_index": true,
	"vk::builtin": true, "vk::index": true, "vk::post_depth_coverage": true, "vk::early_and_late_tests": true,
	"vk::depth_unchanged": true, "vk::depth_greater": true, "vk::depth_less": true, "vk::depth_any": true,
	"vk::combinedImageSampler": true, "vk::shader_record_ext": true, "vk::capability": true, "vk::extension": true,
	"oneshader::format": true,
}

func (c *checker) unknownAttr(a *syntax.Attribute, where string) {
	n := attrName(a)
	if knownPlainAttrs[n] || knownVkAttrs[n] {
		return
	}
	c.warnf(diag.CodeBadAttribute, a.Span(), "unknown attribute '%s' is ignored; check the spelling", n)
}

// attrInt evaluates argument i of an attribute as an integer constant, checking the argument count.
func (fc *fnCtx) attrInt(a *syntax.Attribute, i, minArgs, maxArgs int) (int64, bool) {
	c := fc.c
	if len(a.Args) < minArgs || len(a.Args) > maxArgs {
		if minArgs == maxArgs {
			c.errorf(diag.CodeBadAttribute, a.Span(), "[%s] takes %d argument%s, not %d", attrName(a), minArgs, plural(minArgs), len(a.Args))
		} else {
			c.errorf(diag.CodeBadAttribute, a.Span(), "[%s] takes %d to %d arguments, not %d", attrName(a), minArgs, maxArgs, len(a.Args))
		}
		return 0, false
	}
	if i >= len(a.Args) {
		return 0, false
	}
	return fc.constIntExpr(a.Args[i], "the argument of ["+attrName(a)+"]")
}

func attrString(a *syntax.Attribute) (string, bool) {
	if len(a.Args) != 1 {
		return "", false
	}
	if l, ok := a.Args[0].(*syntax.LiteralExpr); ok && l.Kind == syntax.LiteralString {
		return l.Text, true
	}
	return "", false
}

var imageFormats = map[string]bool{}

func init() {
	for _, n := range strings.Fields("unknown rgba32f rgba16f r32f rgba8 rgba8snorm rg32f rg16f r11g11b10f r16f rgba16 rgb10a2 rg16 rg8 r16 r8 rgba16snorm rg16snorm rg8snorm r16snorm r8snorm rgba32i rgba16i rgba8i r32i rg32i rg16i rg8i r16i r8i rgba32ui rgba16ui rgba8ui r32ui rgb10a2ui rg32ui rg16ui rg8ui r16ui r8ui r64ui r64i") {
		imageFormats[n] = true
	}
}

type vertexFormat struct {
	class string // "float", "uint" or "sint"
	comps int
}

var vertexFormats = map[string]vertexFormat{}

func init() {
	add := func(name, class string, comps int) { vertexFormats[name] = vertexFormat{class, comps} }
	for _, w := range []string{"8", "16"} {
		for _, k := range []string{"uint", "sint"} {
			add(k+w+"x2", k, 2)
			add(k+w+"x4", k, 4)
		}
		for _, k := range []string{"unorm", "snorm"} {
			add(k+w+"x2", "float", 2)
			add(k+w+"x4", "float", 4)
		}
	}
	add("float16x2", "float", 2)
	add("float16x4", "float", 4)
	for i, s := range []string{"", "x2", "x3", "x4"} {
		add("float32"+s, "float", i+1)
		add("uint32"+s, "uint", i+1)
		add("sint32"+s, "sint", i+1)
	}
	add("unorm10-10-10-2", "float", 4)
	add("unorm8x4-bgra", "float", 4)
}

// vertexFormatAttr validates [[oneshader::format("...")]] against the field's type and returns the name.
// builtinAttr reads [[vk::builtin("PointSize")]], the one built-in a member can select by name. DXC accepts
// other names (HelperInvocation, BaseVertex, ...) that this compiler does not map; they are ignored with a warning.
func (c *checker) builtinAttr(a *syntax.Attribute, t layout.Type) string {
	name, ok := attrString(a)
	if !ok {
		c.errorf(diag.CodeBadAttribute, a.Span(), "[[vk::builtin]] takes one string such as \"PointSize\"")
		return ""
	}
	if name != "PointSize" {
		c.warnf(diag.CodeBadAttribute, a.Span(), "[[vk::builtin(\"%s\")]] is not supported and is ignored; only \"PointSize\" is mapped", name)
		return ""
	}
	if k, e, _, _ := shapeOf(t); !isErr(t) && !(k == shScalar && e.IsFloat()) {
		c.errorf(diag.CodeBadAttribute, a.Span(), "[[vk::builtin(\"PointSize\")]] needs a float member, not '%s'", t.String())
		return ""
	}
	return name
}

func (c *checker) vertexFormatAttr(fc *fnCtx, a *syntax.Attribute, t layout.Type) string {
	name, ok := attrString(a)
	if !ok {
		c.errorf(diag.CodeBadAttribute, a.Span(), "[oneshader::format] takes one string such as \"unorm8x4\"")
		return ""
	}
	name = asciiLower(name)
	vf, known := vertexFormats[name]
	if !known {
		c.errorf(diag.CodeBadAttribute, a.Span(), "'%s' is not a vertex format; use names such as unorm8x4, float32x3, uint16x2 or sint32", name)
		return ""
	}
	if isErr(t) {
		return name
	}
	k, e, n, _ := shapeOf(t)
	class := ""
	switch {
	case k == shNone || k == shMatrix:
	case e.IsFloat():
		class = "float"
	case e.IsInteger() && isUnsignedKind(e.ScalarKind()):
		class = "uint"
	case e.IsInteger():
		class = "sint"
	}
	if class != vf.class || n != vf.comps {
		c.errorf(diag.CodeBadAttribute, a.Span(), "format '%s' supplies %d %s component%s, but the field is '%s'; declare the field as a %s%s", name, vf.comps, vf.class, plural(vf.comps), t.String(), map[string]string{"float": "float", "uint": "uint", "sint": "int"}[vf.class], vecSuffix(vf.comps))
	}
	return name
}

func vecSuffix(n int) string {
	if n == 1 {
		return ""
	}
	return itoa(n)
}

// ---- cbuffer ----

func (c *checker) declareCBuffer(sc *scope, d *syntax.CBufferDecl) {
	cb := &CBuffer{Decl: d, IsTBuffer: d.IsTBuffer}
	if d.Name != nil {
		cb.Name = d.Name.Text
	}
	fc := c.initCtx(sc)
	for _, a := range d.Attrs {
		if attrName(a) == "vk::push_constant" {
			c.errorf(diag.CodeBadPushConstant, a.Span(), "[[vk::push_constant]] goes on a struct-typed global variable (or ConstantBuffer<T>), not on a cbuffer; declare a struct and a variable of it")
			continue
		}
		if attrName(a) == "vk::binding" {
			if b, ok := c.checkBindingAttr(fc, a); ok {
				cb.VkBinding = b
			}
			continue
		}
		c.unknownAttr(a, "cbuffer")
	}
	for _, an := range d.Annotations {
		if r, ok := an.(*syntax.RegisterAnnotation); ok {
			cb.Register = r
			c.checkRegister(r, 'b')
		}
	}
	st := layout.NewStruct(cb.Name, nil)
	cb.Struct = st
	var fields []layout.Field
	type memberInfo struct {
		name   string
		span   diag.Span
		pk     *syntax.PackOffsetAnnotation
		packSp diag.Span
	}
	var infos []memberInfo
	for _, m := range d.Members {
		v, ok := m.(*syntax.VarDecl)
		if !ok {
			continue
		}
		base := c.resolveTypeExpr(sc, v.Type, c.initBody)
		for _, dc := range v.Declarators {
			if dc.Name == nil {
				continue
			}
			t := c.applyDims(sc, base, dc.Dims, c.initBody, dc.Name.Span)
			name := dc.Name.Text
			if t.Kind() == layout.KindVoid {
				c.errorf(diag.CodeBadVariable, dc.Name.Span, "'%s' cannot have type void", name)
				continue
			}
			if containsResource(t) {
				c.errorf(diag.CodeBadVariable, dc.Name.Span, "'%s' cannot live in a cbuffer: textures, samplers and buffers are declared outside it", name)
				continue
			}
			vr := &Var{Name: name, Type: t, Kind: VarCBufferItem, Mods: v.Mods, Span: dc.Name.Span, Decl: dc, CBuffer: cb}
			if prev := sc.local(name); prev != nil {
				c.errorf(diag.CodeRedefinition, dc.Name.Span, "'%s' is already declared in this scope", name)
				continue
			}
			sc.declare(name, vr)
			cb.Members = append(cb.Members, vr)
			c.externalMatrices(t, modPacking(v.Mods), dc.Name.Span)
			f := layout.Field{Name: name, Type: t}
			var mi memberInfo
			mi.name, mi.span = name, dc.Name.Span
			c.fieldAnnotations2(sc, v, dc, &f, &mi.pk, &mi.packSp)
			if mi.pk != nil {
				off := mi.pk.ByteOffset
				f.Offset = &off
				vr.PackOffset = &off
			}
			if dc.Init != nil {
				fc.initializer(dc.Init, t, vr)
			}
			infos = append(infos, mi)
			fields = append(fields, f)
			c.info.Globals = append(c.info.Globals, vr)
		}
	}
	st.SetFields(fields)
	opts := layout.Options{Enable16BitTypes: c.opts.Enable16BitTypes, DefaultMatrixPacking: c.packing}
	// Packoffset members must not cross a 16-byte register (vectors and scalars).
	for i, f := range fields {
		if infos[i].pk == nil {
			continue
		}
		l, err := layout.Compute(f.Type, layout.RulesConstant, opts)
		if err == nil {
			off := *f.Offset
			if _, isVec := f.Type.(*layout.VectorType); isVec || numComponents(f.Type) == 1 {
				if off%16+l.Size > 16 {
					c.errorf(diag.CodeBadLayout, infos[i].packSp, "packoffset(c%d.%c) puts '%s' across a 16-byte register boundary; a %d-byte value must fit inside one register", off/16, "xyzw"[(off%16)/4], f.Name, l.Size)
				}
			}
		}
	}
	// A tbuffer is a read-only storage buffer on Vulkan, laid out like a structured-buffer element.
	rules := layout.RulesConstant
	if d.IsTBuffer {
		rules = layout.RulesStorage
	}
	lay, err := layout.Compute(st, rules, opts)
	if err != nil {
		var le *layout.Error
		sp := d.Span()
		if asLayoutError(err, &le) && le.Field != "" {
			for _, mi := range infos {
				if mi.name == le.Field {
					sp = mi.span
				}
			}
		}
		c.errorf(diag.CodeBadLayout, sp, "%s", err.Error())
	} else {
		cb.Layout = lay
	}
	c.info.CBuffers = append(c.info.CBuffers, cb)
}

func asLayoutError(err error, target **layout.Error) bool {
	if le, ok := err.(*layout.Error); ok {
		*target = le
		return true
	}
	return false
}

// fieldAnnotations2 reads the annotations of a cbuffer member: packoffset and vk::offset are allowed.
func (c *checker) fieldAnnotations2(sc *scope, v *syntax.VarDecl, dc *syntax.Declarator, f *layout.Field, pk **syntax.PackOffsetAnnotation, packSp *diag.Span) {
	switch {
	case v.Mods&syntax.ModRowMajor != 0:
		f.Packing = layout.PackRowMajor
	case v.Mods&syntax.ModColumnMajor != 0:
		f.Packing = layout.PackColumnMajor
	}
	fc := c.initCtx(sc)
	for _, a := range v.Attrs {
		switch attrName(a) {
		case "vk::offset":
			if n, ok := fc.attrInt(a, 0, 1, 1); ok {
				x := int(n)
				f.Offset = &x
			}
		default:
			c.unknownAttr(a, "cbuffer member")
		}
	}
	for _, an := range dc.Annotations {
		switch x := an.(type) {
		case *syntax.PackOffsetAnnotation:
			*pk, *packSp = x, x.Span()
		case *syntax.SemanticAnnotation:
			f.Semantic = x.Name
		}
	}
}

func (c *checker) checkRegister(r *syntax.RegisterAnnotation, want byte) bool {
	if r == nil {
		return true
	}
	switch r.Class {
	case "t", "u", "b", "s":
	default:
		c.errorf(diag.CodeBadResource, r.Span(), "register class '%s' is not one of t (texture and buffer views), u (read-write views), b (constant buffers) or s (samplers); write for example register(t0)", r.Class)
		return false
	}
	if r.Index > maxBindingNumber || r.Space > maxBindingNumber || r.Index < 0 || r.Space < 0 {
		c.errorf(diag.CodeBadResource, r.Span(), "register numbers and spaces must be between 0 and %d", maxBindingNumber)
		return false
	}
	return true
}

func (c *checker) checkBindingAttr(fc *fnCtx, a *syntax.Attribute) (*VkBinding, bool) {
	if len(a.Args) < 1 || len(a.Args) > 2 {
		c.errorf(diag.CodeBadAttribute, a.Span(), "[[vk::binding]] takes a binding number and optionally a set number: [[vk::binding(1, 0)]]")
		return nil, false
	}
	b := &VkBinding{}
	ok := true
	for i := range a.Args {
		v, good := fc.attrInt(a, i, 1, 2)
		if !good {
			ok = false
			continue
		}
		if v < 0 || v > maxBindingNumber {
			c.errorf(diag.CodeBadResource, a.Args[i].Span(), "binding and set numbers must be between 0 and %d, not %d", maxBindingNumber, v)
			ok = false
			continue
		}
		if i == 0 {
			b.Binding = int(v)
		} else {
			b.Set = int(v)
		}
	}
	return b, ok
}

// ---- global variables ----

func (c *checker) declareGlobalVar(sc *scope, v *syntax.VarDecl) {
	if dt, ok := v.Type.(*syntax.DeclaredType); ok && dt.Decl != nil {
		if sd, ok := dt.Decl.(*syntax.StructDecl); ok && len(sd.Attrs) > 0 {
			// In "[[vk::push_constant]] struct { ... } P;" the parser attaches the attributes to the struct; they
			// belong to the variable.
			merged := *v
			merged.Attrs = append(append([]*syntax.Attribute(nil), v.Attrs...), sd.Attrs...)
			v = &merged
		}
	}
	base := c.resolveTypeExpr(sc, v.Type, c.initBody)
	fc := c.initCtx(sc)
	for _, dc := range v.Declarators {
		if dc.Name == nil {
			continue
		}
		t := c.applyDims(sc, base, dc.Dims, c.initBody, dc.Name.Span)
		name := dc.Name.Text
		vr := &Var{Name: name, Type: t, Kind: VarGlobal, Mods: v.Mods, Span: dc.Name.Span, Decl: dc, Init: dc.Init}
		elem := t
		for {
			a, ok := elem.(*layout.ArrayType)
			if !ok {
				break
			}
			elem = a.Elem
		}
		switch elem.(type) {
		case *layout.ResourceType, *layout.SamplerType:
			vr.Kind = VarResource
		}
		if t.Kind() == layout.KindVoid {
			c.errorf(diag.CodeBadVariable, dc.Name.Span, "'%s' cannot have type void", name)
			continue
		}
		if vr.Kind == VarGlobal && containsResource(t) {
			c.errorf(diag.CodeBadVariable, dc.Name.Span, "'%s' contains a texture, sampler or buffer, which cannot live in a struct; declare the resources as separate globals", name)
		}
		var specSeen bool
		var specID int
		for _, a := range v.Attrs {
			switch attrName(a) {
			case "vk::binding":
				if b, ok := c.checkBindingAttr(fc, a); ok {
					vr.VkBinding = b
				}
			case "vk::counter_binding":
				if n, ok := fc.attrInt(a, 0, 1, 1); ok {
					if n < 0 || n > maxBindingNumber {
						c.errorf(diag.CodeBadResource, a.Args[0].Span(), "binding numbers must be between 0 and %d", maxBindingNumber)
					} else {
						vr.CounterBinding = &VkBinding{Binding: int(n)}
					}
				}
			case "vk::image_format":
				if s, ok := attrString(a); !ok || !imageFormats[s] {
					c.errorf(diag.CodeBadAttribute, a.Span(), "[[vk::image_format]] takes a format name such as \"rgba8\" or \"r32f\"")
				} else {
					vr.ImageFormat = s
				}
			case "vk::push_constant":
				vr.PushConstant = true
			case "vk::constant_id":
				if n, ok := fc.attrInt(a, 0, 1, 1); ok {
					specSeen = true
					specID = int(n)
					if n < 0 || n > maxSpecID {
						c.errorf(diag.CodeBadSpecConstant, a.Span(), "a specialization constant id must be between 0 and %d, not %d", maxSpecID, n)
						specSeen = false
					}
				}
			case "oneshader::format":
				c.vertexFormatAttr(fc, a, t)
			default:
				c.unknownAttr(a, "variable")
			}
		}
		for _, an := range dc.Annotations {
			switch x := an.(type) {
			case *syntax.RegisterAnnotation:
				if c.checkRegister(x, 0) {
					vr.Register = x
				}
			case *syntax.PackOffsetAnnotation:
				c.errorf(diag.CodeBadLayout, x.Span(), "packoffset is only allowed on members of a cbuffer")
			case *syntax.SemanticAnnotation:
				vr.Semantic = x.Name
			}
		}
		if prev := sc.local(name); prev != nil {
			if _, isFS := prev.(*FuncSet); isFS || true {
				c.errorf(diag.CodeRedefinition, dc.Name.Span, "'%s' is already declared in this scope", name)
				continue
			}
		}
		if specSeen || hasAttr(v.Attrs, "vk::constant_id") {
			c.specConstant(fc, vr, v, dc, specSeen, specID)
		} else if dc.Init != nil {
			fc.initializer(dc.Init, t, vr)
		}
		if vr.PushConstant {
			c.pushConstant(vr)
		}
		if et := externalElement(elem); et != nil {
			c.externalMatrices(et, modPacking(v.Mods), dc.Name.Span)
		} else if vr.PushConstant {
			c.externalMatrices(t, layout.PackDefault, dc.Name.Span)
		}
		sc.declare(name, vr)
		c.info.Globals = append(c.info.Globals, vr)
	}
}

func hasAttr(as []*syntax.Attribute, name string) bool {
	for _, a := range as {
		if attrName(a) == name {
			return true
		}
	}
	return false
}

func (c *checker) specConstant(fc *fnCtx, vr *Var, v *syntax.VarDecl, dc *syntax.Declarator, idOK bool, id int) {
	bad := func(sp diag.Span, f string, a ...any) { c.errorf(diag.CodeBadSpecConstant, sp, f, a...) }
	t := vr.Type
	if v.Mods&syntax.ModStatic != 0 {
		bad(dc.Name.Span, "a specialization constant cannot be static; write [[vk::constant_id(N)]] const %s %s = ...;", t.String(), vr.Name)
		return
	}
	if v.Mods&syntax.ModConst == 0 {
		bad(dc.Name.Span, "a specialization constant must be const: [[vk::constant_id(N)]] const %s %s = ...;", t.String(), vr.Name)
		return
	}
	s, ok := t.(*layout.ScalarType)
	if !ok || !(s.ScalarKind() == layout.Bool || s.ScalarKind() == layout.Int || s.ScalarKind() == layout.UInt || s.ScalarKind() == layout.Float) {
		if !isErr(t) {
			bad(dc.Name.Span, "a specialization constant must be a bool, int, uint or float, not '%s'", t.String())
		}
		return
	}
	if dc.Init == nil {
		bad(dc.Name.Span, "a specialization constant needs a default value: [[vk::constant_id(N)]] const %s %s = ...;", t.String(), vr.Name)
		return
	}
	op := fc.expr(dc.Init)
	if op.bad() {
		return
	}
	if op.cv == nil || op.cv.Spec {
		bad(dc.Init.Span(), "the default of a specialization constant must be a compile-time constant made of literals and static const values")
		return
	}
	fc.convertTo(dc.Init, op, t)
	if !idOK {
		return
	}
	if specIDsFor(c)[id] {
		bad(dc.Name.Span, "specialization constant id %d is already used; every [[vk::constant_id]] must be unique", id)
		return
	}
	specIDsFor(c)[id] = true
	vr.Kind = VarSpecConst
	vr.SpecID = id
	vr.Const = foldCast(op.cv, s)
}

func specIDsFor(c *checker) map[int]bool {
	if c.specSeen == nil {
		c.specSeen = map[int]bool{}
	}
	return c.specSeen
}

// pushConstant checks a [[vk::push_constant]] variable.
func (c *checker) pushConstant(vr *Var) {
	t := vr.Type
	if r, ok := t.(*layout.ResourceType); ok && r.Resource == layout.ConstantBuffer {
		t = r.Element
	}
	if _, ok := t.(*layout.Struct); !ok {
		if !isErr(t) {
			c.errorf(diag.CodeBadPushConstant, vr.Span, "a push constant block must be a struct, not '%s'; wrap the values in a struct", vr.Type.String())
		}
		return
	}
	l, err := layout.Compute(t, layout.RulesStorage, layout.Options{Enable16BitTypes: c.opts.Enable16BitTypes, DefaultMatrixPacking: c.packing})
	if err != nil {
		c.errorf(diag.CodeBadPushConstant, vr.Span, "%s", err.Error())
		return
	}
	if l.Size > 128 {
		c.warnf(diag.CodePushConstantSize, vr.Span, "the push constant block '%s' is %d bytes; Vulkan guarantees only 128, so it may not fit on every device", vr.Name, l.Size)
	}
}
