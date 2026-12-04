package oneshader

import (
	"bytes"
	"strconv"
	"strings"
)

// jsonObj is a JSON object with its keys in the order written, so output is deterministic.
type jsonObj []jsonKV

type jsonKV struct {
	k string
	v any
}

func (o *jsonObj) add(k string, v any) { *o = append(*o, jsonKV{k, v}) }

func writeJSON(b *bytes.Buffer, v any, indent int) {
	pad := func(n int) {
		b.WriteByte('\n')
		for i := 0; i < n; i++ {
			b.WriteString("  ")
		}
	}
	switch x := v.(type) {
	case nil:
		b.WriteString("null")
	case string:
		b.WriteString(strconv.Quote(x))
	case bool:
		b.WriteString(strconv.FormatBool(x))
	case int:
		b.WriteString(strconv.Itoa(x))
	case uint32:
		b.WriteString(strconv.FormatUint(uint64(x), 10))
	case jsonObj:
		if len(x) == 0 {
			b.WriteString("{}")
			return
		}
		b.WriteByte('{')
		for i, kv := range x {
			if i > 0 {
				b.WriteByte(',')
			}
			pad(indent + 1)
			b.WriteString(strconv.Quote(kv.k))
			b.WriteString(": ")
			writeJSON(b, kv.v, indent+1)
		}
		pad(indent)
		b.WriteByte('}')
	case []any:
		if len(x) == 0 {
			b.WriteString("[]")
			return
		}
		simple := true
		for _, e := range x {
			switch e.(type) {
			case jsonObj, []any:
				simple = false
			}
		}
		b.WriteByte('[')
		for i, e := range x {
			if i > 0 {
				b.WriteByte(',')
				if simple {
					b.WriteByte(' ')
				}
			}
			if !simple {
				pad(indent + 1)
			}
			writeJSON(b, e, indent+1)
		}
		if !simple {
			pad(indent)
		}
		b.WriteByte(']')
	}
}

func strList(ss []string) []any {
	out := make([]any, len(ss))
	for i, s := range ss {
		out[i] = s
	}
	return out
}

func jsonTargetName(t Target) string {
	switch t {
	case TargetMSL:
		return "Msl"
	case TargetWGSL:
		return "Wgsl"
	case TargetIR:
		return "Ir"
	}
	return "SpirV"
}

func jsonStages(s StageSet) []any {
	var out []string
	for _, st := range []Stage{StageVertex, StagePixel, StageCompute} {
		if s.Has(st) {
			out = append(out, st.String())
		}
	}
	return strList(out)
}

func jsonSlots(ss []Slot) []any {
	out := []any{}
	for _, s := range ss {
		out = append(out, jsonObj{{"target", jsonTargetName(s.Target)}, {"set", s.Set}, {"binding", s.Binding}})
	}
	return out
}

var jsonTypeKinds = [...]string{"Scalar", "Vector", "Matrix", "Array", "Struct"}

func jsonType(t *ReflectedType) jsonObj {
	o := jsonObj{{"kind", jsonTypeKinds[t.Kind]}, {"size", t.Size}, {"alignment", t.Alignment}}
	switch t.Kind {
	case TypeScalar:
		o.add("scalar", t.Scalar.String())
	case TypeVector:
		o.add("scalar", t.Scalar.String())
		o.add("components", t.Rows)
	case TypeMatrix:
		o.add("scalar", t.Scalar.String())
		o.add("rows", t.Rows)
		o.add("columns", t.Cols)
		o.add("matrixStride", t.MatrixStride)
		o.add("packing", t.Packing.String())
	case TypeArray:
		o.add("length", t.ArrayLength)
		o.add("stride", t.ArrayStride)
		o.add("element", jsonType(t.Element))
	case TypeStruct:
		o.add("name", t.Name)
		ms := []any{}
		for _, m := range t.Members {
			ms = append(ms, jsonObj{{"name", m.Name}, {"offset", m.Offset}, {"type", jsonType(m.Type)}})
		}
		o.add("members", ms)
	}
	return o
}

var jsonBuiltIns = []string{"None", "Position", "FragCoord", "VertexIndex", "InstanceIndex", "FrontFacing", "FragDepth", "SampleIndex",
	"SampleMask", "PrimitiveIndex", "Layer", "ViewportIndex", "ClipDistance", "CullDistance", "GlobalInvocationId", "LocalInvocationId",
	"WorkgroupId", "LocalInvocationIndex", "SubgroupLocalInvocationId", "SubgroupSize"}

var jsonInterp = []string{"Default", "Flat", "NoPerspective", "Centroid", "Sample"}

func jsonVars(vs []StageVariable) []any {
	out := []any{}
	for _, v := range vs {
		o := jsonObj{{"name", v.Name}, {"semantic", v.Semantic}, {"semanticIndex", v.SemanticIndex}}
		if v.Location >= 0 {
			o.add("location", v.Location)
		}
		o.add("builtIn", jsonBuiltIns[v.BuiltIn])
		o.add("scalar", v.Scalar.String())
		o.add("components", v.Components)
		if v.Format != "" {
			o.add("format", v.Format)
		}
		o.add("offset", v.Offset)
		o.add("interpolation", jsonInterp[v.Interpolation])
		out = append(out, o)
	}
	return out
}

// JSON renders the reflection as the schema-version-1 document that `oneshader --reflect` writes and ParseReflection reads:
// camelCase keys, enums by name, a fixed key order, two-space indentation and "\n" line ends, so the same compile gives the
// same bytes. Hosts that need more than the schema lists (an image format, descriptor heaps, required features) find
// them under additional keys; readers ignore keys they do not know.
func (r *Reflection) JSON() []byte { return reflectionJSON(r) }

func reflectionJSON(r *Reflection) []byte {
	root := jsonObj{{"schemaVersion", 1}, {"source", r.SourceName}}
	var ts []string
	for _, t := range r.Targets {
		ts = append(ts, jsonTargetName(t))
	}
	root.add("targets", strList(ts))
	rs := []any{}
	for _, x := range r.Resources {
		kind := x.HLSLType
		if i := strings.IndexByte(kind, '<'); i >= 0 {
			kind = kind[:i]
		}
		o := jsonObj{{"name", x.Name}, {"kind", x.Kind.String()}, {"hlslType", x.HLSLType}, {"resourceType", kind},
			{"count", x.Count}, {"stages", jsonStages(x.Stages)}, {"slots", jsonSlots(x.Slots)}}
		if len(x.CounterSlots) > 0 {
			o.add("counterSlots", jsonSlots(x.CounterSlots))
		}
		if x.ImageFormat != "" {
			o.add("imageFormat", x.ImageFormat)
		}
		if x.Heap != HeapNone {
			o.add("heap", uint32(x.Heap))
		}
		if len(x.HeapKinds) > 0 {
			var hk []string
			for _, k := range x.HeapKinds {
				hk = append(hk, k.String())
			}
			o.add("heapKinds", strList(hk))
		}
		if x.Layout != nil {
			o.add("layout", jsonType(x.Layout))
		}
		rs = append(rs, o)
	}
	root.add("resources", rs)
	ps := []any{}
	for _, p := range r.PushConstants {
		o := jsonObj{{"name", p.Name}, {"stages", jsonStages(p.Stages)}, {"slots", jsonSlots(p.Slots)}}
		if p.Layout != nil {
			o.add("layout", jsonType(p.Layout))
		}
		ps = append(ps, o)
	}
	root.add("pushConstants", ps)
	if len(r.SpecConstants) > 0 {
		ss := []any{}
		for _, s := range r.SpecConstants {
			slots := []any{}
			for _, sl := range s.Slots {
				slots = append(slots, jsonObj{{"target", jsonTargetName(sl.Target)}, {"index", sl.Index}, {"name", sl.Name}})
			}
			ss = append(ss, jsonObj{{"name", s.Name}, {"id", s.ID}, {"type", specTypeName(s.Scalar.String())}, {"defaultBits", s.DefaultBits}, {"slots", slots}})
		}
		root.add("specConstants", ss)
	}
	es := []any{}
	for _, e := range r.EntryPoints {
		o := jsonObj{{"name", e.Name}, {"stage", e.Stage.String()}}
		if e.Stage == StageCompute {
			o.add("workgroupSize", []any{e.WorkgroupSize[0], e.WorkgroupSize[1], e.WorkgroupSize[2]})
		}
		if e.Stage == StageVertex {
			o.add("vertexStride", e.VertexStride)
		}
		o.add("inputs", jsonVars(e.Inputs))
		o.add("outputs", jsonVars(e.Outputs))
		o.add("usedResources", strList(e.UsedResources))
		if e.PushConstant != "" {
			o.add("pushConstant", e.PushConstant)
		}
		if len(e.UsedSpecConstants) > 0 {
			o.add("usedSpecConstants", strList(e.UsedSpecConstants))
		}
		if e.RequiredFeatures != 0 {
			o.add("requiredFeatures", uint32(e.RequiredFeatures))
		}
		if e.SubgroupOperations != 0 {
			o.add("subgroupOperations", uint32(e.SubgroupOperations))
		}
		if e.DescriptorHeaps != 0 {
			o.add("descriptorHeaps", uint32(e.DescriptorHeaps))
		}
		es = append(es, o)
	}
	root.add("entryPoints", es)
	var b bytes.Buffer
	writeJSON(&b, root, 0)
	b.WriteByte('\n')
	return b.Bytes()
}

func specTypeName(scalar string) string {
	switch scalar {
	case "Bool":
		return "Bool"
	case "Int":
		return "Int"
	case "UInt":
		return "UInt"
	}
	return "Float"
}
