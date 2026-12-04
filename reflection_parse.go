package oneshader

import (
	"bytes"
	"encoding/json"
	"fmt"

	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/shader"
)

type jType struct {
	Kind         string    `json:"kind"`
	Size         uint32    `json:"size"`
	Alignment    uint32    `json:"alignment"`
	Scalar       string    `json:"scalar"`
	Components   uint32    `json:"components"`
	Rows         uint32    `json:"rows"`
	Columns      uint32    `json:"columns"`
	MatrixStride uint32    `json:"matrixStride"`
	ElementBytes uint32    `json:"elementBytes"`
	Packing      string    `json:"packing"`
	Length       uint32    `json:"length"`
	Stride       uint32    `json:"stride"`
	Element      *jType    `json:"element"`
	Name         string    `json:"name"`
	Members      []jMember `json:"members"`
}

type jMember struct {
	Name   string `json:"name"`
	Offset uint32 `json:"offset"`
	Type   *jType `json:"type"`
}

type jSlot struct {
	Target  string `json:"target"`
	Set     uint32 `json:"set"`
	Binding uint32 `json:"binding"`
}

type jResource struct {
	Name         string   `json:"name"`
	Kind         string   `json:"kind"`
	HLSLType     string   `json:"hlslType"`
	Count        uint32   `json:"count"`
	Stages       []string `json:"stages"`
	Slots        []jSlot  `json:"slots"`
	CounterSlots []jSlot  `json:"counterSlots"`
	ImageFormat  string   `json:"imageFormat"`
	Heap         uint32   `json:"heap"`
	HeapKinds    []string `json:"heapKinds"`
	Layout       *jType   `json:"layout"`
}

type jPush struct {
	Name   string   `json:"name"`
	Stages []string `json:"stages"`
	Slots  []jSlot  `json:"slots"`
	Layout *jType   `json:"layout"`
}

type jSpec struct {
	Name        string `json:"name"`
	ID          uint32 `json:"id"`
	Type        string `json:"type"`
	DefaultBits uint32 `json:"defaultBits"`
	Slots       []struct {
		Target string `json:"target"`
		Index  uint32 `json:"index"`
		Name   string `json:"name"`
	} `json:"slots"`
}

type jVar struct {
	Name          string `json:"name"`
	Semantic      string `json:"semantic"`
	SemanticIndex uint32 `json:"semanticIndex"`
	Location      *int   `json:"location"`
	BuiltIn       string `json:"builtIn"`
	Scalar        string `json:"scalar"`
	Components    uint32 `json:"components"`
	Format        string `json:"format"`
	Offset        uint32 `json:"offset"`
	Interpolation string `json:"interpolation"`
}

type jEntry struct {
	Name               string   `json:"name"`
	Stage              string   `json:"stage"`
	WorkgroupSize      []uint32 `json:"workgroupSize"`
	VertexStride       uint32   `json:"vertexStride"`
	Inputs             []jVar   `json:"inputs"`
	Outputs            []jVar   `json:"outputs"`
	UsedResources      []string `json:"usedResources"`
	PushConstant       string   `json:"pushConstant"`
	UsedSpecConstants  []string `json:"usedSpecConstants"`
	RequiredFeatures   uint32   `json:"requiredFeatures"`
	SubgroupOperations uint32   `json:"subgroupOperations"`
	DescriptorHeaps    uint32   `json:"descriptorHeaps"`
}

type jReflection struct {
	SchemaVersion int         `json:"schemaVersion"`
	Source        string      `json:"source"`
	Targets       []string    `json:"targets"`
	Resources     []jResource `json:"resources"`
	PushConstants []jPush     `json:"pushConstants"`
	SpecConstants []jSpec     `json:"specConstants"`
	EntryPoints   []jEntry    `json:"entryPoints"`
}

func jerr(format string, args ...any) error {
	return fmt.Errorf("%w: "+format, append([]any{ErrReflectionFormat}, args...)...)
}

// maxReflectionDepth bounds how deeply a layout may nest in a document.
const maxReflectionDepth = 64

// parseReflectionJSON reads the document AppendJSON writes. It rejects other schema versions, unknown enum names and
// layouts nested deeper than 64 levels with an error that wraps ErrReflectionFormat, and ignores unknown keys.
func parseReflectionJSON(data []byte) (*Reflection, error) {
	var j jReflection
	if err := json.Unmarshal(data, &j); err != nil {
		return nil, jerr("%v", err)
	}
	if j.SchemaVersion != 1 {
		return nil, jerr("schemaVersion %d is not 1", j.SchemaVersion)
	}
	r := &Reflection{SourceName: j.Source}
	for _, t := range j.Targets {
		tt, err := targetFromJSON(t)
		if err != nil {
			return nil, err
		}
		r.Targets = append(r.Targets, tt)
	}
	slots := func(in []jSlot) ([]Slot, error) {
		var out []Slot
		for _, s := range in {
			t, err := targetFromJSON(s.Target)
			if err != nil {
				return nil, err
			}
			out = append(out, Slot{Target: t, Set: s.Set, Binding: s.Binding})
		}
		return out, nil
	}
	for _, x := range j.Resources {
		k, ok := kindFromName(x.Kind)
		if !ok {
			return nil, jerr("resource %s: unknown kind %q", x.Name, x.Kind)
		}
		res := Resource{Name: x.Name, Kind: k, HLSLType: x.HLSLType, Count: x.Count, ImageFormat: x.ImageFormat, Heap: Heap(x.Heap)}
		var err error
		if res.Stages, err = stagesFromJSON(x.Stages); err != nil {
			return nil, err
		}
		if res.Slots, err = slots(x.Slots); err != nil {
			return nil, err
		}
		if res.CounterSlots, err = slots(x.CounterSlots); err != nil {
			return nil, err
		}
		for _, hk := range x.HeapKinds {
			kk, ok := kindFromName(hk)
			if !ok {
				return nil, jerr("resource %s: unknown heap kind %q", x.Name, hk)
			}
			res.HeapKinds = append(res.HeapKinds, kk)
		}
		if res.Layout, err = typeFromJSON(x.Layout, 0); err != nil {
			return nil, err
		}
		r.Resources = append(r.Resources, res)
	}
	for _, p := range j.PushConstants {
		pc := PushConstant{Name: p.Name}
		var err error
		if pc.Stages, err = stagesFromJSON(p.Stages); err != nil {
			return nil, err
		}
		if pc.Slots, err = slots(p.Slots); err != nil {
			return nil, err
		}
		if pc.Layout, err = typeFromJSON(p.Layout, 0); err != nil {
			return nil, err
		}
		r.PushConstants = append(r.PushConstants, pc)
	}
	for _, s := range j.SpecConstants {
		sk, ok := layout.ParseScalarKind(s.Type)
		if !ok {
			return nil, jerr("spec constant %s: unknown type %q", s.Name, s.Type)
		}
		if s.Type == "Float" {
			sk = layout.Float
		}
		sc := SpecConstant{Name: s.Name, ID: s.ID, Scalar: sk, DefaultBits: s.DefaultBits}
		for _, sl := range s.Slots {
			t, err := targetFromJSON(sl.Target)
			if err != nil {
				return nil, err
			}
			sc.Slots = append(sc.Slots, SpecSlot{Target: t, Index: sl.Index, Name: sl.Name})
		}
		r.SpecConstants = append(r.SpecConstants, sc)
	}
	for _, e := range j.EntryPoints {
		ep := EntryPoint{Name: e.Name, VertexStride: e.VertexStride, UsedResources: e.UsedResources, PushConstant: e.PushConstant,
			UsedSpecConstants: e.UsedSpecConstants, RequiredFeatures: Features(e.RequiredFeatures),
			SubgroupOperations: SubgroupOps(e.SubgroupOperations), DescriptorHeaps: Heap(e.DescriptorHeaps)}
		switch e.Stage {
		case "Vertex":
			ep.Stage = StageVertex
		case "Pixel":
			ep.Stage = StagePixel
		case "Compute":
			ep.Stage = StageCompute
		default:
			return nil, jerr("entry point %s: unknown stage %q", e.Name, e.Stage)
		}
		if len(e.WorkgroupSize) == 3 {
			copy(ep.WorkgroupSize[:], e.WorkgroupSize)
		}
		var err error
		if ep.Inputs, err = varsFromJSON(e.Inputs); err != nil {
			return nil, err
		}
		if ep.Outputs, err = varsFromJSON(e.Outputs); err != nil {
			return nil, err
		}
		r.EntryPoints = append(r.EntryPoints, ep)
	}
	return r, nil
}

func targetFromJSON(s string) (Target, error) {
	switch s {
	case "SpirV":
		return TargetSPIRV, nil
	case "Msl":
		return TargetMSL, nil
	case "Wgsl":
		return TargetWGSL, nil
	case "Ir":
		return TargetIR, nil
	case "Dxil":
		return TargetDXIL, nil
	}
	return 0, jerr("unknown target %q", s)
}

func kindFromName(s string) (ResourceKind, bool) {
	return resourceKindOf(s)
}

func stagesFromJSON(ss []string) (StageSet, error) {
	var out StageSet
	for _, s := range ss {
		switch s {
		case "Vertex":
			out |= StagesVertex
		case "Pixel":
			out |= StagesPixel
		case "Compute":
			out |= StagesCompute
		default:
			return 0, jerr("unknown stage %q", s)
		}
	}
	return out, nil
}

func indexOf(list []string, s string) (int, bool) {
	for i, x := range list {
		if x == s {
			return i, true
		}
	}
	return 0, false
}

func varsFromJSON(in []jVar) ([]StageVariable, error) {
	var out []StageVariable
	for _, v := range in {
		sv := StageVariable{Name: v.Name, Semantic: v.Semantic, SemanticIndex: v.SemanticIndex, Location: -1, Components: v.Components,
			Format: shader.VertexFormat(v.Format), Offset: v.Offset}
		if v.Location != nil {
			sv.Location = *v.Location
		}
		b, ok := indexOf(jsonBuiltIns, v.BuiltIn)
		if !ok {
			return nil, jerr("variable %s: unknown builtIn %q", v.Name, v.BuiltIn)
		}
		sv.BuiltIn = BuiltIn(b)
		ip, ok := indexOf(jsonInterp, v.Interpolation)
		if !ok {
			return nil, jerr("variable %s: unknown interpolation %q", v.Name, v.Interpolation)
		}
		sv.Interpolation = Interpolation(ip)
		sk, ok := layout.ParseScalarKind(v.Scalar)
		if !ok {
			return nil, jerr("variable %s: unknown scalar %q", v.Name, v.Scalar)
		}
		sv.Scalar = sk
		out = append(out, sv)
	}
	return out, nil
}

func typeFromJSON(j *jType, depth int) (*ReflectedType, error) {
	if j == nil {
		return nil, nil
	}
	if depth > maxReflectionDepth {
		return nil, jerr("layouts nest deeper than %d levels", maxReflectionDepth)
	}
	t := &ReflectedType{Size: j.Size, Alignment: j.Alignment}
	k, ok := indexOf(jsonTypeKinds[:], j.Kind)
	if !ok {
		return nil, jerr("unknown type kind %q", j.Kind)
	}
	t.Kind = TypeKind(k)
	if j.Scalar != "" {
		sk, ok := layout.ParseScalarKind(j.Scalar)
		if !ok {
			return nil, jerr("unknown scalar %q", j.Scalar)
		}
		t.Scalar = sk
	}
	switch t.Kind {
	case TypeVector:
		t.Components = j.Components
	case TypeMatrix:
		t.Rows, t.Cols, t.MatrixStride, t.ElementBytes = j.Rows, j.Columns, j.MatrixStride, j.ElementBytes
		if j.Packing == "RowMajor" {
			t.Packing = layout.RowMajor
		}
	case TypeArray:
		t.ArrayLength, t.ArrayStride = j.Length, j.Stride
		var err error
		if t.Element, err = typeFromJSON(j.Element, depth+1); err != nil {
			return nil, err
		}
	case TypeStruct:
		t.Name = j.Name
		for _, m := range j.Members {
			mt, err := typeFromJSON(m.Type, depth+1)
			if err != nil {
				return nil, err
			}
			t.Members = append(t.Members, ReflectedMember{Name: m.Name, Offset: m.Offset, Type: mt})
		}
	}
	return t, nil
}

// UnmarshalJSON implements json.Unmarshaler for the schema-version-1 document AppendJSON writes. It rejects other
// schema versions, unknown enum names and layouts nested deeper than 64 levels with an error that wraps
// ErrReflectionFormat, and ignores unknown keys.
func (r *Reflection) UnmarshalJSON(data []byte) error {
	p, err := parseReflectionJSON(data)
	if err != nil {
		return err
	}
	*r = *p
	return nil
}

// MarshalJSON implements json.Marshaler: the schema-version-1 JSON document in compact form, which is what
// encoding/json writes for a Reflection. AppendJSON gives the indented, byte-stable form.
func (r *Reflection) MarshalJSON() ([]byte, error) {
	var buf bytes.Buffer
	if err := json.Compact(&buf, r.AppendJSON(nil)); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// AppendJSON appends the schema-version-1 JSON document `oneshader --reflect` writes, indented and without a
// final newline, to b. The bytes depend only on the reflection, so equal reflections give equal documents.
func (r *Reflection) AppendJSON(b []byte) []byte { return append(b, bytesTrim(reflectionJSON(r))...) }

func bytesTrim(b []byte) []byte {
	for len(b) > 0 && (b[len(b)-1] == '\n') {
		b = b[:len(b)-1]
	}
	return b
}
