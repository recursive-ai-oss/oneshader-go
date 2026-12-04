package oneshader

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"
	"unicode/utf8"

	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/shader"
)

// ReflectionFormatVersion is the version of the line-based reflection text that WriteTo writes and ParseReflection
// reads.
const ReflectionFormatVersion = 1

const reflectionMagic = "oneshader-reflection"

// ErrReflectionFormat is wrapped by every error ParseReflection returns for a document it rejects.
var ErrReflectionFormat = errors.New("oneshader: invalid reflection text")

var interpolationNames = [...]string{"Default", "Flat", "NoPerspective", "Centroid", "Sample"}

var builtInNames = [...]string{"None", "Position", "FragCoord", "VertexIndex", "InstanceIndex", "FrontFacing", "FragDepth",
	"SampleIndex", "SampleMask", "PrimitiveIndex", "Layer", "ViewportIndex", "ClipDistance", "CullDistance",
	"GlobalInvocationId", "LocalInvocationId", "WorkgroupId", "LocalInvocationIndex", "SubgroupLocalInvocationId", "SubgroupSize"}

var typeKindNames = [...]string{"Scalar", "Vector", "Matrix", "Array", "Struct"}

// String returns the built-in's name as reflection spells it: "Position", "GlobalInvocationId".
func (b BuiltIn) String() string {
	if int(b) < len(builtInNames) {
		return builtInNames[b]
	}
	return "BuiltIn(" + strconv.Itoa(int(b)) + ")"
}

// String returns "Scalar", "Vector", "Matrix", "Array" or "Struct".
func (k TypeKind) String() string {
	if int(k) < len(typeKindNames) {
		return typeKindNames[k]
	}
	return "TypeKind(" + strconv.Itoa(int(k)) + ")"
}

// ResourceType returns the HLSL resource type without template arguments ("Texture2D" for
// "Texture2D<float4>"). A constant buffer declared with cbuffer has no HLSL type text and reports "ConstantBuffer".
func (r *Resource) ResourceType() string {
	s := r.HLSLType
	for i := 0; i < len(s); i++ {
		if s[i] == '<' || s[i] == '[' {
			return s[:i]
		}
	}
	if s == "" && r.Kind == KindConstantBuffer {
		return "ConstantBuffer"
	}
	return s
}

// WriteTo writes the reflection in its line-based text form: UTF-8, "\n" line ends, one record per line, declaration
// order, nothing machine-specific. Equal reflections give identical bytes.
func (r *Reflection) WriteTo(w io.Writer) (int64, error) {
	n, err := w.Write(r.AppendText(nil))
	return int64(n), err
}

// MarshalText implements encoding.TextMarshaler with the same text WriteTo writes.
func (r *Reflection) MarshalText() ([]byte, error) { return r.AppendText(nil), nil }

// Equal reports whether two reflections describe the same interface, that is whether they write the same text.
func (r *Reflection) Equal(o *Reflection) bool {
	if r == nil || o == nil {
		return r == o
	}
	return bytes.Equal(r.AppendText(nil), o.AppendText(nil))
}

// AppendText appends the text WriteTo writes to b.
func (r *Reflection) AppendText(b []byte) []byte {
	w := &fmtWriter{b: b}
	w.line(0, reflectionMagic+" "+strconv.Itoa(ReflectionFormatVersion))
	w.line(0, "source name="+quoteValue(r.SourceName))
	tn := make([]string, len(r.Targets))
	for i, t := range r.Targets {
		tn[i] = targetFormatName(t)
	}
	w.line(0, "targets list="+listValue(tn))
	for i := range r.Resources {
		w.resource(&r.Resources[i])
	}
	for i := range r.PushConstants {
		p := &r.PushConstants[i]
		w.line(0, "push name="+quoteValue(p.Name)+" stages="+stagesValue(p.Stages))
		w.slots(1, "slot", p.Slots)
		w.layout(1, p.Layout)
	}
	for i := range r.SpecConstants {
		s := &r.SpecConstants[i]
		w.line(0, "spec name="+quoteValue(s.Name)+" id="+u32(s.ID)+" scalar="+s.Scalar.String()+" default="+u32(s.DefaultBits))
		for _, sl := range s.Slots {
			w.line(1, "slot target="+targetFormatName(sl.Target)+" index="+u32(sl.Index)+" name="+quoteValue(sl.Name))
		}
	}
	for i := range r.EntryPoints {
		w.entry(&r.EntryPoints[i])
	}
	return w.b
}

type fmtWriter struct{ b []byte }

func (w *fmtWriter) line(depth int, s string) {
	for i := 0; i < depth; i++ {
		w.b = append(w.b, ' ', ' ')
	}
	w.b = append(w.b, s...)
	w.b = append(w.b, '\n')
}

func u32(v uint32) string { return strconv.FormatUint(uint64(v), 10) }

func targetFormatName(t Target) string {
	switch t {
	case TargetMSL:
		return "Msl"
	case TargetWGSL:
		return "Wgsl"
	case TargetIR:
		return "IR"
	case TargetDXIL:
		return "Dxil"
	}
	return "SpirV"
}

func targetFromFormat(s string) (Target, bool) {
	switch s {
	case "SpirV":
		return TargetSPIRV, true
	case "Msl":
		return TargetMSL, true
	case "Wgsl":
		return TargetWGSL, true
	case "IR":
		return TargetIR, true
	case "Dxil":
		return TargetDXIL, true
	}
	return 0, false
}

func listValue(items []string) string {
	if len(items) == 0 {
		return "-"
	}
	return strings.Join(items, ",")
}

func stagesValue(s StageSet) string {
	var out []string
	for _, st := range []Stage{StageVertex, StagePixel, StageCompute} {
		if s.Has(st) {
			out = append(out, st.String())
		}
	}
	return listValue(out)
}

func quoteValue(s string) string {
	var b strings.Builder
	b.WriteByte('"')
	for _, r := range s {
		switch {
		case r == '\\':
			b.WriteString(`\\`)
		case r == '"':
			b.WriteString(`\"`)
		case r == '\n':
			b.WriteString(`\n`)
		case r == '\r':
			b.WriteString(`\r`)
		case r == '\t':
			b.WriteString(`\t`)
		case r < 0x20 || r == 0x7f || r == utf8.RuneError:
			fmt.Fprintf(&b, `\u%04X`, r)
		case r > 0xffff:
			r -= 0x10000
			fmt.Fprintf(&b, `\u%04X\u%04X`, 0xd800+(r>>10), 0xdc00+(r&0x3ff))
		default:
			b.WriteRune(r)
		}
	}
	b.WriteByte('"')
	return b.String()
}

func (w *fmtWriter) slots(depth int, kw string, ss []Slot) {
	for _, s := range ss {
		w.line(depth, kw+" target="+targetFormatName(s.Target)+" set="+u32(s.Set)+" binding="+u32(s.Binding))
	}
}

func (w *fmtWriter) resource(x *Resource) {
	s := "resource name=" + quoteValue(x.Name) + " kind=" + x.Kind.String() + " count=" + u32(x.Count) + " stages=" + stagesValue(x.Stages) +
		" rtype=" + x.ResourceType() + " hlsl=" + quoteValue(x.HLSLType)
	if x.ImageFormat != "" {
		s += " format=" + x.ImageFormat
	}
	if x.Heap != HeapNone {
		s += " heap=" + heapName(x.Heap)
		ks := make([]string, len(x.HeapKinds))
		for i, k := range x.HeapKinds {
			ks[i] = k.String()
		}
		s += " heapkinds=" + listValue(ks)
	}
	w.line(0, s)
	w.slots(1, "slot", x.Slots)
	w.slots(1, "counter", x.CounterSlots)
	w.layout(1, x.Layout)
}

func heapName(h Heap) string {
	if h == HeapSampler {
		return "Sampler"
	}
	return "Resource"
}

func (w *fmtWriter) layout(depth int, t *ReflectedType) {
	if t == nil {
		return
	}
	w.line(depth, "layout")
	w.typ(depth+1, t)
}

// ebytesAttr writes the element width of a matrix whose elements are not 4 bytes wide, and nothing otherwise.
func ebytesAttr(n uint32) string {
	if n == 0 {
		return ""
	}
	return " ebytes=" + u32(n)
}

func (w *fmtWriter) typ(depth int, t *ReflectedType) {
	w.line(depth, "type kind="+t.Kind.String()+" scalar="+t.Scalar.String()+" rows="+u32(t.Rows+t.Components)+" cols="+u32(t.Cols)+
		" name="+quoteValue(t.Name)+" size="+u32(t.Size)+" align="+u32(t.Alignment)+" length="+u32(t.ArrayLength)+
		" stride="+u32(t.ArrayStride)+" mstride="+u32(t.MatrixStride)+" packing="+t.Packing.String()+ebytesAttr(t.ElementBytes))
	if t.Kind == TypeArray && t.Element != nil {
		w.line(depth+1, "element")
		w.typ(depth+2, t.Element)
	}
	for _, m := range t.Members {
		w.line(depth+1, "member name="+quoteValue(m.Name)+" offset="+u32(m.Offset))
		if m.Type != nil {
			w.typ(depth+2, m.Type)
		}
	}
}

func (w *fmtWriter) entry(e *EntryPoint) {
	w.line(0, "entry name="+quoteValue(e.Name)+" stage="+e.Stage.String()+" workgroup="+u32(e.WorkgroupSize[0])+","+u32(e.WorkgroupSize[1])+
		","+u32(e.WorkgroupSize[2])+" stride="+u32(e.VertexStride))
	for _, v := range e.Inputs {
		w.variable("input", v)
	}
	for _, v := range e.Outputs {
		w.variable("output", v)
	}
	for _, u := range e.UsedResources {
		w.line(1, "uses name="+quoteValue(u))
	}
	if e.PushConstant != "" {
		w.line(1, "pushuse name="+quoteValue(e.PushConstant))
	}
	for _, u := range e.UsedSpecConstants {
		w.line(1, "specuse name="+quoteValue(u))
	}
	if e.RequiredFeatures != 0 {
		w.line(1, "features bits="+u32(uint32(e.RequiredFeatures)))
	}
	if e.SubgroupOperations != 0 {
		w.line(1, "subgroups bits="+u32(uint32(e.SubgroupOperations)))
	}
	if e.DescriptorHeaps != 0 {
		w.line(1, "heaps bits="+u32(uint32(e.DescriptorHeaps)))
	}
}

func (w *fmtWriter) variable(kw string, v StageVariable) {
	loc := "-"
	if v.Location >= 0 {
		loc = strconv.Itoa(v.Location)
	}
	f := "None"
	if v.Format != "" {
		f = asciiUpperFirst(string(v.Format))
	}
	w.line(1, kw+" name="+quoteValue(v.Name)+" semantic="+quoteValue(v.Semantic)+" index="+u32(v.SemanticIndex)+" location="+loc+
		" builtin="+v.BuiltIn.String()+" scalar="+v.Scalar.String()+" components="+u32(v.Components)+" format="+f+
		" offset="+u32(v.Offset)+" interp="+interpolationNames[v.Interpolation%5])
}

// ---- reading ----

// ParseReflection reads the text WriteTo writes. It rejects a document with another version, a missing or
// malformed header, or a malformed known record, with an error that wraps ErrReflectionFormat; unknown records
// and unknown attributes are ignored so newer writers stay readable. Nesting is bounded.
func ParseReflection(data []byte) (*Reflection, error) {
	if len(data) >= 3 && data[0] == 0xef && data[1] == 0xbb && data[2] == 0xbf {
		return nil, fmtErr(1, "byte-order mark")
	}
	if !utf8.Valid(data) {
		return nil, fmtErr(1, "not valid UTF-8")
	}
	lines := strings.Split(string(data), "\n")
	if len(lines) > 0 && lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	if len(lines) == 0 {
		return nil, fmtErr(1, "empty document: want the header line %q", reflectionMagic+" 1")
	}
	hdr := strings.TrimSuffix(lines[0], "\r")
	f := strings.Fields(hdr)
	if len(f) != 2 || f[0] != reflectionMagic {
		return nil, fmtErr(1, "missing header line %q", reflectionMagic+" 1")
	}
	if f[1] != strconv.Itoa(ReflectionFormatVersion) {
		return nil, fmtErr(1, "unsupported version %s: this reader reads version %d only", f[1], ReflectionFormatVersion)
	}
	var recs []fmtRec
	prev := 0
	for i := 1; i < len(lines); i++ {
		ln := strings.TrimSuffix(lines[i], "\r")
		if strings.TrimSpace(ln) == "" {
			continue
		}
		rec, err := parseRec(ln, i+1)
		if err != nil {
			return nil, err
		}
		if rec.depth > prev+1 {
			return nil, fmtErr(i+1, "indentation jumps from level %d to %d", prev, rec.depth)
		}
		prev = rec.depth
		recs = append(recs, rec)
	}
	p := &fmtParser{recs: recs}
	r := &Reflection{}
	if err := p.reflection(r); err != nil {
		return nil, err
	}
	return r, nil
}

// ReadReflection reads all of rd and parses it with ParseReflection.
func ReadReflection(rd io.Reader) (*Reflection, error) {
	b, err := io.ReadAll(io.LimitReader(rd, 1<<28))
	if err != nil {
		return nil, err
	}
	return ParseReflection(b)
}

func fmtErr(line int, format string, a ...any) error {
	return fmt.Errorf("%w: line %d: %s", ErrReflectionFormat, line, fmt.Sprintf(format, a...))
}

type fmtRec struct {
	line  int
	depth int
	kw    string
	attrs []fmtAttr
}

type fmtAttr struct{ k, v string }

func (r *fmtRec) get(k string) (string, bool) {
	for _, a := range r.attrs {
		if a.k == k {
			return a.v, true
		}
	}
	return "", false
}

func parseRec(ln string, no int) (fmtRec, error) {
	n := len(ln) - len(strings.TrimLeft(ln, " "))
	if n%2 != 0 {
		return fmtRec{}, fmtErr(no, "indentation is not a multiple of two")
	}
	rec := fmtRec{line: no, depth: n / 2}
	s := ln[n:]
	i := 0
	for i < len(s) && s[i] != ' ' {
		i++
	}
	rec.kw = s[:i]
	for i < len(s) {
		for i < len(s) && s[i] == ' ' {
			i++
		}
		if i >= len(s) {
			break
		}
		st := i
		for i < len(s) && s[i] != '=' && s[i] != ' ' {
			i++
		}
		if i >= len(s) || s[i] != '=' {
			return fmtRec{}, fmtErr(no, "attribute %q has no value", s[st:i])
		}
		key := s[st:i]
		i++
		var val string
		if i < len(s) && s[i] == '"' {
			var err error
			val, i, err = unquote(s, i, no)
			if err != nil {
				return fmtRec{}, err
			}
		} else {
			vs := i
			for i < len(s) && s[i] != ' ' {
				i++
			}
			val = s[vs:i]
		}
		rec.attrs = append(rec.attrs, fmtAttr{key, val})
	}
	return rec, nil
}

func unquote(s string, i, no int) (string, int, error) {
	var b strings.Builder
	i++
	for i < len(s) {
		c := s[i]
		switch {
		case c == '"':
			return b.String(), i + 1, nil
		case c == '\\':
			if i+1 >= len(s) {
				return "", 0, fmtErr(no, "unterminated escape")
			}
			switch s[i+1] {
			case '\\', '"':
				b.WriteByte(s[i+1])
			case 'n':
				b.WriteByte('\n')
			case 'r':
				b.WriteByte('\r')
			case 't':
				b.WriteByte('\t')
			case 'u':
				if i+6 > len(s) {
					return "", 0, fmtErr(no, "short \\u escape")
				}
				v, err := strconv.ParseUint(s[i+2:i+6], 16, 32)
				if err != nil {
					return "", 0, fmtErr(no, "bad \\u escape")
				}
				r := rune(v)
				i += 4
				if r >= 0xd800 && r < 0xdc00 && i+7 < len(s) && s[i+2] == '\\' && s[i+3] == 'u' {
					if lo, err := strconv.ParseUint(s[i+4:i+8], 16, 32); err == nil && lo >= 0xdc00 && lo < 0xe000 {
						r = 0x10000 + (r-0xd800)<<10 + rune(lo) - 0xdc00
						i += 6
					}
				}
				b.WriteRune(r)
			default:
				return "", 0, fmtErr(no, "unknown escape \\%c", s[i+1])
			}
			i += 2
		default:
			b.WriteByte(c)
			i++
		}
	}
	return "", 0, fmtErr(no, "unterminated string")
}

type fmtParser struct {
	recs []fmtRec
	pos  int
}

func (p *fmtParser) done() bool { return p.pos >= len(p.recs) }

// children returns the records strictly deeper than depth that follow position p.pos-1, consuming them.
func (p *fmtParser) children(depth int) []fmtRec {
	st := p.pos
	for p.pos < len(p.recs) && p.recs[p.pos].depth > depth {
		p.pos++
	}
	return p.recs[st:p.pos]
}

func (p *fmtParser) reflection(r *Reflection) error {
	for !p.done() {
		rec := p.recs[p.pos]
		p.pos++
		kids := p.children(rec.depth)
		if rec.depth != 0 {
			return fmtErr(rec.line, "unexpected indentation")
		}
		var err error
		switch rec.kw {
		case "source":
			r.SourceName, err = strAttr(&rec, "name")
		case "targets":
			err = parseTargets(&rec, r)
		case "resource":
			var x Resource
			x, err = parseResource(&rec, kids)
			r.Resources = append(r.Resources, x)
		case "push":
			var x PushConstant
			x, err = parsePush(&rec, kids)
			r.PushConstants = append(r.PushConstants, x)
		case "spec":
			var x SpecConstant
			x, err = parseSpec(&rec, kids)
			r.SpecConstants = append(r.SpecConstants, x)
		case "entry":
			var x EntryPoint
			x, err = parseEntry(&rec, kids)
			r.EntryPoints = append(r.EntryPoints, x)
		}
		if err != nil {
			return err
		}
	}
	return nil
}

func strAttr(r *fmtRec, k string) (string, error) {
	v, ok := r.get(k)
	if !ok {
		return "", fmtErr(r.line, "%s record lacks %s", r.kw, k)
	}
	return v, nil
}

func numAttr(r *fmtRec, k string) (uint32, error) {
	v, ok := r.get(k)
	if !ok {
		return 0, fmtErr(r.line, "%s record lacks %s", r.kw, k)
	}
	n, err := strconv.ParseUint(v, 10, 32)
	if err != nil {
		return 0, fmtErr(r.line, "%s=%q is not an unsigned number", k, v)
	}
	return uint32(n), nil
}

func listAttr(r *fmtRec, k string) ([]string, error) {
	v, err := strAttr(r, k)
	if err != nil || v == "-" || v == "" {
		return nil, err
	}
	return strings.Split(v, ","), nil
}

func parseTargets(r *fmtRec, out *Reflection) error {
	l, err := listAttr(r, "list")
	if err != nil {
		return err
	}
	for _, n := range l {
		t, ok := targetFromFormat(n)
		if !ok {
			return fmtErr(r.line, "unknown target %q", n)
		}
		out.Targets = append(out.Targets, t)
	}
	return nil
}

func parseStages(r *fmtRec) (StageSet, error) {
	l, err := listAttr(r, "stages")
	if err != nil {
		return 0, err
	}
	var s StageSet
	for _, n := range l {
		switch n {
		case "Vertex":
			s |= 1 << StageVertex
		case "Pixel":
			s |= 1 << StagePixel
		case "Compute":
			s |= 1 << StageCompute
		default:
			return 0, fmtErr(r.line, "unknown stage %q", n)
		}
	}
	return s, nil
}

func parseSlot(r *fmtRec) (Slot, error) {
	tn, err := strAttr(r, "target")
	if err != nil {
		return Slot{}, err
	}
	t, ok := targetFromFormat(tn)
	if !ok {
		return Slot{}, fmtErr(r.line, "unknown target %q", tn)
	}
	set, err := numAttr(r, "set")
	if err != nil {
		return Slot{}, err
	}
	b, err := numAttr(r, "binding")
	return Slot{Target: t, Set: set, Binding: b}, err
}

func resourceKindOf(s string) (ResourceKind, bool) {
	for k := KindConstantBuffer; k <= KindStorageTexelBuffer; k++ {
		if k.String() == s {
			return k, true
		}
	}
	return 0, false
}

func parseResource(r *fmtRec, kids []fmtRec) (Resource, error) {
	var x Resource
	var err error
	if x.Name, err = strAttr(r, "name"); err != nil {
		return x, err
	}
	ks, err := strAttr(r, "kind")
	if err != nil {
		return x, err
	}
	k, ok := resourceKindOf(ks)
	if !ok {
		return x, fmtErr(r.line, "unknown resource kind %q", ks)
	}
	x.Kind = k
	if x.Count, err = numAttr(r, "count"); err != nil {
		return x, err
	}
	if x.Stages, err = parseStages(r); err != nil {
		return x, err
	}
	x.HLSLType, _ = r.get("hlsl")
	x.ImageFormat, _ = r.get("format")
	if h, ok := r.get("heap"); ok {
		switch h {
		case "Resource":
			x.Heap = HeapResource
		case "Sampler":
			x.Heap = HeapSampler
		default:
			return x, fmtErr(r.line, "unknown heap %q", h)
		}
	}
	if l, _ := listAttr(r, "heapkinds"); l != nil {
		for _, n := range l {
			hk, ok := resourceKindOf(n)
			if !ok {
				return x, fmtErr(r.line, "unknown resource kind %q", n)
			}
			x.HeapKinds = append(x.HeapKinds, hk)
		}
	}
	for i := 0; i < len(kids); i++ {
		c := kids[i]
		if c.depth != r.depth+1 {
			continue
		}
		switch c.kw {
		case "slot", "counter":
			s, err := parseSlot(&c)
			if err != nil {
				return x, err
			}
			if c.kw == "slot" {
				x.Slots = append(x.Slots, s)
			} else {
				x.CounterSlots = append(x.CounterSlots, s)
			}
		case "layout":
			if x.Layout, err = parseLayout(kids[i+1:], c.depth); err != nil {
				return x, err
			}
		}
	}
	return x, nil
}

func parsePush(r *fmtRec, kids []fmtRec) (PushConstant, error) {
	var x PushConstant
	var err error
	if x.Name, err = strAttr(r, "name"); err != nil {
		return x, err
	}
	if x.Stages, err = parseStages(r); err != nil {
		return x, err
	}
	for i := 0; i < len(kids); i++ {
		c := kids[i]
		if c.depth != r.depth+1 {
			continue
		}
		switch c.kw {
		case "slot":
			s, err := parseSlot(&c)
			if err != nil {
				return x, err
			}
			x.Slots = append(x.Slots, s)
		case "layout":
			if x.Layout, err = parseLayout(kids[i+1:], c.depth); err != nil {
				return x, err
			}
		}
	}
	return x, nil
}

func parseSpec(r *fmtRec, kids []fmtRec) (SpecConstant, error) {
	var x SpecConstant
	var err error
	if x.Name, err = strAttr(r, "name"); err != nil {
		return x, err
	}
	if x.ID, err = numAttr(r, "id"); err != nil {
		return x, err
	}
	sn, err := strAttr(r, "scalar")
	if err != nil {
		return x, err
	}
	sc, ok := layout.ParseScalarKind(sn)
	if !ok {
		return x, fmtErr(r.line, "unknown scalar %q", sn)
	}
	x.Scalar = sc
	if x.DefaultBits, err = numAttr(r, "default"); err != nil {
		return x, err
	}
	for _, c := range kids {
		if c.kw != "slot" || c.depth != r.depth+1 {
			continue
		}
		tn, err := strAttr(&c, "target")
		if err != nil {
			return x, err
		}
		t, ok := targetFromFormat(tn)
		if !ok {
			return x, fmtErr(c.line, "unknown target %q", tn)
		}
		idx, err := numAttr(&c, "index")
		if err != nil {
			return x, err
		}
		nm, _ := c.get("name")
		x.Slots = append(x.Slots, SpecSlot{Target: t, Index: idx, Name: nm})
	}
	return x, nil
}

// maxFormatTypeDepth bounds the nesting of type records a document may hold.
const maxFormatTypeDepth = 64

// parseLayout reads the type child of a layout record; rest starts after the layout record.
func parseLayout(rest []fmtRec, depth int) (*ReflectedType, error) {
	for i, c := range rest {
		if c.depth <= depth {
			break
		}
		if c.kw == "type" && c.depth == depth+1 {
			t, _, err := parseType(rest, i, 0)
			return t, err
		}
	}
	return nil, nil
}

// parseType parses the type record at recs[i] and its children; it returns the index after them.
func parseType(recs []fmtRec, i, level int) (*ReflectedType, int, error) {
	r := &recs[i]
	if level > maxFormatTypeDepth {
		return nil, 0, fmtErr(r.line, "type nesting deeper than %d", maxFormatTypeDepth)
	}
	t := &ReflectedType{}
	ks, err := strAttr(r, "kind")
	if err != nil {
		return nil, 0, err
	}
	found := false
	for n, name := range typeKindNames {
		if name == ks {
			t.Kind, found = TypeKind(n), true
		}
	}
	if !found {
		return nil, 0, fmtErr(r.line, "unknown type kind %q", ks)
	}
	if sn, ok := r.get("scalar"); ok {
		sc, ok := layout.ParseScalarKind(sn)
		if !ok {
			return nil, 0, fmtErr(r.line, "unknown scalar %q", sn)
		}
		t.Scalar = sc
	}
	t.Name, _ = r.get("name")
	for _, f := range []struct {
		k string
		p *uint32
	}{{"rows", &t.Rows}, {"cols", &t.Cols}, {"size", &t.Size}, {"align", &t.Alignment}, {"length", &t.ArrayLength},
		{"stride", &t.ArrayStride}, {"mstride", &t.MatrixStride}, {"ebytes", &t.ElementBytes}} {
		if _, ok := r.get(f.k); ok {
			if *f.p, err = numAttr(r, f.k); err != nil {
				return nil, 0, err
			}
		}
	}
	if t.Kind == TypeVector {
		t.Components, t.Rows = t.Rows, 0 // the text form calls a vector's component count rows
	}
	if pk, _ := r.get("packing"); pk == "RowMajor" {
		t.Packing = layout.RowMajor
	}
	j := i + 1
	for j < len(recs) && recs[j].depth > r.depth {
		c := &recs[j]
		if c.depth != r.depth+1 {
			j++
			continue
		}
		switch c.kw {
		case "element":
			k := j + 1
			if k < len(recs) && recs[k].kw == "type" && recs[k].depth == c.depth+1 {
				et, nj, err := parseType(recs, k, level+1)
				if err != nil {
					return nil, 0, err
				}
				t.Element = et
				j = nj
				continue
			}
		case "member":
			name, err := strAttr(c, "name")
			if err != nil {
				return nil, 0, err
			}
			off, err := numAttr(c, "offset")
			if err != nil {
				return nil, 0, err
			}
			m := ReflectedMember{Name: name, Offset: off}
			k := j + 1
			if k < len(recs) && recs[k].kw == "type" && recs[k].depth == c.depth+1 {
				mt, nj, err := parseType(recs, k, level+1)
				if err != nil {
					return nil, 0, err
				}
				m.Type = mt
				j = nj
			} else {
				return nil, 0, fmtErr(c.line, "member %q has no type", name)
			}
			t.Members = append(t.Members, m)
			continue
		}
		j++
	}
	return t, j, nil
}

func enumIndex(names []string, s string) (int, bool) {
	for i, n := range names {
		if n == s {
			return i, true
		}
	}
	return 0, false
}

func parseVariable(c *fmtRec) (StageVariable, error) {
	var v StageVariable
	var err error
	if v.Name, err = strAttr(c, "name"); err != nil {
		return v, err
	}
	v.Semantic, _ = c.get("semantic")
	if _, ok := c.get("index"); ok {
		if v.SemanticIndex, err = numAttr(c, "index"); err != nil {
			return v, err
		}
	}
	v.Location = -1
	if l, ok := c.get("location"); ok && l != "-" {
		n, err := strconv.ParseUint(l, 10, 31)
		if err != nil {
			return v, fmtErr(c.line, "location=%q is not an unsigned number", l)
		}
		v.Location = int(n)
	}
	if b, ok := c.get("builtin"); ok {
		i, ok := enumIndex(builtInNames[:], b)
		if !ok {
			return v, fmtErr(c.line, "unknown built-in %q", b)
		}
		v.BuiltIn = BuiltIn(i)
	}
	if sn, ok := c.get("scalar"); ok {
		sc, ok := layout.ParseScalarKind(sn)
		if !ok {
			return v, fmtErr(c.line, "unknown scalar %q", sn)
		}
		v.Scalar = sc
	}
	if _, ok := c.get("components"); ok {
		if v.Components, err = numAttr(c, "components"); err != nil {
			return v, err
		}
	}
	if f, ok := c.get("format"); ok && f != "None" && f != "" {
		v.Format = shader.VertexFormat(asciiLowerFirst(f))
	}
	if _, ok := c.get("offset"); ok {
		if v.Offset, err = numAttr(c, "offset"); err != nil {
			return v, err
		}
	}
	if in, ok := c.get("interp"); ok {
		i, ok := enumIndex(interpolationNames[:], in)
		if !ok {
			return v, fmtErr(c.line, "unknown interpolation %q", in)
		}
		v.Interpolation = Interpolation(i)
	}
	return v, nil
}

func parseEntry(r *fmtRec, kids []fmtRec) (EntryPoint, error) {
	var e EntryPoint
	var err error
	if e.Name, err = strAttr(r, "name"); err != nil {
		return e, err
	}
	st, err := strAttr(r, "stage")
	if err != nil {
		return e, err
	}
	switch st {
	case "Vertex":
		e.Stage = StageVertex
	case "Pixel":
		e.Stage = StagePixel
	case "Compute":
		e.Stage = StageCompute
	default:
		return e, fmtErr(r.line, "unknown stage %q", st)
	}
	if w, ok := r.get("workgroup"); ok {
		parts := strings.Split(w, ",")
		if len(parts) != 3 {
			return e, fmtErr(r.line, "workgroup=%q is not x,y,z", w)
		}
		for i, s := range parts {
			n, err := strconv.ParseUint(s, 10, 32)
			if err != nil {
				return e, fmtErr(r.line, "workgroup=%q is not x,y,z", w)
			}
			e.WorkgroupSize[i] = uint32(n)
		}
	}
	if _, ok := r.get("stride"); ok {
		if e.VertexStride, err = numAttr(r, "stride"); err != nil {
			return e, err
		}
	}
	for i := range kids {
		c := &kids[i]
		if c.depth != r.depth+1 {
			continue
		}
		switch c.kw {
		case "input", "output":
			v, err := parseVariable(c)
			if err != nil {
				return e, err
			}
			if c.kw == "input" {
				e.Inputs = append(e.Inputs, v)
			} else {
				e.Outputs = append(e.Outputs, v)
			}
		case "uses", "pushuse", "specuse":
			n, err := strAttr(c, "name")
			if err != nil {
				return e, err
			}
			switch c.kw {
			case "uses":
				e.UsedResources = append(e.UsedResources, n)
			case "pushuse":
				e.PushConstant = n
			default:
				e.UsedSpecConstants = append(e.UsedSpecConstants, n)
			}
		case "features", "subgroups", "heaps":
			b, err := numAttr(c, "bits")
			if err != nil {
				return e, err
			}
			switch c.kw {
			case "features":
				e.RequiredFeatures = Features(b)
			case "subgroups":
				e.SubgroupOperations = SubgroupOps(b)
			default:
				e.DescriptorHeaps = Heap(b)
			}
		}
	}
	return e, nil
}

// asciiUpperFirst and asciiLowerFirst change the case of an ASCII first letter only, so format names do not
// depend on locale or Unicode folding.
func asciiUpperFirst(s string) string {
	if s != "" && s[0] >= 'a' && s[0] <= 'z' {
		return string(s[0]-32) + s[1:]
	}
	return s
}

func asciiLowerFirst(s string) string {
	if s != "" && s[0] >= 'A' && s[0] <= 'Z' {
		return string(s[0]+32) + s[1:]
	}
	return s
}
