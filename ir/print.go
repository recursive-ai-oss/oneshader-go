package ir

import (
	"fmt"
	"io"
	"strconv"
	"strings"
)

// Print returns the stable text form of m. Values are numbered in print order per function (%0, %1;
// parameters are %a0) and blocks by position (bb0), so the text does not depend on object identity or on
// names; names appear only in ';' comments, which Parse keeps as names. Parse(Print(m)) prints
// the same text. Print never panics on a malformed module; operands it cannot name print as %?.
func Print(m *Module) string {
	var sb strings.Builder
	_ = Fprint(&sb, m)
	return sb.String()
}

// Fprint writes the text form of m to w.
func Fprint(w io.Writer, m *Module) error {
	p := &printer{names: map[*Type]string{}, used: map[string]bool{}}
	var body strings.Builder
	if m != nil {
		p.module(&body, m)
	}
	if _, err := io.WriteString(w, "; oneshader ir 1\n"); err != nil {
		return err
	}
	if _, err := io.WriteString(w, p.structs.String()); err != nil {
		return err
	}
	_, err := io.WriteString(w, body.String())
	return err
}

type printer struct {
	names   map[*Type]string
	used    map[string]bool
	structs strings.Builder
}

func identOK(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c == '_' || c == '$' || c == '.' || c >= '0' && c <= '9') {
			return false
		}
	}
	return true
}

func quoteName(s string) string {
	if identOK(s) {
		return s
	}
	return strconv.Quote(s)
}

// typeStr prints t, registering struct definitions as they are met (members first).
func (p *printer) typeStr(t *Type) string {
	if t == nil {
		return "<nil>"
	}
	var sb strings.Builder
	t.write(&sb, p.structName)
	return sb.String()
}

func (p *printer) structName(t *Type) string {
	mark := ""
	if t.Layout {
		mark = "#" // laid-out and plain structs of one name are different types
	}
	if n, ok := p.names[t]; ok {
		return "@" + quoteName(n) + mark
	}
	base := t.Name
	if base == "" {
		base = "anon"
	}
	name := base
	for i := 1; p.used[name+mark]; i++ {
		name = base + "." + strconv.Itoa(i)
	}
	p.used[name+mark] = true
	p.names[t] = name
	// members first so that definitions come in dependency order
	var fields []string
	for _, f := range t.Fields {
		s := f.Name + ": "
		if !identOK(f.Name) {
			s = strconv.Quote(f.Name) + ": "
		}
		s += p.typeStr(f.Type)
		if t.Layout {
			s += " @" + strconv.Itoa(f.Offset)
			if f.RowMajor {
				s += " rowmajor"
			}
			if f.Relaxed {
				s += " relaxed"
			}
			if f.MatrixStride != 0 {
				s += " mstride=" + strconv.Itoa(f.MatrixStride)
			}
		}
		fields = append(fields, s)
	}
	head := "struct @" + quoteName(name) + mark
	if t.Layout {
		head += " layout size=" + strconv.Itoa(t.Size)
	}
	p.structs.WriteString(head + " { " + strings.Join(fields, ", ") + " }\n")
	return "@" + quoteName(name) + mark
}

func (p *printer) constStr(c *Const) string {
	if c == nil || c.Ty == nil {
		return "<nil>"
	}
	t := p.typeStr(c.Ty)
	switch c.Kind {
	case ConstNull:
		return "null:" + t
	case ConstUndef:
		return "undef:" + t
	case ConstComposite:
		parts := make([]string, len(c.Elems))
		for i, e := range c.Elems {
			parts[i] = p.constStr(e)
		}
		return "{" + strings.Join(parts, ", ") + "}:" + t
	}
	switch c.Ty.Kind {
	case KBool:
		if c.Bits != 0 {
			return "true:bool"
		}
		return "false:bool"
	case KInt:
		if c.Ty.Signed {
			shift := uint(64 - c.Ty.Width)
			return strconv.FormatInt(int64(c.Bits<<shift)>>shift, 10) + ":" + t
		}
		return strconv.FormatUint(c.Bits, 10) + ":" + t
	case KFloat:
		return fmt.Sprintf("0x%0*x:%s", c.Ty.Width/4, c.Bits, t)
	}
	return fmt.Sprintf("0x%x:%s", c.Bits, t)
}

func (p *printer) module(w *strings.Builder, m *Module) {
	for _, s := range m.Specs {
		if s == nil {
			continue
		}
		fmt.Fprintf(w, "spec %d @%s : %s = %#x\n", s.ID, quoteName(s.Name), p.typeStr(s.Ty), s.Default)
	}
	gname := map[*Global]string{}
	for _, g := range m.Globals {
		if g == nil {
			continue
		}
		gname[g] = g.Name
		fmt.Fprintf(w, "var @%s %s %s", quoteName(g.Name), g.Space, p.typeStr(g.Pointee))
		if g.Set >= 0 {
			fmt.Fprintf(w, " set=%d", g.Set)
		}
		if g.Binding >= 0 {
			fmt.Fprintf(w, " binding=%d", g.Binding)
		}
		if g.Location >= 0 {
			fmt.Fprintf(w, " location=%d", g.Location)
		}
		if g.Component != 0 {
			fmt.Fprintf(w, " component=%d", g.Component)
		}
		if g.BuiltIn != BuiltInNone {
			fmt.Fprintf(w, " builtin=%s", g.BuiltIn)
		}
		for _, f := range []struct {
			on   bool
			name string
		}{{g.Flat, "flat"}, {g.NoPerspective, "noperspective"}, {g.Centroid, "centroid"}, {g.Sample, "sample"}, {g.Invariant, "invariant"},
			{g.NonWritable, "nonwritable"}, {g.NonReadable, "nonreadable"}, {g.Counter, "counter"}} {
			if f.on {
				w.WriteString(" " + f.name)
			}
		}
		if g.ImageFormat != "" {
			fmt.Fprintf(w, " format=%s", g.ImageFormat)
		}
		if g.Semantic != "" {
			fmt.Fprintf(w, " sem=%s semi=%d", g.Semantic, g.SemanticIndex)
		}
		if g.TexelComponents != 0 {
			fmt.Fprintf(w, " comps=%d", g.TexelComponents)
		}
		if g.Init != nil {
			w.WriteString(" = " + p.constStr(g.Init))
		}
		w.WriteString("\n")
	}
	for _, f := range m.Funcs {
		if f != nil {
			p.function(w, m, f)
		}
	}
	for _, e := range m.Entries {
		if e == nil || e.Func == nil {
			continue
		}
		fmt.Fprintf(w, "entry %s @%s = @%s", e.Stage, quoteName(e.Name), quoteName(e.Func.Name))
		if e.Stage == StageCompute {
			fmt.Fprintf(w, " size=%d,%d,%d", e.WorkgroupSize[0], e.WorkgroupSize[1], e.WorkgroupSize[2])
		}
		if e.EarlyFragmentTests {
			w.WriteString(" early")
		}
		if e.Depth != DepthAny {
			fmt.Fprintf(w, " depth=%s", e.Depth)
		}
		if e.FullSubgroups {
			w.WriteString(" fullsubgroups")
		}
		w.WriteString("\n")
	}
}

func (p *printer) function(w *strings.Builder, m *Module, f *Func) {
	ret := "<nil>"
	if f.Ret != nil {
		ret = p.typeStr(f.Ret)
	}
	params := make([]string, len(f.Params))
	for i, pa := range f.Params {
		if pa == nil {
			params[i] = fmt.Sprintf("%%a%d: <nil>", i)
			continue
		}
		params[i] = fmt.Sprintf("%%a%d: %s", i, p.typeStr(pa.Ty))
	}
	fmt.Fprintf(w, "func @%s(%s) -> %s {\n", quoteName(f.Name), strings.Join(params, ", "), ret)
	num := map[*Inst]int{}
	n := 0
	bidx := map[*Block]int{}
	for bi, b := range f.Blocks {
		if b == nil {
			continue
		}
		bidx[b] = bi
		for _, in := range b.Insts {
			if in != nil && in.HasValue() {
				num[in] = n
				n++
			}
		}
	}
	bname := func(b *Block) string {
		if i, ok := bidx[b]; ok {
			return "bb" + strconv.Itoa(i)
		}
		return "bb?"
	}
	operand := func(v Value) string {
		switch x := v.(type) {
		case *Const:
			return p.constStr(x)
		case *SpecConst:
			if x == nil {
				return "%?"
			}
			return "spec(" + strconv.FormatUint(uint64(x.ID), 10) + ")"
		case *Param:
			if x == nil {
				return "%?"
			}
			return "%a" + strconv.Itoa(x.Index)
		case *Global:
			if x == nil {
				return "%?"
			}
			return "@" + quoteName(x.Name)
		case *Inst:
			if i, ok := num[x]; ok && x != nil {
				return "%" + strconv.Itoa(i)
			}
		}
		return "%?"
	}
	for bi, b := range f.Blocks {
		if b == nil {
			continue
		}
		fmt.Fprintf(w, "bb%d:", bi)
		switch b.Structure {
		case StructSelection:
			w.WriteString(" select merge=" + bname(b.Merge))
		case StructLoop:
			w.WriteString(" loop merge=" + bname(b.Merge) + " continue=" + bname(b.Continue))
		}
		if b.Hint != HintNone {
			w.WriteString(" hint=" + b.Hint.String())
		}
		if b.Name != "" {
			w.WriteString(" ; " + oneLine(b.Name))
		}
		w.WriteString("\n")
		for _, in := range b.Insts {
			if in == nil {
				continue
			}
			w.WriteString("  ")
			if in.HasValue() {
				fmt.Fprintf(w, "%%%d = ", num[in])
			}
			w.WriteString(in.Op.String())
			switch in.Op {
			case OpIntrinsic:
				w.WriteString(" " + Intrinsic(in.Kind).String())
			case OpDerivative:
				w.WriteString(" " + Deriv(in.Kind).String())
			case OpAtomic:
				w.WriteString(" " + AtomicKind(in.Kind).String())
			case OpWave:
				w.WriteString(" " + WaveKind(in.Kind).String())
			}
			if len(in.Imm) > 0 {
				parts := make([]string, len(in.Imm))
				for i, x := range in.Imm {
					parts[i] = strconv.FormatInt(x, 10)
				}
				w.WriteString(" [" + strings.Join(parts, ",") + "]")
			}
			sep := " "
			if in.Op == OpCall {
				if in.Callee != nil {
					w.WriteString(" @" + quoteName(in.Callee.Name))
				} else {
					w.WriteString(" @?")
				}
			}
			if in.Op == OpPhi {
				for i, a := range in.Args {
					tb := "bb?"
					if i < len(in.Targets) {
						tb = bname(in.Targets[i])
					}
					w.WriteString(sep + tb + ": " + operand(a))
					sep = ", "
				}
			} else {
				for _, a := range in.Args {
					w.WriteString(sep + operand(a))
					sep = ", "
				}
				if len(in.Targets) > 0 {
					w.WriteString(" ->")
					sep = " "
					for _, t := range in.Targets {
						w.WriteString(sep + bname(t))
						sep = ", "
					}
				}
			}
			if in.HasValue() || in.Op == OpCall {
				w.WriteString(" : " + p.typeStr(in.Ty))
				if in.Precise {
					w.WriteString(" precise")
				}
				if in.NonUniform {
					w.WriteString(" nonuniform")
				}
				if in.Relaxed {
					w.WriteString(" relaxed")
				}
			}
			if in.Name != "" {
				w.WriteString(" ; " + oneLine(in.Name))
			}
			w.WriteString("\n")
		}
	}
	w.WriteString("}\n")
}

func oneLine(s string) string {
	return strings.Map(func(r rune) rune {
		if r == '\n' || r == '\r' {
			return ' '
		}
		return r
	}, s)
}
