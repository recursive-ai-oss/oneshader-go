package gen

import (
	"fmt"
	"strings"

	"recursiveai.org/go/oneshader"
	"recursiveai.org/go/oneshader/diag"
)

// CodeBadAxes is the code of a malformed Axes list.
const CodeBadAxes diag.Code = "OSH0904"

// CodeTooManyVariants is the code of a variant matrix over the limit.
const CodeTooManyVariants diag.Code = "OSH0905"

// DefaultMaxVariants is the number of variants one shader may have unless the caller raises the limit.
const DefaultMaxVariants = 64

// ParseAxes reads the comma-separated list "ALPHA_TEST,LIGHTING=NONE|LAMBERT|PBR": a bare name is a flag, NAME=A|B|C a choice. Names
// and values are letters, digits and "_".
func ParseAxes(s string) ([]Axis, error) {
	var axes []Axis
	seen := map[string]bool{}
	for _, item := range strings.Split(s, ",") {
		item = strings.TrimSpace(item)
		if item == "" {
			continue
		}
		name, vals, isChoice := strings.Cut(item, "=")
		if !identOK(name) || seen[name] {
			return nil, errf(CodeBadAxes, "the axis %q is not a unique name of letters, digits and '_'; write axes as NAME for a flag or NAME=A|B|C for a choice", name)
		}
		seen[name] = true
		ax := Axis{Name: name}
		if isChoice {
			for _, v := range strings.Split(vals, "|") {
				if !identOK(v) {
					return nil, errf(CodeBadAxes, "the value %q of axis %s is not made of letters, digits and '_'; write choices as NAME=A|B|C", v, name)
				}
				ax.Choices = append(ax.Choices, v)
			}
		}
		axes = append(axes, ax)
	}
	if len(axes) == 0 {
		return nil, errf(CodeBadAxes, "the axes list is empty; write NAME for a flag or NAME=A|B|C for a choice, separated by ','")
	}
	return axes, nil
}

func identOK(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if !isIdent(s[i]) {
			return false
		}
	}
	return true
}

// pascalMacro turns an all-capitals macro name or value into PascalCase ("ALPHA_TEST" gives "AlphaTest"); a name
// with lower-case letters keeps its spelling.
func pascalMacro(s string) string {
	lower := false
	for i := 0; i < len(s); i++ {
		if s[i] >= 'a' && s[i] <= 'z' {
			lower = true
		}
	}
	if lower {
		return upperFirst(s)
	}
	var b strings.Builder
	for _, part := range strings.Split(s, "_") {
		for i := 0; i < len(part); i++ {
			c := part[i]
			if i > 0 && c >= 'A' && c <= 'Z' {
				c += 'a' - 'A'
			}
			b.WriteByte(c)
		}
	}
	out := b.String()
	if out == "" {
		return "X"
	}
	return out
}

// AxisCombination is one variant of an axis matrix.
type AxisCombination struct {
	// Name is the variant name built from the chosen values.
	Name string
	// Defines is the macros this combination defines.
	Defines []string
	// Values is the chosen value of each axis, in axis order.
	Values []string
}

// Expand returns the cartesian product of the axes, the first axis changing slowest. It fails with
// CodeTooManyVariants over max (DefaultMaxVariants when max is 0).
func Expand(axes []Axis, max int) ([]AxisCombination, error) {
	if max <= 0 {
		max = DefaultMaxVariants
	}
	total := 1
	for _, a := range axes {
		n := 2
		if len(a.Choices) > 0 {
			n = len(a.Choices)
		}
		total *= n
		if total > 1<<20 {
			break
		}
	}
	if total > max {
		return nil, errf(CodeTooManyVariants, "the axes make %d variants, over the limit of %d; remove an axis or raise the limit (MaxVariants)", total, max)
	}
	out := make([]AxisCombination, 0, total)
	idx := make([]int, len(axes))
	for k := 0; k < total; k++ {
		var c AxisCombination
		var names []string
		for i, a := range axes {
			v := idx[i]
			if len(a.Choices) == 0 {
				on := v == 1
				word := "Off"
				val := "0"
				if on {
					word, val = "On", "1"
					c.Defines = append(c.Defines, a.Name)
				}
				names = append(names, pascalMacro(a.Name)+word)
				c.Values = append(c.Values, val)
			} else {
				ch := a.Choices[v]
				c.Defines = append(c.Defines, a.Name+"="+ch, a.Name+"_"+ch)
				names = append(names, pascalMacro(a.Name)+pascalMacro(ch))
				c.Values = append(c.Values, ch)
			}
		}
		c.Name = strings.Join(names, "_")
		out = append(out, c)
		for i := len(axes) - 1; i >= 0; i-- {
			n := 2
			if len(axes[i].Choices) > 0 {
				n = len(axes[i].Choices)
			}
			idx[i]++
			if idx[i] < n {
				break
			}
			idx[i] = 0
		}
	}
	return out, nil
}

func (g *generator) emitVariants() error {
	v := g.o.Variants
	cls := g.class
	src := g.units[0].res.Reflection.SourceName
	axisType := func(a Axis) string { return cls + pascalMacro(a.Name) + "Value" }
	for _, a := range v.Axes {
		if len(a.Choices) == 0 {
			continue
		}
		tn, err := g.ident(pascalMacro(a.Name)+"Value", "the axis "+a.Name)
		if err != nil {
			return err
		}
		g.w("// %s is the value of the %s axis.\ntype %s uint8\n\nconst (\n", tn, a.Name, tn)
		for i, c := range a.Choices {
			cn, err := g.ident(pascalMacro(a.Name)+pascalMacro(c), "the choice "+a.Name+"="+c)
			if err != nil {
				return err
			}
			if i == 0 {
				g.w("\t%s %s = iota\n", cn, tn)
			} else {
				g.w("\t%s\n", cn)
			}
		}
		g.w(")\n\n")
	}
	keyT, vt := cls+"Key", cls+"Variant"
	if len(v.Axes) > 0 {
		if _, err := g.ident("Key", "the variant key"); err != nil {
			return err
		}
		g.w("// %s picks a variant by the value of each axis.\ntype %s struct {\n", keyT, keyT)
		for _, a := range v.Axes {
			t := "bool"
			if len(a.Choices) > 0 {
				t = axisType(a)
			}
			g.w("\t%s %s\n", pascalMacro(a.Name), t)
		}
		g.w("}\n\n")
	}
	if _, err := g.ident("Variant", "the variant type"); err != nil {
		return err
	}
	g.w("// %s is one compile of the shader under one set of macros.\ntype %s struct {\n\tIndex int\n\tName string\n\tDefines []string\n", vt, vt)
	if len(v.Axes) > 0 {
		g.w("\tKey %s\n", keyT)
	}
	g.w("\tResources []shader.Resource\n\tPushConstants []shader.PushBlock\n\tEntries []*shader.Entry\n\t// ReflectionJSON is the variant's reflection document; read it with oneshader.ParseReflection.\n\tReflectionJSON []byte\n}\n\n")
	g.w("// Entry returns the variant's entry point with the HLSL name, or nil.\nfunc (v *%s) Entry(name string) *shader.Entry {\n\tfor _, e := range v.Entries {\n\t\tif e.Name == name {\n\t\t\treturn e\n\t\t}\n\t}\n\treturn nil\n}\n\n", vt)
	vn, err := g.ident("Variants", "the variant table")
	if err != nil {
		return err
	}
	g.w("// %s lists every variant of %s; variant i of the cartesian product (first axis slowest) is at index i.\nvar %s = []*%s{\n", vn, src, vn, vt)
	for i, u := range g.units {
		r := u.res.Reflection
		g.w("\t{\n\t\tIndex: %d,\n\t\tName: %q,\n", i, u.name)
		if len(u.v.Defines) > 0 {
			var ds []string
			for _, d := range u.v.Defines {
				ds = append(ds, fmt.Sprintf("%q", d))
			}
			g.w("\t\tDefines: []string{%s},\n", strings.Join(ds, ", "))
		}
		if len(v.Axes) > 0 && len(u.v.Values) == len(v.Axes) {
			g.w("\t\tKey: %s{", keyT)
			for k, a := range v.Axes {
				if k > 0 {
					g.w(", ")
				}
				if len(a.Choices) == 0 {
					g.w("%s: %v", pascalMacro(a.Name), u.v.Values[k] == "1")
				} else {
					g.w("%s: %s%s%s", pascalMacro(a.Name), cls, pascalMacro(a.Name), pascalMacro(u.v.Values[k]))
				}
			}
			g.w("},\n")
		}
		if len(r.Resources) > 0 {
			g.w("\t\tResources: []shader.Resource{\n\t\t\t%s,\n\t\t},\n", strings.ReplaceAll(resourcesLit(r), "\n\t", "\n\t\t\t"))
		}
		if len(r.PushConstants) > 0 {
			g.w("\t\tPushConstants: []shader.PushBlock{\n")
			for k := range r.PushConstants {
				g.w("\t\t\t%s,\n", pushLit(&r.PushConstants[k]))
			}
			g.w("\t\t},\n")
		}
		g.w("\t\tEntries: []*shader.Entry{\n")
		for k := range r.EntryPoints {
			g.w("\t\t\t%s,\n", g.entryLit(u, &r.EntryPoints[k]))
		}
		g.w("\t\t},\n\t\tReflectionJSON: %s,\n\t},\n", g.embedData(g.stem+"_"+fileStem(u.name)+"_reflection.json", reflectionDoc(r)))
	}
	g.w("}\n\n")
	byName, err := g.ident("VariantByName", "the variant lookup")
	if err != nil {
		return err
	}
	g.w("// %s returns the variant with the name, or nil.\nfunc %s(name string) *%s {\n\tfor _, v := range %s {\n\t\tif v.Name == name {\n\t\t\treturn v\n\t\t}\n\t}\n\treturn nil\n}\n\n", byName, byName, vt, vn)
	if len(v.Axes) > 0 {
		lk, err := g.ident("Lookup", "the variant lookup")
		if err != nil {
			return err
		}
		g.w("// %s returns the variant for the key, and false when a choice is out of range.\nfunc %s(k %s) (*%s, bool) {\n\tidx := 0\n", lk, lk, keyT, vt)
		for _, a := range v.Axes {
			n := 2
			if len(a.Choices) > 0 {
				n = len(a.Choices)
			}
			if len(a.Choices) == 0 {
				g.w("\tidx *= 2\n\tif k.%s {\n\t\tidx++\n\t}\n", pascalMacro(a.Name))
			} else {
				g.w("\tif int(k.%s) >= %d {\n\t\treturn nil, false\n\t}\n\tidx = idx*%d + int(k.%s)\n", pascalMacro(a.Name), n, n, pascalMacro(a.Name))
			}
		}
		g.w("\treturn %s[idx], true\n}\n\n", vn)
	}
	return nil
}

var _ = oneshader.TargetSPIRV

// reflectionDoc is the reflection JSON document with its final newline, the bytes every consumer embeds or writes.
func reflectionDoc(r *oneshader.Reflection) []byte {
	return append(r.AppendJSON(nil), 0x0a)
}
