package ir

import (
	"fmt"
	"strconv"
	"strings"
)

// MaxParseBytes bounds the text Parse accepts.
const MaxParseBytes = 1 << 26

// ParseError is a syntax or reference error in IR text.
type ParseError struct {
	Line int
	Msg  string
}

// Error implements error: it describes what went wrong.
func (e *ParseError) Error() string { return fmt.Sprintf("ir: line %d: %s", e.Line, e.Msg) }

// Parse reads the text form written by Print. It checks syntax and references (names, blocks, types)
// but not typing or structure: call Verify on the result. It never panics and accepts at most
// MaxParseBytes of input; types and constants nest at most MaxTypeDepth deep.
func Parse(src []byte) (*Module, error) {
	if len(src) > MaxParseBytes {
		return nil, &ParseError{1, "input too large"}
	}
	p := &parser{m: NewModule(), structs: map[string]*Type{}, globals: map[string]*Global{}, funcs: map[string]*Func{}, specs: map[uint32]*SpecConst{}}
	text := string(src)
	var lines []pline
	for i, l := range strings.Split(text, "\n") {
		code := stripComment(l)
		if strings.TrimSpace(code) == "" {
			continue
		}
		lines = append(lines, pline{no: i + 1, full: strings.TrimRight(l, "\r"), code: strings.TrimSpace(code)})
	}
	if err := p.run(lines); err != nil {
		return nil, err
	}
	return p.m, nil
}

type pline struct {
	no   int
	full string
	code string
}

// stripComment removes a trailing ';' comment, ignoring ';' inside double quotes.
func stripComment(l string) string {
	q := false
	for i := 0; i < len(l); i++ {
		switch l[i] {
		case '\\':
			if q {
				i++
			}
		case '"':
			q = !q
		case ';':
			if !q {
				return l[:i]
			}
		}
	}
	return l
}

func commentOf(l string) string {
	q := false
	for i := 0; i < len(l); i++ {
		switch l[i] {
		case '\\':
			if q {
				i++
			}
		case '"':
			q = !q
		case ';':
			if !q {
				return strings.TrimSpace(l[i+1:])
			}
		}
	}
	return ""
}

type parser struct {
	m       *Module
	structs map[string]*Type
	globals map[string]*Global
	funcs   map[string]*Func
	specs   map[uint32]*SpecConst
}

// sc scans one line.
type sc struct {
	s    string
	i    int
	line int
}

func (s *sc) fail(f string, a ...any) error { return &ParseError{s.line, fmt.Sprintf(f, a...)} }
func (s *sc) ws() {
	for s.i < len(s.s) && (s.s[s.i] == ' ' || s.s[s.i] == '\t') {
		s.i++
	}
}
func (s *sc) eof() bool { s.ws(); return s.i >= len(s.s) }
func (s *sc) peek() byte {
	s.ws()
	if s.i < len(s.s) {
		return s.s[s.i]
	}
	return 0
}
func (s *sc) try(c byte) bool {
	if s.peek() == c {
		s.i++
		return true
	}
	return false
}
func (s *sc) tryStr(w string) bool {
	s.ws()
	if strings.HasPrefix(s.s[s.i:], w) {
		s.i += len(w)
		return true
	}
	return false
}
func (s *sc) expect(c byte) error {
	if !s.try(c) {
		return s.fail("expected %q at %q", c, s.rest())
	}
	return nil
}
func (s *sc) rest() string {
	s.ws()
	r := s.s[s.i:]
	if len(r) > 24 {
		r = r[:24]
	}
	return r
}

func isWord(c byte) bool {
	return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '_' || c == '.' || c == '$'
}

func (s *sc) word() (string, error) {
	s.ws()
	st := s.i
	for s.i < len(s.s) && isWord(s.s[s.i]) {
		s.i++
	}
	if st == s.i {
		return "", s.fail("expected a word at %q", s.rest())
	}
	return s.s[st:s.i], nil
}

// name reads an identifier or a quoted name (after the '@' or other sigil is consumed).
func (s *sc) name() (string, error) {
	if s.peek() == '"' {
		st := s.i
		s.i++
		for s.i < len(s.s) && s.s[s.i] != '"' {
			if s.s[s.i] == '\\' {
				s.i++
			}
			s.i++
		}
		if s.i >= len(s.s) {
			return "", s.fail("unterminated name")
		}
		s.i++
		u, err := strconv.Unquote(s.s[st:s.i])
		if err != nil {
			return "", s.fail("bad quoted name")
		}
		return u, nil
	}
	return s.word()
}

func (s *sc) intVal() (int, error) {
	w := s.peek()
	st := s.i
	if w == '-' {
		s.i++
	}
	for s.i < len(s.s) && s.s[s.i] >= '0' && s.s[s.i] <= '9' {
		s.i++
	}
	v, err := strconv.Atoi(s.s[st:s.i])
	if err != nil {
		return 0, s.fail("expected an integer at %q", s.s[st:min(len(s.s), st+12)])
	}
	return v, nil
}

func (p *parser) parseType(s *sc, depth int) (*Type, error) {
	if depth > MaxTypeDepth {
		return nil, s.fail("type nests too deeply")
	}
	ts := p.m.Types
	if s.peek() == '@' {
		s.i++
		n, err := s.name()
		if err != nil {
			return nil, err
		}
		if s.i < len(s.s) && s.s[s.i] == '#' {
			s.i++
			n += "#"
		}
		t, ok := p.structs[n]
		if !ok {
			return nil, s.fail("unknown struct @%s", n)
		}
		return t, nil
	}
	w, err := s.word()
	if err != nil {
		return nil, err
	}
	scalars := map[string]*Type{"void": ts.Void, "bool": ts.Bool, "i8": ts.I8, "i16": ts.I16, "i32": ts.I32, "i64": ts.I64, "u8": ts.U8,
		"u16": ts.U16, "u32": ts.U32, "u64": ts.U64, "f16": ts.F16, "bf16": ts.BF16, "f32": ts.F32, "f64": ts.F64}
	if t, ok := scalars[w]; ok {
		return t, nil
	}
	switch w {
	case "sampler":
		return ts.Sampler(false), nil
	case "sampler_cmp":
		return ts.Sampler(true), nil
	}
	if err := s.expect('('); err != nil {
		return nil, err
	}
	var t *Type
	switch w {
	case "vec", "mat", "array", "coop", "ptr", "image":
	default:
		return nil, s.fail("unknown type %q", w)
	}
	if w == "ptr" {
		sp, err := s.word()
		if err != nil {
			return nil, err
		}
		i, ok := lookupName(spaceNames[:], sp)
		if !ok {
			return nil, s.fail("unknown address space %q", sp)
		}
		if err := s.expect(','); err != nil {
			return nil, err
		}
		el, err := p.parseType(s, depth+1)
		if err != nil {
			return nil, err
		}
		t = ts.Pointer(Space(i), el)
	} else {
		el, err := p.parseType(s, depth+1)
		if err != nil {
			return nil, err
		}
		switch w {
		case "vec":
			if err := s.expect(','); err != nil {
				return nil, err
			}
			n, err := s.intVal()
			if err != nil {
				return nil, err
			}
			t = ts.Vector(el, n)
		case "mat", "coop":
			var dims [2]int
			for i := range dims {
				if err := s.expect(','); err != nil {
					return nil, err
				}
				if dims[i], err = s.intVal(); err != nil {
					return nil, err
				}
			}
			if w == "mat" {
				t = ts.Matrix(el, dims[0], dims[1])
			} else {
				if err := s.expect(','); err != nil {
					return nil, err
				}
				u, err := s.word()
				if err != nil {
					return nil, err
				}
				ui, ok := lookupName(coopNames[:], u)
				if !ok {
					return nil, s.fail("unknown cooperative matrix use %q", u)
				}
				t = ts.Coop(el, dims[0], dims[1], CoopUse(ui))
			}
		case "array":
			if err := s.expect(','); err != nil {
				return nil, err
			}
			n, err := s.intVal()
			if err != nil {
				return nil, err
			}
			stride := 0
			if s.try(',') {
				if !s.tryStr("stride=") {
					return nil, s.fail("expected stride=")
				}
				if stride, err = s.intVal(); err != nil {
					return nil, err
				}
			}
			t = ts.Array(el, n, stride)
		case "image":
			d := ImageDesc{Sampled: el}
			if err := s.expect(','); err != nil {
				return nil, err
			}
			dn, err := s.word()
			if err != nil {
				return nil, err
			}
			di, ok := lookupName(dimNames[:], dn)
			if !ok {
				return nil, s.fail("unknown image dimension %q", dn)
			}
			d.Dim = Dim(di)
			for s.try(',') {
				f, err := s.word()
				if err != nil {
					return nil, err
				}
				switch f {
				case "depth":
					d.Depth = true
				case "array":
					d.Arrayed = true
				case "ms":
					d.MS = true
				case "storage":
					d.Storage = true
				case "format":
					if err := s.expect('='); err != nil {
						return nil, err
					}
					if d.Format, err = s.word(); err != nil {
						return nil, err
					}
				default:
					return nil, s.fail("unknown image flag %q", f)
				}
			}
			t = ts.Image(d)
		}
	}
	if err := s.expect(')'); err != nil {
		return nil, err
	}
	if t == nil || t.bad() {
		return nil, s.fail("invalid type %s(...)", w)
	}
	return t, nil
}

func (p *parser) parseConst(s *sc, depth int) (*Const, error) {
	if depth > MaxTypeDepth+1 {
		return nil, s.fail("constant nests too deeply")
	}
	if s.try('{') {
		var elems []*Const
		if !s.try('}') {
			for {
				e, err := p.parseConst(s, depth+1)
				if err != nil {
					return nil, err
				}
				elems = append(elems, e)
				if s.try('}') {
					break
				}
				if err := s.expect(','); err != nil {
					return nil, err
				}
			}
		}
		if err := s.expect(':'); err != nil {
			return nil, err
		}
		t, err := p.parseType(s, 0)
		if err != nil {
			return nil, err
		}
		return &Const{Ty: t, Kind: ConstComposite, Elems: elems}, nil
	}
	s.ws()
	st := s.i
	for s.i < len(s.s) && (isWord(s.s[s.i]) || s.s[s.i] == '-' || s.s[s.i] == '+') {
		s.i++
	}
	lit := s.s[st:s.i]
	if lit == "" {
		return nil, s.fail("expected a constant at %q", s.rest())
	}
	if err := s.expect(':'); err != nil {
		return nil, err
	}
	t, err := p.parseType(s, 0)
	if err != nil {
		return nil, err
	}
	switch lit {
	case "null":
		return &Const{Ty: t, Kind: ConstNull}, nil
	case "undef":
		return &Const{Ty: t, Kind: ConstUndef}, nil
	case "true", "false":
		if t.Kind != KBool {
			return nil, s.fail("%s needs type bool", lit)
		}
		var b uint64
		if lit == "true" {
			b = 1
		}
		return &Const{Ty: t, Kind: ConstScalar, Bits: b}, nil
	}
	if !t.IsScalar() {
		return nil, s.fail("scalar literal %s of type %s", lit, t)
	}
	var bits uint64
	if strings.HasPrefix(lit, "-") {
		v, err := strconv.ParseInt(lit, 0, 64)
		if err != nil {
			return nil, s.fail("bad integer %q", lit)
		}
		bits = uint64(v)
	} else {
		v, err := strconv.ParseUint(lit, 0, 64)
		if err != nil {
			return nil, s.fail("bad number %q", lit)
		}
		bits = v
	}
	return &Const{Ty: t, Kind: ConstScalar, Bits: maskBits(t, bits)}, nil
}

func (p *parser) run(lines []pline) error {
	type body struct {
		f     *Func
		lines []pline
	}
	var bodies []body
	var entries []pline
	i := 0
	for i < len(lines) {
		l := lines[i]
		s := &sc{s: l.code, line: l.no}
		w, _ := s.word()
		switch w {
		case "struct":
			if err := p.structDef(s); err != nil {
				return err
			}
		case "spec":
			if err := p.specDef(s); err != nil {
				return err
			}
		case "var":
			if err := p.varDef(s); err != nil {
				return err
			}
		case "entry":
			entries = append(entries, l)
		case "func":
			f, err := p.funcHeader(s)
			if err != nil {
				return err
			}
			j := i + 1
			for j < len(lines) && lines[j].code != "}" {
				j++
			}
			if j >= len(lines) {
				return &ParseError{l.no, "function body is not closed with }"}
			}
			bodies = append(bodies, body{f, lines[i+1 : j]})
			i = j
		default:
			return &ParseError{l.no, fmt.Sprintf("unexpected %q", l.code)}
		}
		i++
	}
	for _, b := range bodies {
		if err := p.funcBody(b.f, b.lines); err != nil {
			return err
		}
	}
	for _, l := range entries {
		if err := p.entryDef(&sc{s: l.code, line: l.no}); err != nil {
			return err
		}
	}
	return nil
}

func (p *parser) structDef(s *sc) error {
	if err := s.expect('@'); err != nil {
		return err
	}
	name, err := s.name()
	if err != nil {
		return err
	}
	layout, size := false, 0
	key := name
	if s.i < len(s.s) && s.s[s.i] == '#' {
		s.i++
		key += "#"
	}
	if s.tryStr("layout") {
		layout = true
		if !s.tryStr("size=") {
			return s.fail("expected size=")
		}
		if size, err = s.intVal(); err != nil {
			return err
		}
	}
	if err := s.expect('{'); err != nil {
		return err
	}
	var ms []Member
	if !s.try('}') {
		for {
			var fn string
			if s.peek() == '"' {
				fn, err = s.name()
			} else {
				fn, err = s.word()
			}
			if err != nil {
				return err
			}
			if err := s.expect(':'); err != nil {
				return err
			}
			t, err := p.parseType(s, 0)
			if err != nil {
				return err
			}
			m := Member{Name: fn, Type: t, Offset: -1}
			if layout {
				if err := s.expect('@'); err != nil {
					return err
				}
				if m.Offset, err = s.intVal(); err != nil {
					return err
				}
				for {
					if s.tryStr("relaxed") {
						m.Relaxed = true
					} else if s.tryStr("rowmajor") {
						m.RowMajor = true
					} else if s.tryStr("mstride=") {
						if m.MatrixStride, err = s.intVal(); err != nil {
							return err
						}
					} else {
						break
					}
				}
			}
			ms = append(ms, m)
			if s.try('}') {
				break
			}
			if err := s.expect(','); err != nil {
				return err
			}
		}
	}
	if _, dup := p.structs[key]; dup {
		return s.fail("struct @%s defined twice", key)
	}
	t := p.m.Types.Struct(name, ms, layout, size)
	if t.bad() {
		return s.fail("invalid struct @%s", name)
	}
	p.structs[key] = t
	return s.endOfLine()
}

func (s *sc) endOfLine() error {
	if !s.eof() {
		return s.fail("unexpected %q", s.rest())
	}
	return nil
}

func (p *parser) specDef(s *sc) error {
	id, err := s.intVal()
	if err != nil {
		return err
	}
	if err := s.expect('@'); err != nil {
		return err
	}
	name, err := s.name()
	if err != nil {
		return err
	}
	if err := s.expect(':'); err != nil {
		return err
	}
	t, err := p.parseType(s, 0)
	if err != nil {
		return err
	}
	if err := s.expect('='); err != nil {
		return err
	}
	w, err := s.word()
	if err != nil {
		return err
	}
	bits, err := strconv.ParseUint(w, 0, 64)
	if err != nil || id < 0 || uint64(id) > 1<<32-1 {
		return s.fail("bad specialization constant")
	}
	if _, dup := p.specs[uint32(id)]; dup {
		return s.fail("specialization id %d repeats", id)
	}
	sp := p.m.AddSpec(uint32(id), name, t, bits)
	p.specs[sp.ID] = sp
	return s.endOfLine()
}

func (p *parser) varDef(s *sc) error {
	if err := s.expect('@'); err != nil {
		return err
	}
	name, err := s.name()
	if err != nil {
		return err
	}
	sp, err := s.word()
	if err != nil {
		return err
	}
	si, ok := lookupName(spaceNames[:], sp)
	if !ok {
		return s.fail("unknown address space %q", sp)
	}
	t, err := p.parseType(s, 0)
	if err != nil {
		return err
	}
	if _, dup := p.globals[name]; dup {
		return s.fail("global @%s defined twice", name)
	}
	g := p.m.AddGlobal(name, Space(si), t)
	if g.Ptr.bad() {
		return s.fail("invalid global type %s", t)
	}
	p.globals[name] = g
	for !s.eof() {
		if s.try('=') {
			c, err := p.parseConst(s, 0)
			if err != nil {
				return err
			}
			g.Init = c
			break
		}
		w, err := s.word()
		if err != nil {
			return err
		}
		switch w {
		case "set", "binding", "location", "component", "builtin", "format", "comps", "sem", "semi":
			if err := s.expect('='); err != nil {
				return err
			}
			switch w {
			case "builtin":
				b, err := s.word()
				if err != nil {
					return err
				}
				bi, ok := lookupName(builtInNames[1:], b)
				if !ok {
					return s.fail("unknown built-in %q", b)
				}
				g.BuiltIn = BuiltIn(bi + 1)
			case "format":
				if g.ImageFormat, err = s.word(); err != nil {
					return err
				}
			case "sem":
				if g.Semantic, err = s.word(); err != nil {
					return err
				}
			default:
				n, err := s.intVal()
				if err != nil {
					return err
				}
				switch w {
				case "set":
					g.Set = n
				case "binding":
					g.Binding = n
				case "location":
					g.Location = n
				case "component":
					g.Component = n
				case "semi":
					if n < 0 {
						return s.fail("semi must not be negative")
					}
					g.SemanticIndex = n
				case "comps":
					if n < 0 || n > 4 {
						return s.fail("comps must be 0 to 4")
					}
					g.TexelComponents = n
				}
			}
		case "flat":
			g.Flat = true
		case "noperspective":
			g.NoPerspective = true
		case "centroid":
			g.Centroid = true
		case "sample":
			g.Sample = true
		case "invariant":
			g.Invariant = true
		case "nonwritable":
			g.NonWritable = true
		case "nonreadable":
			g.NonReadable = true
		case "counter":
			g.Counter = true
		default:
			return s.fail("unknown global attribute %q", w)
		}
	}
	return nil
}

func (p *parser) funcHeader(s *sc) (*Func, error) {
	if err := s.expect('@'); err != nil {
		return nil, err
	}
	name, err := s.name()
	if err != nil {
		return nil, err
	}
	if err := s.expect('('); err != nil {
		return nil, err
	}
	var params []*Param
	if !s.try(')') {
		for {
			if !s.tryStr("%a") {
				return nil, s.fail("expected a parameter like %%a0")
			}
			n, err := s.intVal()
			if err != nil || n != len(params) {
				return nil, s.fail("parameters must be numbered %%a0, %%a1, ... in order")
			}
			if err := s.expect(':'); err != nil {
				return nil, err
			}
			t, err := p.parseType(s, 0)
			if err != nil {
				return nil, err
			}
			params = append(params, &Param{Ty: t})
			if s.try(')') {
				break
			}
			if err := s.expect(','); err != nil {
				return nil, err
			}
		}
	}
	if !s.tryStr("->") {
		return nil, s.fail("expected ->")
	}
	ret, err := p.parseType(s, 0)
	if err != nil {
		return nil, err
	}
	if err := s.expect('{'); err != nil {
		return nil, err
	}
	if _, dup := p.funcs[name]; dup {
		return nil, s.fail("function @%s defined twice", name)
	}
	f := p.m.AddFunc(name, ret, params...)
	p.funcs[name] = f
	return f, s.endOfLine()
}

func (p *parser) entryDef(s *sc) error {
	s.word() // "entry"
	st, err := s.word()
	if err != nil {
		return err
	}
	si, ok := lookupName(stageNames[:], st)
	if !ok {
		return s.fail("unknown stage %q", st)
	}
	if err := s.expect('@'); err != nil {
		return err
	}
	name, err := s.name()
	if err != nil {
		return err
	}
	if err := s.expect('='); err != nil {
		return err
	}
	if err := s.expect('@'); err != nil {
		return err
	}
	fn, err := s.name()
	if err != nil {
		return err
	}
	f := p.funcs[fn]
	if f == nil {
		return s.fail("entry point refers to unknown function @%s", fn)
	}
	e := p.m.AddEntry(name, Stage(si), f)
	for !s.eof() {
		w, err := s.word()
		if err != nil {
			return err
		}
		switch w {
		case "size":
			if err := s.expect('='); err != nil {
				return err
			}
			for k := 0; k < 3; k++ {
				if k > 0 {
					if err := s.expect(','); err != nil {
						return err
					}
				}
				if e.WorkgroupSize[k], err = s.intVal(); err != nil {
					return err
				}
			}
		case "early":
			e.EarlyFragmentTests = true
		case "fullsubgroups":
			e.FullSubgroups = true
		case "depth":
			if err := s.expect('='); err != nil {
				return err
			}
			d, err := s.word()
			if err != nil {
				return err
			}
			di, ok := lookupName(depthNames[:], d)
			if !ok {
				return s.fail("unknown depth mode %q", d)
			}
			e.Depth = DepthMode(di)
		default:
			return s.fail("unknown entry attribute %q", w)
		}
	}
	return nil
}

type rawInst struct {
	line pline
	in   *Inst
	blk  *Block
}

func (p *parser) funcBody(f *Func, lines []pline) error {
	var raws []rawInst
	numMap := map[int]*Inst{}
	var cur *Block
	var hdrs []pline
	for _, l := range lines {
		if strings.HasPrefix(l.code, "bb") && strings.Contains(l.code, ":") && isBlockHeader(l.code) {
			s := &sc{s: l.code, line: l.no}
			s.i = 2
			n, err := s.intVal()
			if err != nil || n != len(f.Blocks) {
				return &ParseError{l.no, "blocks must be numbered bb0, bb1, ... in order"}
			}
			cur = f.NewBlock(commentOf(l.full))
			hdrs = append(hdrs, l)
			continue
		}
		if cur == nil {
			return &ParseError{l.no, "instruction before the first block"}
		}
		in := &Inst{Block: cur, Ty: p.m.Types.Void}
		s := &sc{s: l.code, line: l.no}
		if s.peek() == '%' && !strings.HasPrefix(l.code, "%a") {
			s.i++
			n, err := s.intVal()
			if err != nil {
				return err
			}
			if _, dup := numMap[n]; dup {
				return &ParseError{l.no, fmt.Sprintf("value %%%d defined twice", n)}
			}
			numMap[n] = in
		}
		raws = append(raws, rawInst{l, in, cur})
	}
	for i, l := range hdrs {
		if err := p.blockAttrs(f, f.Blocks[i], l); err != nil {
			return err
		}
	}
	for _, r := range raws {
		if err := p.inst(f, r, numMap); err != nil {
			return err
		}
		r.blk.Insts = append(r.blk.Insts, r.in)
	}
	return nil
}

func isBlockHeader(code string) bool {
	i := 2
	for i < len(code) && code[i] >= '0' && code[i] <= '9' {
		i++
	}
	return i > 2 && i < len(code) && code[i] == ':'
}

func (p *parser) blockRef(s *sc, f *Func) (*Block, error) {
	w, err := s.word()
	if err != nil || !strings.HasPrefix(w, "bb") {
		return nil, s.fail("expected a block like bb1")
	}
	n, err := strconv.Atoi(w[2:])
	if err != nil || n < 0 || n >= len(f.Blocks) {
		return nil, s.fail("unknown block %q", w)
	}
	return f.Blocks[n], nil
}

func (p *parser) blockAttrs(f *Func, b *Block, l pline) error {
	s := &sc{s: l.code, line: l.no}
	s.word() // bbN
	s.expect(':')
	for !s.eof() {
		w, err := s.word()
		if err != nil {
			return err
		}
		switch w {
		case "select":
			b.Structure = StructSelection
		case "loop":
			b.Structure = StructLoop
		case "merge", "continue":
			if err := s.expect('='); err != nil {
				return err
			}
			t, err := p.blockRef(s, f)
			if err != nil {
				return err
			}
			if w == "merge" {
				b.Merge = t
			} else {
				b.Continue = t
			}
		case "hint":
			if err := s.expect('='); err != nil {
				return err
			}
			h, err := s.word()
			if err != nil {
				return err
			}
			hi, ok := lookupName(hintNames[:], h)
			if !ok {
				return s.fail("unknown hint %q", h)
			}
			b.Hint = Hint(hi)
		default:
			return s.fail("unknown block attribute %q", w)
		}
	}
	return nil
}

func (p *parser) operandStart(s *sc) bool {
	c := s.peek()
	switch {
	case c == '%' || c == '@' || c == '{' || c >= '0' && c <= '9':
		return true
	case c == '-':
		return !strings.HasPrefix(s.s[s.i:], "->")
	case c == 't' || c == 'f' || c == 'n' || c == 'u' || c == 's':
		r := s.s[s.i:]
		for _, w := range []string{"true", "false", "null", "undef", "spec("} {
			if strings.HasPrefix(r, w) {
				return true
			}
		}
	}
	return false
}

func (p *parser) operand(s *sc, f *Func, numMap map[int]*Inst) (Value, error) {
	switch s.peek() {
	case '%':
		s.i++
		if s.i < len(s.s) && s.s[s.i] == 'a' {
			s.i++
			n, err := s.intVal()
			if err != nil || n < 0 || n >= len(f.Params) {
				return nil, s.fail("unknown parameter")
			}
			return f.Params[n], nil
		}
		if s.i < len(s.s) && s.s[s.i] == '?' {
			return nil, s.fail("operand was printed as %%? (malformed module)")
		}
		n, err := s.intVal()
		if err != nil {
			return nil, err
		}
		in := numMap[n]
		if in == nil {
			return nil, s.fail("unknown value %%%d", n)
		}
		return in, nil
	case '@':
		s.i++
		n, err := s.name()
		if err != nil {
			return nil, err
		}
		g := p.globals[n]
		if g == nil {
			return nil, s.fail("unknown global @%s", n)
		}
		return g, nil
	}
	if strings.HasPrefix(s.s[s.i:], "spec(") {
		s.i += 5
		id, err := s.intVal()
		if err != nil {
			return nil, err
		}
		if err := s.expect(')'); err != nil {
			return nil, err
		}
		sp := p.specs[uint32(id)]
		if sp == nil {
			return nil, s.fail("unknown specialization constant %d", id)
		}
		return sp, nil
	}
	return p.parseConst(s, 0)
}

func (p *parser) inst(f *Func, r rawInst, numMap map[int]*Inst) error {
	s := &sc{s: r.line.code, line: r.line.no}
	in := r.in
	if s.peek() == '%' {
		s.i++
		s.intVal()
		if err := s.expect('='); err != nil {
			return err
		}
	}
	w, err := s.word()
	if err != nil {
		return err
	}
	op, ok := opByName[w]
	if !ok {
		return s.fail("unknown opcode %q", w)
	}
	in.Op = op
	in.Name = commentOf(r.line.full)
	var table []string
	switch op {
	case OpIntrinsic:
		table = intrNames[:]
	case OpDerivative:
		table = derivNames[:]
	case OpAtomic:
		table = atomicNames[:]
	case OpWave:
		table = waveNames[:]
	}
	if table != nil {
		k, err := s.word()
		if err != nil {
			return err
		}
		ki, ok := lookupName(table, k)
		if !ok {
			return s.fail("unknown %s kind %q", w, k)
		}
		in.Kind = uint8(ki)
	}
	if s.try('[') {
		if !s.try(']') {
			for {
				n, err := s.intVal()
				if err != nil {
					return err
				}
				in.Imm = append(in.Imm, int64(n))
				if s.try(']') {
					break
				}
				if err := s.expect(','); err != nil {
					return err
				}
			}
		}
	}
	if op == OpCall {
		if err := s.expect('@'); err != nil {
			return err
		}
		n, err := s.name()
		if err != nil {
			return err
		}
		if in.Callee = p.funcs[n]; in.Callee == nil {
			return s.fail("unknown function @%s", n)
		}
	}
	if op == OpPhi {
		for {
			b, err := p.blockRef(s, f)
			if err != nil {
				return err
			}
			if err := s.expect(':'); err != nil {
				return err
			}
			v, err := p.operand(s, f, numMap)
			if err != nil {
				return err
			}
			in.Targets = append(in.Targets, b)
			in.Args = append(in.Args, v)
			if !s.try(',') {
				break
			}
		}
	} else if p.operandStart(s) {
		for {
			v, err := p.operand(s, f, numMap)
			if err != nil {
				return err
			}
			in.Args = append(in.Args, v)
			if !s.try(',') {
				break
			}
		}
	}
	if s.tryStr("->") {
		for {
			b, err := p.blockRef(s, f)
			if err != nil {
				return err
			}
			in.Targets = append(in.Targets, b)
			if !s.try(',') {
				break
			}
		}
	}
	if s.try(':') {
		if in.Ty, err = p.parseType(s, 0); err != nil {
			return err
		}
		for !s.eof() {
			fl, err := s.word()
			if err != nil {
				return err
			}
			switch fl {
			case "precise":
				in.Precise = true
			case "nonuniform":
				in.NonUniform = true
			case "relaxed":
				in.Relaxed = true
			default:
				return s.fail("unknown flag %q", fl)
			}
		}
	}
	return s.endOfLine()
}
