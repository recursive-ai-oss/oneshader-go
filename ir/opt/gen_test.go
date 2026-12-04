package opt_test

import (
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/ir/opt"
)

// A generator of random structured programs over u32 locals: assignments, if/else, bounded loops,
// switches, break, continue, calls and returns from inside constructs. It drives the optimizer against
// the interpreter and spirv-val.

type gblock struct {
	uid        int
	index      int
	structure  string // text after "bbN:" such as "select merge=@@U3@@"
	lines      []string
	terminated bool
}

type gen struct {
	r       *rand.Rand
	val     int
	uid     int
	blocks  []*gblock
	cur     *gblock
	vars    []string // alloca ids
	brk     []*gblock
	cnt     []*gblock // continue targets, one per loop
	helpers int       // helpers defined so far (callable)
	helper  bool
	params  []string
	budget  int
}

func (g *gen) newBlock() *gblock {
	g.uid++
	return &gblock{uid: g.uid, index: -1}
}

func (g *gen) place(b *gblock) {
	b.index = len(g.blocks)
	g.blocks = append(g.blocks, b)
}

func ref(b *gblock) string { return fmt.Sprintf("@@U%d@@", b.uid) }

func (g *gen) emit(s string) {
	if !g.cur.terminated {
		g.cur.lines = append(g.cur.lines, "  "+s)
	}
}

func (g *gen) term(s string) {
	g.emit(s)
	g.cur.terminated = true
}

func (g *gen) tmp() string {
	g.val++
	return fmt.Sprintf("%%%d", g.val)
}

func (g *gen) konst() string {
	switch g.r.IntN(6) {
	case 0:
		return "0:u32"
	case 1:
		return "1:u32"
	case 2:
		return "4294967295:u32"
	case 3:
		return fmt.Sprintf("%d:u32", g.r.IntN(8))
	}
	return fmt.Sprintf("%d:u32", g.r.Uint32())
}

func (g *gen) expr(depth int) string {
	k := g.r.IntN(10)
	if depth <= 0 {
		k = g.r.IntN(3)
	}
	switch k {
	case 0:
		return g.konst()
	case 1:
		t := g.tmp()
		g.emit(fmt.Sprintf("%s = load %s : u32", t, g.vars[g.r.IntN(len(g.vars))]))
		return t
	case 2:
		if len(g.params) > 0 {
			return g.params[g.r.IntN(len(g.params))]
		}
		t := g.tmp()
		g.emit(fmt.Sprintf("%s = chain @buf, 0:i32, %d:i32 : ptr(storage,u32)", t, g.r.IntN(4)))
		l := g.tmp()
		g.emit(fmt.Sprintf("%s = load %s : u32", l, t))
		return l
	case 3, 4, 5, 6:
		ops := []string{"add", "sub", "mul", "and", "or", "xor"}
		a, b := g.expr(depth-1), g.expr(depth-1)
		t := g.tmp()
		g.emit(fmt.Sprintf("%s = %s %s, %s : u32", t, ops[g.r.IntN(len(ops))], a, b))
		return t
	case 7:
		a := g.expr(depth - 1)
		t := g.tmp()
		op := []string{"shl", "shr"}[g.r.IntN(2)]
		g.emit(fmt.Sprintf("%s = %s %s, %d:u32 : u32", t, op, a, g.r.IntN(32)))
		return t
	case 8:
		a, b := g.expr(depth-1), g.expr(depth-1)
		c := g.cond(a, b)
		x, y := g.expr(depth-1), g.expr(depth-1)
		t := g.tmp()
		g.emit(fmt.Sprintf("%s = select %s, %s, %s : u32", t, c, x, y))
		return t
	}
	// signed view of an unsigned value
	a := g.expr(depth - 1)
	s := g.tmp()
	g.emit(fmt.Sprintf("%s = convert %s : i32", s, a))
	n := g.tmp()
	g.emit(fmt.Sprintf("%s = shr %s, 3:i32 : i32", n, s))
	t := g.tmp()
	g.emit(fmt.Sprintf("%s = convert %s : u32", t, n))
	return t
}

func (g *gen) cond(a, b string) string {
	ops := []string{"lt", "le", "gt", "ge", "eq", "ne"}
	t := g.tmp()
	g.emit(fmt.Sprintf("%s = %s %s, %s : bool", t, ops[g.r.IntN(len(ops))], a, b))
	return t
}

func (g *gen) assign() {
	e := g.expr(2)
	g.emit(fmt.Sprintf("store %s, %s", g.vars[g.r.IntN(len(g.vars))], e))
}

func (g *gen) stmts(depth, n int) {
	for i := 0; i < n && !g.cur.terminated && g.budget > 0; i++ {
		g.budget--
		g.stmt(depth)
	}
}

func (g *gen) stmt(depth int) {
	k := g.r.IntN(12)
	if depth <= 0 && k >= 4 && k <= 8 {
		k = g.r.IntN(4)
	}
	switch {
	case k < 4:
		g.assign()
	case k == 4 || k == 5:
		g.ifStmt(depth)
	case k == 6 || k == 7:
		g.loop(depth)
	case k == 8:
		g.switchStmt(depth)
	case k == 9:
		if g.helpers > 0 {
			a, b := g.expr(1), g.expr(1)
			t := g.tmp()
			g.emit(fmt.Sprintf("%s = call @h%d %s, %s : u32", t, g.r.IntN(g.helpers), a, b))
			g.emit(fmt.Sprintf("store %s, %s", g.vars[g.r.IntN(len(g.vars))], t))
		} else {
			g.assign()
		}
	case k == 10:
		switch {
		case g.helper && g.r.IntN(3) == 0:
			g.term("ret " + g.expr(1))
		case len(g.brk) > 0 && g.r.IntN(2) == 0:
			g.term("br -> " + ref(g.brk[len(g.brk)-1]))
		case len(g.cnt) > 0:
			g.term("br -> " + ref(g.cnt[len(g.cnt)-1]))
		default:
			g.assign()
		}
	default:
		g.assign()
	}
}

func (g *gen) arm(depth int, merge *gblock) {
	g.stmts(depth-1, 1+g.r.IntN(3))
	if !g.cur.terminated {
		g.term("br -> " + ref(merge))
	}
}

func (g *gen) ifStmt(depth int) {
	a, b := g.expr(1), g.expr(1)
	c := g.cond(a, b)
	hdr := g.cur
	then, els, mg := g.newBlock(), g.newBlock(), g.newBlock()
	hdr.structure = "select merge=" + ref(mg)
	hasElse := g.r.IntN(2) == 0
	if hasElse {
		g.term(fmt.Sprintf("condbr %s -> %s, %s", c, ref(then), ref(els)))
	} else {
		g.term(fmt.Sprintf("condbr %s -> %s, %s", c, ref(then), ref(mg)))
	}
	g.place(then)
	g.cur = then
	g.arm(depth, mg)
	if hasElse {
		g.place(els)
		g.cur = els
		g.arm(depth, mg)
	}
	g.place(mg)
	g.cur = mg
}

func (g *gen) loop(depth int) {
	iv := g.tmp()
	// allocas must sit in the entry block
	g.blocks[0].lines = append([]string{fmt.Sprintf("  %s = alloca : ptr(function,u32) ; i", iv)}, g.blocks[0].lines...)
	g.emit(fmt.Sprintf("store %s, 0:u32", iv))
	head, check, body, cont, exit := g.newBlock(), g.newBlock(), g.newBlock(), g.newBlock(), g.newBlock()
	g.term("br -> " + ref(head))
	head.structure = fmt.Sprintf("loop merge=%s continue=%s", ref(exit), ref(cont))
	g.place(head)
	g.cur = head
	g.term("br -> " + ref(check))
	g.place(check)
	g.cur = check
	l := g.tmp()
	g.emit(fmt.Sprintf("%s = load %s : u32", l, iv))
	n := 1 + g.r.IntN(4)
	if g.r.IntN(8) == 0 {
		n = 0
	}
	c := g.tmp()
	g.emit(fmt.Sprintf("%s = lt %s, %d:u32 : bool", c, l, n))
	g.term(fmt.Sprintf("condbr %s -> %s, %s", c, ref(body), ref(exit)))
	g.place(body)
	g.cur = body
	g.brk = append(g.brk, exit)
	g.cnt = append(g.cnt, cont)
	g.stmts(depth-1, 1+g.r.IntN(3))
	g.brk, g.cnt = g.brk[:len(g.brk)-1], g.cnt[:len(g.cnt)-1]
	if !g.cur.terminated {
		g.term("br -> " + ref(cont))
	}
	g.place(cont)
	g.cur = cont
	l2 := g.tmp()
	g.emit(fmt.Sprintf("%s = load %s : u32", l2, iv))
	l3 := g.tmp()
	g.emit(fmt.Sprintf("%s = add %s, 1:u32 : u32", l3, l2))
	g.emit(fmt.Sprintf("store %s, %s", iv, l3))
	g.term("br -> " + ref(head))
	g.place(exit)
	g.cur = exit
}

func (g *gen) switchStmt(depth int) {
	e := g.expr(1)
	s := g.tmp()
	g.emit(fmt.Sprintf("%s = and %s, 3:u32 : u32", s, e))
	hdr := g.cur
	mg, c0, c1 := g.newBlock(), g.newBlock(), g.newBlock()
	hdr.structure = "select merge=" + ref(mg)
	g.term(fmt.Sprintf("switch [0,1] %s -> %s, %s, %s", s, ref(mg), ref(c0), ref(c1)))
	g.brk = append(g.brk, mg)
	for _, c := range []*gblock{c0, c1} {
		g.place(c)
		g.cur = c
		g.arm(depth, mg)
	}
	g.brk = g.brk[:len(g.brk)-1]
	g.place(mg)
	g.cur = mg
}

// function generates one function and returns its text.
func (g *gen) function(name string, helper bool) string {
	g.helper = helper
	g.cur = g.newBlock()
	g.place(g.cur)
	g.params = nil
	sig := "func @" + name + "() -> void {\n"
	if helper {
		g.params = []string{"%a0", "%a1"}
		sig = "func @" + name + "(%a0: u32, %a1: u32) -> u32 {\n"
	}
	g.vars = nil
	for i := 0; i < 3; i++ {
		v := g.tmp()
		g.emit(fmt.Sprintf("%s = alloca : ptr(function,u32) ; v%d", v, i))
		g.vars = append(g.vars, v)
	}
	for _, v := range g.vars { // every variable is written before anything reads it
		g.emit(fmt.Sprintf("store %s, %s", v, g.konst()))
	}
	g.budget = 12
	g.stmts(3, 4+g.r.IntN(4))
	if helper {
		g.term("ret " + g.expr(2))
	} else {
		for i, v := range g.vars {
			l := g.tmp()
			g.emit(fmt.Sprintf("%s = load %s : u32", l, v))
			p := g.tmp()
			g.emit(fmt.Sprintf("%s = chain @buf, 0:i32, %d:i32 : ptr(storage,u32)", p, 4+i))
			g.emit(fmt.Sprintf("store %s, %s", p, l))
		}
		g.term("ret")
	}
	idx := map[int]int{}
	for _, b := range g.blocks {
		idx[b.uid] = b.index
	}
	var sb strings.Builder
	sb.WriteString(sig)
	fix := func(l string) string {
		for uid, i := range idx {
			l = strings.ReplaceAll(l, fmt.Sprintf("@@U%d@@", uid), fmt.Sprintf("bb%d", i))
		}
		return l
	}
	for _, b := range g.blocks {
		sb.WriteString(strings.TrimRight(fmt.Sprintf("bb%d: %s", b.index, fix(b.structure)), " ") + "\n")
		for _, l := range b.lines {
			sb.WriteString(fix(l) + "\n")
		}
		if !b.terminated {
			sb.WriteString("  unreachable\n")
		}
	}
	sb.WriteString("}\n")
	g.blocks = nil
	return sb.String()
}

func randomProgram(seed uint64) string {
	g := &gen{r: rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))}
	var sb strings.Builder
	sb.WriteString(hdr)
	nh := g.r.IntN(4)
	for i := 0; i < nh; i++ {
		sb.WriteString(g.function(fmt.Sprintf("h%d", i), true))
		g.helpers = i + 1
	}
	sb.WriteString(g.function("main", false))
	sb.WriteString(tail)
	return sb.String()
}

func TestRandomPrograms(t *testing.T) {
	n := 300
	if testing.Short() {
		n = 120
	}
	for seed := uint64(1); seed <= uint64(n); seed++ {
		src := randomProgram(seed)
		if m, err := ir.Parse([]byte(src)); err != nil || ir.Verify(m) != nil {
			t.Fatalf("seed %d: generated program is invalid: %v\n%s", seed, err, src)
		}
		for _, lvl := range []opt.Level{opt.Full, opt.Basic} {
			t.Run(fmt.Sprintf("seed%d/level%d", seed, lvl), func(t *testing.T) {
				equivalentQuiet(t, seed, src, opt.Options{Level: lvl})
			})
		}
	}
}

// equivalentQuiet is equivalent without the second-run check, naming the seed on failure.
func equivalentQuiet(t *testing.T, seed uint64, src string, o opt.Options) {
	t.Helper()
	o.VerifyEachPass = true
	orig := parse(t, src)
	m := parse(t, src)
	if _, err := opt.Run(m, o); err != nil {
		t.Fatalf("seed %d: opt: %v\n%s", seed, err, ir.Print(m))
	}
	validateSPIRV(t, m)
	for i, in := range inputs {
		want, err := runModule(orig, in)
		if err != nil {
			t.Fatalf("seed %d: original, input %d: %v\n%s", seed, i, err, src)
		}
		got, err := runModule(m, in)
		if err != nil {
			t.Fatalf("seed %d: optimized, input %d: %v\n%s", seed, i, err, ir.Print(m))
		}
		for k := range want["buf"] {
			if want["buf"][k] != got["buf"][k] {
				t.Fatalf("seed %d input %d: buf[%d] want %d got %d\nsource:\n%s\noptimized:\n%s", seed, i, k, want["buf"][k], got["buf"][k], src, ir.Print(m))
			}
		}
	}
}

func FuzzPrograms(f *testing.F) {
	for s := uint64(1); s < 6; s++ {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, seed uint64) {
		src := randomProgram(seed)
		if m, err := ir.Parse([]byte(src)); err != nil || ir.Verify(m) != nil {
			t.Skip()
		}
		equivalentQuiet(t, seed, src, opt.Options{})
	})
}
