package wgsl

import (
	"fmt"
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/ir"
)

const (
	maxHoistRounds = 8
	maxNesting     = 200
)

// frame is a construct a branch can leave: a loop (break and continue) or a switch (break).
type frame struct {
	loop      bool
	merge     *ir.Block
	cont      *ir.Block
	flag      string // loop: variable that carries a break out of a switch inside it
	flagUsed  bool
	header    *ir.Block
	breakIf   string    // loop: condition of the "break if" that ends the continuing block
	exitFrom  *ir.Block // loop: the block whose test became the break if; its phi copies into merge run in the continuing block
	crossings []*frame  // switch: loops a break passed through it to reach
	contAt    int       // loop: value counter when the first continue was written, 0 when there is none
	breakIfV  ir.Value  // loop: the value tested by the break if
}

// fstate is the state of one function being written.
type fstate struct {
	e       *emitter
	f       *ir.Func
	buf     strings.Builder
	ind     int
	vals    map[ir.Value]string
	places  map[ir.Value]*place
	phis    map[*ir.Inst]string
	scope   int
	parent  []int
	defAt   map[*ir.Inst]int
	hoist   map[*ir.Inst]bool
	need    map[*ir.Inst]bool
	defSeq  map[*ir.Inst]int // value counter at each definition, to tell what a continue may have skipped
	inCont  *frame           // the loop whose continuing block is being written
	top     []string
	frames  []*frame
	live    map[*ir.Block]bool
	budget  int
	pos     ir.Pos
	isEntry bool
	depth   int
	ret     func() // entry: writes the return of the stage outputs
}

func (fs *fstate) text() string { return fs.buf.String() }

func (fs *fstate) raw(s string) { fs.buf.WriteString(s) }

func (fs *fstate) line(format string, a ...any) {
	fs.budget--
	if fs.budget < 0 {
		fs.e.fail("the output is too large")
		fs.budget = 0
		return
	}
	for i := 0; i < fs.ind; i++ {
		fs.buf.WriteString("  ")
	}
	if len(a) == 0 {
		fs.buf.WriteString(format)
	} else {
		fmt.Fprintf(&fs.buf, format, a...)
	}
	fs.buf.WriteByte('\n')
}

func (fs *fstate) open(header string) {
	fs.line("%s {", header)
	fs.ind++
	fs.pushScope()
}

func (fs *fstate) close() {
	fs.popScope()
	fs.ind--
	fs.line("}")
}

// reopen ends a block and starts the next one on the same line, as in "} else {".
func (fs *fstate) reopen(header string) {
	fs.popScope()
	fs.ind--
	fs.line("} %s {", header)
	fs.ind++
	fs.pushScope()
}

func (fs *fstate) pushScope() {
	fs.parent = append(fs.parent, fs.scope)
	fs.scope = len(fs.parent) - 1
}

func (fs *fstate) popScope() { fs.scope = fs.parent[fs.scope] }

// capture runs f and returns what it wrote instead of writing it.
func (fs *fstate) capture(f func()) string {
	saved := fs.buf
	fs.buf = strings.Builder{}
	f()
	out := fs.buf.String()
	fs.buf = saved
	return out
}

func (fs *fstate) newName() string {
	n := fs.e.nextV
	fs.e.nextV++
	return "v" + strconv.Itoa(n)
}

// temp binds an expression to a new name unless it already is a name.
func (fs *fstate) temp(expr string) string {
	if expr == atom(expr) {
		return expr
	}
	n := fs.newName()
	fs.line("let %s = %s;", n, expr)
	return n
}

func (fs *fstate) visible(def int) bool {
	for s := fs.scope; ; s = fs.parent[s] {
		if s == def {
			return true
		}
		if s == 0 {
			return false
		}
	}
}

// def binds the value of an instruction. A value used outside the construct it is defined in becomes a
// variable declared at the top of the function.
func (fs *fstate) def(in *ir.Inst, expr string) {
	n := fs.newName()
	fs.vals[in] = n
	if fs.hoist[in] {
		fs.defAt[in] = 0
		fs.top = append(fs.top, "var "+n+": "+fs.e.tname(in.Ty)+";")
		fs.line("%s = %s;", n, expr)
		return
	}
	fs.defAt[in] = fs.scope
	fs.defSeq[in] = fs.e.nextV
	fs.line("let %s = %s;", n, expr)
}

// defVar binds an instruction to a mutable variable the caller then updates.
func (fs *fstate) defVar(in *ir.Inst, init string) string {
	n := fs.newName()
	fs.vals[in] = n
	if fs.hoist[in] {
		fs.defAt[in] = 0
		fs.top = append(fs.top, "var "+n+": "+fs.e.tname(in.Ty)+";")
		fs.line("%s = %s;", n, init)
		return n
	}
	fs.defAt[in] = fs.scope
	fs.defSeq[in] = fs.e.nextV
	fs.line("var %s = %s;", n, init)
	return n
}

func (fs *fstate) val(v ir.Value) string {
	switch x := v.(type) {
	case *ir.Const:
		return fs.e.constExpr(x)
	case *ir.SpecConst:
		return fs.e.specN[x]
	case *ir.Param:
		return fs.vals[x]
	case *ir.Inst:
		n, ok := fs.vals[x]
		if !ok {
			fs.e.fail("value used before its definition in @%s (internal error)", fs.f.Name)
			return "0"
		}
		if d, ok := fs.defAt[x]; ok && !fs.visible(d) {
			fs.need[x] = true
		}
		fs.checkSkipped(x)
		return n
	}
	fs.e.fail("operand of unexpected kind in @%s", fs.f.Name)
	return "0"
}

// emitBody writes a function body. params are the parameter declarations; prelude, for entry points,
// binds the stage inputs before the first instruction.
func (e *emitter) emitBody(f *ir.Func, isEntry bool, prelude func(fs *fstate), ret func(fs *fstate)) (params []string, body string) {
	hoist := map[*ir.Inst]bool{}
	startV := e.nextV
	for round := 0; ; round++ {
		e.nextV = startV
		fs := &fstate{e: e, f: f, vals: map[ir.Value]string{}, places: map[ir.Value]*place{}, phis: map[*ir.Inst]string{},
			parent: []int{0}, defAt: map[*ir.Inst]int{}, defSeq: map[*ir.Inst]int{}, hoist: hoist, need: map[*ir.Inst]bool{}, budget: 1 << 22, isEntry: isEntry,
			live: liveBlocks(f)}
		fs.ind = 1
		saved := e.fs
		e.fs = fs
		params = fs.params()
		if ret != nil {
			fs.ret = func() { ret(fs) }
		}
		fs.declare()
		if prelude != nil {
			prelude(fs)
		}
		if len(f.Blocks) > 0 {
			fs.run(f.Blocks[0], nil)
		}
		e.fs = saved
		if e.err != nil {
			return nil, ""
		}
		if len(fs.need) > 0 && round < maxHoistRounds {
			for k := range fs.need {
				hoist[k] = true
			}
			continue
		}
		if len(fs.need) > 0 {
			e.fail("a value of @%s is used outside the construct that defines it", f.Name)
			return nil, ""
		}
		var sb strings.Builder
		for _, t := range fs.top {
			sb.WriteString("  " + t + "\n")
		}
		sb.WriteString(fs.text())
		return params, sb.String()
	}
}

func liveBlocks(f *ir.Func) map[*ir.Block]bool {
	live := map[*ir.Block]bool{}
	if len(f.Blocks) == 0 {
		return live
	}
	st := []*ir.Block{f.Blocks[0]}
	live[f.Blocks[0]] = true
	for len(st) > 0 {
		b := st[len(st)-1]
		st = st[:len(st)-1]
		for _, s := range b.Successors() {
			if s != nil && !live[s] {
				live[s] = true
				st = append(st, s)
			}
		}
	}
	return live
}

// local returns a function-local name.
func (fs *fstate) local(name string) string {
	n := fs.e.nextV
	fs.e.nextV++
	if fs.e.opt.DropNames || name == "" {
		return "v" + strconv.Itoa(n)
	}
	return "l" + strconv.Itoa(n) + "_" + sanitize(name)
}

// params names the parameters and returns their declarations.
func (fs *fstate) params() []string {
	var out []string
	for _, p := range fs.f.Params {
		n := fs.local(p.Name)
		fs.vals[p] = n
		if p.Ty.Kind == ir.KPointer {
			if k := p.Ty.Elem.Kind; k != ir.KImage && k != ir.KSampler {
				fs.places[p] = &place{expr: "(*" + n + ")", ty: p.Ty.Elem, space: p.Ty.Space}
			}
		}
		out = append(out, n+": "+fs.e.tname(p.Ty))
	}
	return out
}

// declare writes the variables the function needs up front: locals and phi variables.
func (fs *fstate) declare() {
	for _, b := range fs.f.Blocks {
		if !fs.live[b] {
			continue
		}
		for _, in := range b.Insts {
			switch in.Op {
			case ir.OpAlloca:
				n := fs.local(in.Name)
				fs.vals[in] = n
				fs.places[in] = &place{expr: n, ty: in.Ty.Elem, space: ir.SpaceFunction}
				fs.top = append(fs.top, "var "+n+": "+fs.e.tname(in.Ty.Elem.Plain())+";")
			case ir.OpPhi:
				fs.e.nextV++
				n := "p" + strconv.Itoa(fs.e.nextV)
				fs.phis[in] = n
				fs.vals[in] = n
				fs.top = append(fs.top, "var "+n+": "+fs.e.tname(in.Ty)+";")
			}
		}
	}
}

// copies writes the assignments to the phi variables of block to for the edge from block from.
func (fs *fstate) copies(from, to *ir.Block) {
	var phis []*ir.Inst
	for _, in := range to.Insts {
		if in.Op != ir.OpPhi {
			break
		}
		phis = append(phis, in)
	}
	if len(phis) == 0 {
		return
	}
	vals := make([]string, len(phis))
	for i, p := range phis {
		for j, t := range p.Targets {
			if t == from {
				vals[i] = fs.val(p.Args[j])
			}
		}
		if vals[i] == "" {
			fs.e.fail("a phi in @%s has no value from block %s (internal error)", fs.f.Name, from.Name)
			return
		}
	}
	if len(phis) > 1 {
		// the values may read the very variables being assigned: copy those out first
		for i := range vals {
			for _, q := range phis {
				if vals[i] == fs.phis[q] {
					n := fs.newName()
					fs.line("let %s = %s;", n, vals[i])
					vals[i] = n
					break
				}
			}
		}
	}
	for i, p := range phis {
		fs.line("%s = %s;", fs.phis[p], vals[i])
	}
}

// branch writes what leaves block from for block to: the phi assignments, then nothing when to is where
// the current region ends anyway, a break or continue, or it reports that to must be written in place.
func (fs *fstate) branch(from, to, fall *ir.Block) (inline bool) {
	fs.copies(from, to)
	if to == fall {
		return false
	}
	for i := len(fs.frames) - 1; i >= 0; i-- {
		fr := fs.frames[i]
		if !fr.loop {
			if to == fr.merge && i == len(fs.frames)-1 {
				fs.line("break;")
				return false
			}
			continue
		}
		switch to {
		case fr.merge:
			fs.breakTo(i)
			return false
		case fr.cont:
			if fr.contAt == 0 {
				fr.contAt = fs.e.nextV
			}
			fs.line("continue;")
			return false
		}
		break // only the innermost loop can be left by break or continue
	}
	return true
}

// breakTo leaves frame i, a loop. Inside switches WGSL's break leaves only the switch, so the loop's
// flag is set and checked after each switch.
func (fs *fstate) breakTo(i int) {
	if i == len(fs.frames)-1 {
		fs.line("break;")
		return
	}
	fr := fs.frames[i]
	if fr.flag == "" {
		fs.e.nextV++
		fr.flag = "b" + strconv.Itoa(fs.e.nextV)
	}
	fr.flagUsed = true
	for j := i + 1; j < len(fs.frames); j++ {
		sw := fs.frames[j]
		found := false
		for _, c := range sw.crossings {
			if c == fr {
				found = true
			}
		}
		if !found {
			sw.crossings = append(sw.crossings, fr)
		}
	}
	fs.line("%s = true;", fr.flag)
	fs.line("break;")
}

// armBody writes the code from block to up to fall, for one arm of a construct.
func (fs *fstate) armBody(from, to, fall *ir.Block) {
	if fs.branch(from, to, fall) {
		fs.run(to, fall)
	}
}

// run writes blocks starting at b until control reaches fall or leaves the region.
func (fs *fstate) run(b, fall *ir.Block) {
	fs.depth++
	defer func() { fs.depth-- }()
	if fs.depth > maxNesting {
		fs.e.fail("control flow in @%s nests too deeply", fs.f.Name)
		return
	}
	for b != nil && fs.e.err == nil {
		if b.Structure == ir.StructLoop {
			b = fs.loop(b, fall)
			if b == fall {
				return
			}
			continue
		}
		for _, in := range b.Insts {
			if in.Op.IsTerminator() {
				break
			}
			fs.pos = in.Pos
			fs.inst(in)
		}
		t := b.Terminator()
		if t == nil {
			fs.e.fail("block %s of @%s has no terminator", b.Name, fs.f.Name)
			return
		}
		fs.pos = t.Pos
		switch t.Op {
		case ir.OpRet:
			fs.ret_(t)
			return
		case ir.OpKill:
			fs.line("discard;")
			fs.ret_(nil)
			return
		case ir.OpUnreachable:
			fs.ret_(nil)
			return
		case ir.OpBr:
			to := t.Targets[0]
			if !fs.branch(b, to, fall) {
				return
			}
			b = to
		case ir.OpCondBr:
			b = fs.condBr(b, t, fall)
			if b == nil || b == fall {
				return
			}
		case ir.OpSwitch:
			b = fs.switchStmt(b, t, fall)
			if b == nil || b == fall {
				return
			}
		default:
			fs.e.fail("unexpected terminator %s", t.Op)
			return
		}
	}
}

// ret_ writes a return. A void return of an entry point returns its stage outputs; a missing value
// (after discard or unreachable) returns the zero value of the return type.
func (fs *fstate) ret_(t *ir.Inst) {
	switch {
	case fs.isEntry:
		fs.ret()
	case t != nil && len(t.Args) == 1:
		fs.line("return %s;", fs.val(t.Args[0]))
	case fs.f.Ret.Kind == ir.KVoid:
		fs.line("return;")
	default:
		fs.line("return %s;", fs.e.zero(fs.f.Ret))
	}
}

// merge returns the block to continue with after a construct whose merge is m, or nil when no path
// reaches it.
func (fs *fstate) after(m *ir.Block) *ir.Block {
	if m == nil || !fs.live[m] {
		return nil
	}
	return m
}

func (fs *fstate) condBr(b *ir.Block, t *ir.Inst, fall *ir.Block) *ir.Block {
	cond := fs.val(t.Args[0])
	then, els := t.Targets[0], t.Targets[1]
	if b.Structure == ir.StructSelection {
		m := b.Merge
		var thenText, elseText string
		fs.ind++
		thenText = fs.captureScope(func() { fs.armBody(b, then, m) })
		elseText = fs.captureScope(func() { fs.armBody(b, els, m) })
		fs.ind--
		switch {
		case thenText == "" && elseText == "":
			// nothing to do in either arm
		case thenText == "":
			fs.line("if !(%s) {", cond)
			fs.raw(elseText)
			fs.line("}")
		case elseText == "":
			fs.line("if %s {", cond)
			fs.raw(thenText)
			fs.line("}")
		default:
			fs.line("if %s {", cond)
			fs.raw(thenText)
			fs.line("} else {")
			fs.raw(elseText)
			fs.line("}")
		}
		return fs.after(m)
	}
	// A test at the end of a loop body that either repeats the loop or leaves it (a do-while) becomes the
	// "break if" that ends the continuing block, when no phi needs assigning on either edge.
	if n := len(fs.frames); n > 0 && fs.frames[n-1].loop && fall != nil {
		fr := fs.frames[n-1]
		if fall == fr.cont && fr.breakIf == "" && !hasPhi(fr.cont) && fs.predCount(fr.cont) == 1 && fs.predCount(b) == 1 && fs.phisStayInside(fr) {
			switch {
			case then == fr.merge && els == fr.cont:
				fr.breakIf, fr.exitFrom, fr.breakIfV = cond, b, b.Terminator().Args[0]
				return nil
			case els == fr.merge && then == fr.cont:
				fr.breakIf, fr.exitFrom, fr.breakIfV = "!("+cond+")", b, b.Terminator().Args[0]
				return nil
			}
		}
	}
	// A branch without a construct: a jump out of a loop or a plain two-way split. A jump arm becomes
	// an if, and the other target continues in place.
	if fs.isJump(then, fall) {
		fs.open("if " + cond)
		fs.armBody(b, then, fall)
		fs.close()
		if fs.branch(b, els, fall) {
			return els
		}
		return nil
	}
	if fs.isJump(els, fall) {
		fs.open("if !(" + cond + ")")
		fs.armBody(b, els, fall)
		fs.close()
		if fs.branch(b, then, fall) {
			return then
		}
		return nil
	}
	fs.open("if " + cond)
	fs.armBody(b, then, fall)
	fs.reopen("else")
	fs.armBody(b, els, fall)
	fs.close()
	return nil
}

// captureScope captures output written inside a fresh scope.
func (fs *fstate) captureScope(f func()) string {
	fs.pushScope()
	out := fs.capture(f)
	fs.popScope()
	return out
}

// isJump reports whether going to block to from the current position is a break or continue.
func (fs *fstate) isJump(to, fall *ir.Block) bool {
	if to == fall {
		return false
	}
	for i := len(fs.frames) - 1; i >= 0; i-- {
		fr := fs.frames[i]
		if !fr.loop {
			continue
		}
		return to == fr.merge || to == fr.cont
	}
	return false
}

func (fs *fstate) switchStmt(b *ir.Block, t *ir.Inst, fall *ir.Block) *ir.Block {
	e := fs.e
	m := b.Merge
	if b.Structure != ir.StructSelection {
		m = nil
	}
	sel := fs.val(t.Args[0])
	st := t.Args[0].Type()
	def := t.Targets[0]
	// group case values by target, in order of first appearance
	type group struct {
		to   *ir.Block
		vals []string
		def  bool
	}
	var groups []*group
	byTarget := map[*ir.Block]*group{}
	for i, c := range t.Imm {
		to := t.Targets[i+1]
		g := byTarget[to]
		if g == nil {
			g = &group{to: to}
			byTarget[to] = g
			groups = append(groups, g)
		}
		g.vals = append(g.vals, e.scalarLit(st, uint64(c)))
	}
	if g := byTarget[def]; g != nil {
		g.def = true
	} else {
		groups = append(groups, &group{to: def, def: true})
	}
	fr := &frame{merge: m}
	fs.frames = append(fs.frames, fr)
	fs.open("switch " + sel)
	for _, g := range groups {
		var hdr string
		switch {
		case len(g.vals) == 0:
			hdr = "default:"
		case g.def:
			hdr = "case " + strings.Join(g.vals, ", ") + ", default:"
		default:
			hdr = "case " + strings.Join(g.vals, ", ") + ":"
		}
		fs.open(hdr)
		fs.armBody(b, g.to, m)
		fs.close()
	}
	fs.close()
	fs.frames = fs.frames[:len(fs.frames)-1]
	// a break out of an enclosing loop that went through this switch is finished here
	for _, lp := range fr.crossings {
		for i, x := range fs.frames {
			if x == lp {
				fs.open("if " + lp.flag)
				fs.breakTo(i)
				fs.close()
			}
		}
	}
	if m == nil {
		return nil
	}
	return fs.after(m)
}

// loop writes a loop whose header is h and returns the block after it.
func (fs *fstate) loop(h, fall *ir.Block) *ir.Block {
	t := h.Terminator()
	if t == nil || t.Op != ir.OpBr {
		fs.e.fail("loop header %s of @%s does not end in a branch", h.Name, fs.f.Name)
		return nil
	}
	body := t.Targets[0]
	fr := &frame{loop: true, merge: h.Merge, cont: h.Continue, header: h}
	fs.frames = append(fs.frames, fr)
	text := fs.capture(func() {
		fs.open("loop")
		for _, in := range h.Insts {
			if in.Op.IsTerminator() {
				break
			}
			fs.pos = in.Pos
			fs.inst(in)
		}
		fs.armBody(h, body, h.Continue)
		cont := h.Continue
		fs.inCont = fr
		ctext := fs.captureScope(func() {
			fs.ind++
			for _, in := range cont.Insts {
				if in.Op.IsTerminator() {
					break
				}
				fs.pos = in.Pos
				fs.inst(in)
			}
			if fr.exitFrom != nil {
				// runs every iteration; the last one is the exit, and nothing reads the variable before it
				fs.copies(fr.exitFrom, fr.merge)
			}
			fs.copies(cont, h)
			if fr.breakIf != "" {
				fs.checkSkipped(fr.breakIfV)
				fs.line("break if %s;", fr.breakIf)
			}
			fs.ind--
		})
		fs.inCont = nil
		if strings.TrimSpace(ctext) != "" {
			fs.line("continuing {")
			fs.raw(ctext)
			fs.line("}")
		}
		fs.close()
	})
	fs.frames = fs.frames[:len(fs.frames)-1]
	if fr.flagUsed {
		fs.line("var %s = false;", fr.flag)
	}
	fs.raw(text)
	return fs.after(h.Merge)
}

func hasPhi(b *ir.Block) bool {
	return b != nil && len(b.Insts) > 0 && b.Insts[0].Op == ir.OpPhi
}

// predCount counts the edges that reach block b from reachable blocks.
func (fs *fstate) predCount(b *ir.Block) int {
	n := 0
	for _, x := range fs.f.Blocks {
		if !fs.live[x] {
			continue
		}
		for _, s := range x.Successors() {
			if s == b {
				n++
			}
		}
	}
	return n
}

// phisStayInside reports whether a test at the end of a loop body can become the loop's "break if" even
// though the header has phis: the continuing block assigns them (and the merge's phis) before the test, so
// no instruction outside the loop may read a header phi, which would see the next iteration's value.
func (fs *fstate) phisStayInside(fr *frame) bool {
	if !hasPhi(fr.header) {
		return true
	}
	inside := map[*ir.Block]bool{}
	stack := []*ir.Block{fr.header}
	for len(stack) > 0 {
		b := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if inside[b] || b == fr.merge || !fs.live[b] {
			continue
		}
		inside[b] = true
		stack = append(stack, b.Successors()...)
	}
	phis := map[ir.Value]bool{}
	for _, in := range fr.header.Insts {
		if in.Op != ir.OpPhi {
			break
		}
		phis[in] = true
	}
	for _, b := range fs.f.Blocks {
		if !fs.live[b] || inside[b] {
			continue
		}
		for _, in := range b.Insts {
			for _, a := range in.Args {
				if phis[a] {
					return false
				}
			}
		}
	}
	return true
}

// checkSkipped hoists a value that the continuing block of a loop reads although it was defined after a
// continue statement of that loop: WGSL rejects a continue that bypasses a declaration the continuing
// block uses.
func (fs *fstate) checkSkipped(v ir.Value) {
	in, ok := v.(*ir.Inst)
	if !ok || fs.inCont == nil || fs.inCont.contAt == 0 || fs.hoist[in] {
		return
	}
	if seq, ok := fs.defSeq[in]; ok && seq > fs.inCont.contAt {
		fs.need[in] = true
	}
}
