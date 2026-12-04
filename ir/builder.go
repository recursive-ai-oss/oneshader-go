package ir

import (
	"errors"
	"fmt"
)

// Builder appends instructions to a block, deriving each result type with Module.Infer. Methods never
// panic: a malformed request records the first error (Err), still appends the instruction with an
// invalid type so Verify reports it in place, and returns it.
type Builder struct {
	M   *Module
	F   *Func
	B   *Block
	Pos Pos // attached to each new instruction
	// Precise marks each new arithmetic instruction (add, sub, mul, div, rem, neg, dot, matmul) precise.
	Precise bool
	// Relaxed marks each new instruction whose result is a 32-bit integer or float scalar or vector as Inst.Relaxed.
	Relaxed bool
	budget  *int // instructions that may still be added; nil is unlimited
	err     error
	errPos  Pos
}

// ErrBudget is the error a Builder records when its Budget runs out.
var ErrBudget = errors.New("ir: instruction budget exhausted")

// NewBuilder returns a builder for m.
func NewBuilder(m *Module) *Builder { return &Builder{M: m} }

// SetBudget limits the builder to n more instructions; adding one past it records ErrBudget, which the
// lowering notices at the next statement. A builder has no limit until SetBudget is called. The limit is the
// builder's own: use ShareBudget to count several builders against one.
func (b *Builder) SetBudget(n int) { b.budget = &n }

// ShareBudget makes b count its instructions against the budget of from, so the two builders (and any other
// that shares it) have n instructions between them. If from has no budget, b is unlimited again.
func (b *Builder) ShareBudget(from *Builder) { b.budget = from.budget }

// Budget returns the number of instructions the builder may still add, and false when it has no limit. It
// goes below zero by the number of instructions added past the limit.
func (b *Builder) Budget() (remaining int, limited bool) {
	if b.budget == nil {
		return 0, false
	}
	return *b.budget, true
}

// Err returns the first error a builder method recorded.
func (b *Builder) Err() error { return b.err }

// ErrPos returns the position that was current when the first error was recorded.
func (b *Builder) ErrPos() Pos { return b.errPos }

// SetFunc selects the function new blocks go to.
func (b *Builder) SetFunc(f *Func) { b.F = f }

// NewBlock appends a block to the current function.
func (b *Builder) NewBlock(name string) *Block {
	if b.F == nil {
		b.fail(fmt.Errorf("NewBlock without a function"))
		return &Block{Name: name}
	}
	return b.F.NewBlock(name)
}

// SetBlock selects the block that receives instructions.
func (b *Builder) SetBlock(blk *Block) { b.B = blk }

func (b *Builder) fail(err error) {
	if b.err == nil {
		b.err = err
		b.errPos = b.Pos
	}
}

// Inst appends an instruction. ty is the declared type for opcodes that need one (Alloca, Convert,
// Bitcast, Construct, Phi, CoopLoad, TexQuerySize) and ignored otherwise.
func (b *Builder) Inst(op Op, kind uint8, ty *Type, imm []int64, args ...Value) *Inst {
	in := &Inst{Op: op, Kind: kind, Ty: ty, Args: args, Imm: imm, Pos: b.Pos}
	if b.Precise {
		switch op {
		case OpAdd, OpSub, OpMul, OpDiv, OpRem, OpNeg, OpDot, OpMatMul:
			in.Precise = true
		}
	}
	b.finish(in)
	return in
}

func (b *Builder) finish(in *Inst) {
	if b.budget != nil {
		if *b.budget--; *b.budget < 0 {
			b.fail(ErrBudget)
		}
	}
	t, err := b.M.Infer(in)
	if err != nil {
		b.fail(err)
		t = b.M.Types.Invalid
	}
	in.Ty = t
	if b.Relaxed && b.relaxable(t) {
		in.Relaxed = true
	}
	if b.B == nil {
		b.fail(fmt.Errorf("instruction without a current block"))
		return
	}
	in.Block = b.B
	b.B.Insts = append(b.B.Insts, in)
}

// Alloca declares a function-scope variable of type t.
func (b *Builder) Alloca(t *Type, name string) *Inst {
	in := b.Inst(OpAlloca, 0, b.M.Types.Pointer(SpaceFunction, t), nil)
	in.Name = name
	return in
}

// Load reads through a pointer; whole aggregates come back as their plain type.
func (b *Builder) Load(p Value) *Inst { return b.Inst(OpLoad, 0, nil, nil, p) }

// Store writes v through p.
func (b *Builder) Store(p, v Value) *Inst { return b.Inst(OpStore, 0, nil, nil, p, v) }

// Chain forms a pointer to a member, element or component.
func (b *Builder) Chain(base Value, idx ...Value) *Inst {
	return b.Inst(OpAccessChain, 0, nil, nil, append([]Value{base}, idx...)...)
}

// Bin appends a binary arithmetic, bitwise, shift or comparison instruction.
func (b *Builder) Bin(op Op, x, y Value) *Inst { return b.Inst(op, 0, nil, nil, x, y) }

// Un appends a one-operand instruction such as OpNeg or OpNot.
func (b *Builder) Un(op Op, x Value) *Inst { return b.Inst(op, 0, nil, nil, x) }

// Select appends cond ? x : y.
func (b *Builder) Select(c, x, y Value) *Inst { return b.Inst(OpSelect, 0, nil, nil, c, x, y) }

// Convert converts x to t.
func (b *Builder) Convert(t *Type, x Value) *Inst { return b.Inst(OpConvert, 0, t, nil, x) }

// Bitcast reinterprets x as t.
func (b *Builder) Bitcast(t *Type, x Value) *Inst { return b.Inst(OpBitcast, 0, t, nil, x) }

// Construct builds a value of the plain type t from parts.
func (b *Builder) Construct(t *Type, parts ...Value) *Inst {
	return b.Inst(OpConstruct, 0, t, nil, parts...)
}

// Extract reads a component of an aggregate value at constant indices.
func (b *Builder) Extract(agg Value, idx ...int64) *Inst { return b.Inst(OpExtract, 0, nil, idx, agg) }

// Insert replaces a component of an aggregate value.
func (b *Builder) Insert(agg, v Value, idx ...int64) *Inst {
	return b.Inst(OpInsert, 0, nil, idx, agg, v)
}

// Shuffle picks components from a and b; -1 leaves a component undefined.
func (b *Builder) Shuffle(x, y Value, comps ...int64) *Inst {
	return b.Inst(OpShuffle, 0, nil, comps, x, y)
}

// Call calls f.
func (b *Builder) Call(f *Func, args ...Value) *Inst {
	in := &Inst{Op: OpCall, Callee: f, Args: args, Pos: b.Pos}
	b.finish(in)
	return in
}

// Intrinsic appends a math intrinsic.
func (b *Builder) Intrinsic(k Intrinsic, args ...Value) *Inst {
	return b.Inst(OpIntrinsic, uint8(k), nil, nil, args...)
}

// Deriv appends a screen-space derivative.
func (b *Builder) Deriv(k Deriv, x Value) *Inst { return b.Inst(OpDerivative, uint8(k), nil, nil, x) }

// Atomic appends a read-modify-write returning the original value.
func (b *Builder) Atomic(k AtomicKind, p, v Value) *Inst {
	return b.Inst(OpAtomic, uint8(k), nil, nil, p, v)
}

// Barrier appends a barrier with the given flags.
func (b *Builder) Barrier(f BarrierFlags) *Inst { return b.Inst(OpBarrier, 0, nil, []int64{int64(f)}) }

// Wave appends a subgroup operation.
func (b *Builder) Wave(k WaveKind, args ...Value) *Inst {
	return b.Inst(OpWave, uint8(k), nil, nil, args...)
}

// Phi appends a phi of type t with incoming values from the predecessors in order.
func (b *Builder) Phi(t *Type, from []*Block, vals []Value) *Inst {
	in := &Inst{Op: OpPhi, Ty: t, Args: vals, Targets: from, Pos: b.Pos}
	b.finish(in)
	return in
}

// Br ends the block with a branch.
func (b *Builder) Br(to *Block) *Inst {
	in := &Inst{Op: OpBr, Targets: []*Block{to}, Pos: b.Pos}
	b.finish(in)
	return in
}

// CondBr ends the block with a two-way branch.
func (b *Builder) CondBr(c Value, then, els *Block) *Inst {
	in := &Inst{Op: OpCondBr, Args: []Value{c}, Targets: []*Block{then, els}, Pos: b.Pos}
	b.finish(in)
	return in
}

// Switch ends the block with a multi-way branch; cases[i] selects targets[i].
func (b *Builder) Switch(sel Value, def *Block, cases []int64, targets []*Block) *Inst {
	in := &Inst{Op: OpSwitch, Args: []Value{sel}, Targets: append([]*Block{def}, targets...), Imm: cases, Pos: b.Pos}
	b.finish(in)
	return in
}

// Ret ends the block with a return; pass nil for a void return.
func (b *Builder) Ret(v Value) *Inst {
	in := &Inst{Op: OpRet, Pos: b.Pos}
	if v != nil {
		in.Args = []Value{v}
	}
	b.finish(in)
	return in
}

// Kill ends the block by discarding the fragment.
func (b *Builder) Kill() *Inst { return b.Inst(OpKill, 0, nil, nil) }

// Unreachable ends a block nothing reaches.
func (b *Builder) Unreachable() *Inst { return b.Inst(OpUnreachable, 0, nil, nil) }

// Selection marks the current block as the header of a selection that rejoins at merge.
func (b *Builder) Selection(merge *Block, h Hint) {
	if b.B != nil {
		b.B.Structure, b.B.Merge, b.B.Hint = StructSelection, merge, h
	}
}

// Loop marks the current block as a loop header with its exit and continue blocks.
func (b *Builder) Loop(merge, cont *Block, h Hint) {
	if b.B != nil {
		b.B.Structure, b.B.Merge, b.B.Continue, b.B.Hint = StructLoop, merge, cont, h
	}
}

// relaxable reports whether t is a 32-bit integer or float scalar or vector, the results minimum precision applies to.
func (b *Builder) relaxable(t *Type) bool {
	s := t.ScalarOf()
	return (t.Kind == KVector || t.IsScalar()) && (s.Kind == KInt || s.Kind == KFloat) && s.Width == 32
}
