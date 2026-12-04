package dxil

import "recursiveai.org/go/oneshader/ir"

func (x *fx) intrinsic(in *ir.Inst) []lval {
	x.unsupported("the %s intrinsic", ir.Intrinsic(in.Kind))
	return nil
}

func (x *fx) deriv(in *ir.Inst) []lval {
	x.unsupported("derivatives")
	return nil
}

func (x *fx) matrixOp(in *ir.Inst) []lval {
	x.unsupported("matrix ops")
	return nil
}

func (x *fx) atomic(in *ir.Inst) {
	x.unsupported("atomics")
}

func (x *fx) wave(in *ir.Inst) []lval {
	x.unsupported("wave ops")
	return nil
}

func (x *fx) texture(in *ir.Inst) []lval {
	x.unsupported("textures")
	return nil
}
