package lower

import (
	"recursiveai.org/go/oneshader/internal/sema"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

// coop lowers the methods and static functions of CooperativeMatrix.
func (fc *fn) coop(x *syntax.CallExpr, c *sema.Callee, name string) ir.Value {
	switch name {
	case "Zero":
		return fc.l.m.Null(fc.it(c.Ret))
	case "MulAdd":
		a, b, acc := fc.rv(x.Args[0]), fc.rv(x.Args[1]), fc.rv(x.Args[2])
		return fc.b.Inst(ir.OpCoopMulAdd, 0, nil, nil, a, b, acc)
	case "Length":
		return fc.b.Inst(ir.OpCoopLength, 0, nil, nil, fc.rv(c.Receiver))
	case "Load", "Store":
		p, ok := fc.place(c.Receiver)
		if !ok {
			fc.fail(x, "a cooperative matrix operation needs a variable")
			return nil
		}
		ptr := fc.coopElementPtr(x.Args[0], x.Args[1])
		stride := fc.indexValue(x.Args[2])
		lay := int64(0)
		if k := fc.body.Consts[x.Args[3]]; k != nil {
			lay = intOf(k)
		}
		if name == "Load" {
			t := fc.it(fc.tt(c.Receiver))
			v := fc.b.Inst(ir.OpCoopLoad, 0, t, []int64{lay}, ptr, stride)
			fc.storePlace(p, v)
			return nil
		}
		fc.b.Inst(ir.OpCoopStore, 0, nil, []int64{lay}, ptr, fc.loadPlace(p, fc.tt(c.Receiver)), stride)
		return nil
	}
	fc.fail(x, "cooperative matrix function '%s' is not lowered", name)
	return nil
}

// coopElementPtr is the pointer to element index of a structured buffer or groupshared array.
func (fc *fn) coopElementPtr(buf, index syntax.Expr) ir.Value {
	idx := fc.indexValue(index)
	h := fc.handle(buf)
	if _, ok := fc.tt(buf).(*layout.ArrayType); ok {
		return fc.b.Chain(h, idx)
	}
	return fc.b.Chain(h, fc.m().Int(0), idx)
}
