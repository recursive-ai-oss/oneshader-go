package msl

import (
	"strconv"

	"recursiveai.org/go/oneshader/ir"
)

// coopFill sets every tile of dst to x.
func (f *fn) coopFill(dst string, t *ir.Type, x string) {
	u := f.u
	_ = u.vt(t) // declares the struct and checks the shape
	el := u.scalarName(t.Elem)
	n := t.Rows / 8 * (t.Cols / 8)
	i := "i" + strconv.Itoa(u.nextTmp())
	f.ln("for (uint %s = 0; %s < %d; %s++) %s.t[%s] = make_filled_simdgroup_matrix<%s, 8, 8>(%s);", i, i, n, i, dst, i, el, x)
}

func (f *fn) coop(in *ir.Inst) {
	u := f.u
	a := in.Args
	switch in.Op {
	case ir.OpCoopLength:
		t := a[0].Type()
		_ = u.vt(t)
		f.set(in, strconv.Itoa(2*(t.Rows/8)*(t.Cols/8))+"u")
	case ir.OpCoopMulAdd:
		at, bt, ct := a[0].Type(), a[1].Type(), a[2].Type()
		_ = u.vt(ct)
		mi, ki, nj := at.Rows/8, at.Cols/8, bt.Cols/8
		dst := f.declare(in)
		x, y, z := f.val(a[0]), f.val(a[1]), f.val(a[2])
		i, j, k := "i"+strconv.Itoa(u.nextTmp()), "j"+strconv.Itoa(u.nextTmp()), "k"+strconv.Itoa(u.nextTmp())
		f.ln("for (uint %s = 0; %s < %d; %s++) {", i, i, mi, i)
		f.ind++
		f.ln("for (uint %s = 0; %s < %d; %s++) {", j, j, nj, j)
		f.ind++
		f.ln("auto acc = %s.t[%s * %d + %s];", z, i, nj, j)
		f.ln("for (uint %s = 0; %s < %d; %s++) simdgroup_multiply_accumulate(acc, %s.t[%s * %d + %s], %s.t[%s * %d + %s], acc);", k, k, ki, k, x, i, ki, k, y, k, nj, j)
		f.ln("%s.t[%s * %d + %s] = acc;", dst, i, nj, j)
		f.ind--
		f.ln("}")
		f.ind--
		f.ln("}")
	case ir.OpCoopLoad, ir.OpCoopStore:
		var mt *ir.Type
		var p ptrv
		var stride, m string
		layout := in.Imm[0]
		if in.Op == ir.OpCoopLoad {
			mt = in.Ty
			p = f.ptr(a[0])
			stride = f.val(a[1])
			m = f.declare(in)
		} else {
			mt = a[1].Type()
			p = f.ptr(a[0])
			m = f.val(a[1])
			stride = f.val(a[2])
		}
		_ = u.vt(mt)
		nr, nc := mt.Rows/8, mt.Cols/8
		ti, tj := "i"+strconv.Itoa(u.nextTmp()), "j"+strconv.Itoa(u.nextTmp())
		off := "(" + ti + " * 8) * " + paren(stride) + " + " + tj + " * 8"
		tail := ""
		if layout == 1 {
			off = "(" + tj + " * 8) * " + paren(stride) + " + " + ti + " * 8"
			tail = ", ulong2(0, 0), true"
		}
		fnName := "simdgroup_load"
		if in.Op == ir.OpCoopStore {
			fnName = "simdgroup_store"
		}
		f.ln("for (uint %s = 0; %s < %d; %s++) {", ti, ti, nr, ti)
		f.ind++
		f.ln("for (uint %s = 0; %s < %d; %s++) {", tj, tj, nc, tj)
		f.ind++
		f.ln("%s(%s.t[%s * %d + %s], &%s + %s, ulong(%s)%s);", fnName, m, ti, nc, tj, paren(p.x), off, stride, tail)
		f.ind--
		f.ln("}")
		f.ind--
		f.ln("}")
	}
}
