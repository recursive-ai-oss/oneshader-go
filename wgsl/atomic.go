package wgsl

import (
	"strconv"

	"recursiveai.org/go/oneshader/ir"
)

// atomRef returns a pointer expression for the word an atomic operation targets, and whether the word
// is stored as u32 for a signed value (buffers are raw u32 words; WGSL has no signed atomics there).
func (fs *fstate) atomRef(ptr ir.Value) (ref string, viaU32 bool) {
	e := fs.e
	p := fs.place(ptr)
	if p.buf != nil {
		var idx string
		if p.off.isConst() {
			idx = strconv.FormatInt(p.off.c>>2, 10)
		} else {
			idx = p.off.expr() + " >> 2u"
		}
		return "&" + e.gname[p.buf] + "[" + idx + "]", p.ty.Signed
	}
	return "&" + p.expr, false
}

func (fs *fstate) atomic(in *ir.Inst) {
	e := fs.e
	a := in.Args
	ref, viaU32 := fs.atomRef(a[0])
	in32 := func(x ir.Value) string {
		s := fs.val(x)
		if viaU32 {
			return "bitcast<u32>(" + s + ")"
		}
		return s
	}
	out := func(s string) string {
		if viaU32 {
			return "bitcast<i32>(" + s + ")"
		}
		return s
	}
	elem := a[0].Type().Elem
	switch in.Op {
	case ir.OpAtomicLoad:
		fs.def(in, out("atomicLoad("+ref+")"))
	case ir.OpAtomicStore:
		fs.line("atomicStore(%s, %s);", ref, in32(a[1]))
	case ir.OpAtomicCompEx:
		cmp, nv := fs.temp(in32(a[1])), fs.temp(in32(a[2]))
		o := fs.newName()
		r := fs.newName()
		// compare-exchange may fail spuriously in WGSL; repeat until the outcome is definite
		fs.line("var %s: %s;", o, map[bool]string{true: "u32", false: e.tname(elem)}[viaU32])
		fs.line("loop {")
		fs.ind++
		fs.line("let %s = atomicCompareExchangeWeak(%s, %s, %s);", r, ref, cmp, nv)
		fs.line("if %s.exchanged || %s.old_value != %s {", r, r, cmp)
		fs.line("  %s = %s.old_value;", o, r)
		fs.line("  break;")
		fs.line("}")
		fs.ind--
		fs.line("}")
		fs.def(in, out(o))
	default:
		k := ir.AtomicKind(in.Kind)
		if viaU32 && (k == ir.AtomicMin || k == ir.AtomicMax) {
			// no signed min or max on a u32 word: compare as i32 inside a compare-exchange loop
			x := fs.temp(fs.val(a[1]))
			o, n, r := fs.newName(), fs.newName(), fs.newName()
			fn := "min"
			if k == ir.AtomicMax {
				fn = "max"
			}
			fs.line("var %s = atomicLoad(%s);", o, ref)
			fs.line("loop {")
			fs.ind++
			fs.line("let %s = bitcast<u32>(%s(bitcast<i32>(%s), %s));", n, fn, o, x)
			fs.line("let %s = atomicCompareExchangeWeak(%s, %s, %s);", r, ref, o, n)
			fs.line("if %s.exchanged {", r)
			fs.line("  break;")
			fs.line("}")
			fs.line("%s = %s.old_value;", o, r)
			fs.ind--
			fs.line("}")
			fs.def(in, out(o))
			return
		}
		name := map[ir.AtomicKind]string{ir.AtomicAdd: "atomicAdd", ir.AtomicSub: "atomicSub", ir.AtomicMin: "atomicMin", ir.AtomicMax: "atomicMax",
			ir.AtomicAnd: "atomicAnd", ir.AtomicOr: "atomicOr", ir.AtomicXor: "atomicXor", ir.AtomicExchange: "atomicExchange"}[k]
		fs.def(in, out(name+"("+ref+", "+in32(a[1])+")"))
	}
}

// wave writes a subgroup operation (WebGPU's optional subgroups feature).
func (fs *fstate) wave(in *ir.Inst) {
	e := fs.e
	a := in.Args
	v := func(i int) string { return fs.val(a[i]) }
	var x string
	if len(a) > 0 {
		x = v(0)
	}
	k := ir.WaveKind(in.Kind)
	switch k {
	case ir.WaveIsFirstLane:
		fs.def(in, "subgroupElect()")
	case ir.WaveAnyTrue:
		fs.def(in, "subgroupAny("+x+")")
	case ir.WaveAllTrue:
		fs.def(in, "subgroupAll("+x+")")
	case ir.WaveAllEqual:
		eq := "(" + x + " == subgroupBroadcastFirst(" + x + "))"
		if a[0].Type().Kind == ir.KVector {
			eq = "all" + eq
		}
		fs.def(in, "subgroupAll("+eq+")")
	case ir.WaveBallot:
		fs.def(in, "subgroupBallot("+x+")")
	case ir.WaveReadLaneAt:
		fs.def(in, "subgroupShuffle("+x+", "+v(1)+")")
	case ir.WaveReadFirst:
		fs.def(in, "subgroupBroadcastFirst("+x+")")
	case ir.WaveSum:
		fs.def(in, "subgroupAdd("+x+")")
	case ir.WaveProduct:
		fs.def(in, "subgroupMul("+x+")")
	case ir.WaveMin:
		fs.def(in, "subgroupMin("+x+")")
	case ir.WaveMax:
		fs.def(in, "subgroupMax("+x+")")
	case ir.WaveBitAnd:
		fs.def(in, "subgroupAnd("+x+")")
	case ir.WaveBitOr:
		fs.def(in, "subgroupOr("+x+")")
	case ir.WaveBitXor:
		fs.def(in, "subgroupXor("+x+")")
	case ir.WavePrefixSum:
		fs.def(in, "subgroupExclusiveAdd("+x+")")
	case ir.WavePrefixProduct:
		fs.def(in, "subgroupExclusiveMul("+x+")")
	case ir.WaveCountBits:
		fs.def(in, "subgroupAdd(u32("+x+"))")
	case ir.WavePrefixCountBits:
		fs.def(in, "subgroupExclusiveAdd(u32("+x+"))")
	case ir.QuadSwapX:
		fs.def(in, "quadSwapX("+x+")")
	case ir.QuadSwapY:
		fs.def(in, "quadSwapY("+x+")")
	case ir.QuadSwapDiagonal:
		fs.def(in, "quadSwapDiagonal("+x+")")
	case ir.QuadReadLaneAt:
		fs.def(in, "quadBroadcast("+x+", "+v(1)+")")
	default:
		e.fail("wave operation %s has no WGSL form", k)
	}
}

// inverseFn returns the name of a function that inverts a square f32 matrix, written on first use. The
// WGSL matrix of an HLSL matrix is its transpose, and the inverse of a transpose is the transpose of the
// inverse, so inverting the WGSL value gives the WGSL form of the HLSL inverse.
func (e *emitter) inverseFn(t *ir.Type) string {
	n := t.Rows
	ty := e.tname(t)
	key := "inv:" + ty
	if name, ok := e.helperSeen[key]; ok {
		return name
	}
	name := e.names.fresh("osh_inverse" + strconv.Itoa(n) + "x" + strconv.Itoa(n) + "_" + e.tname(t.Elem))
	e.helperSeen[key] = name
	var body string
	switch n {
	case 2:
		body = "  let d = m[0][0] * m[1][1] - m[0][1] * m[1][0];\n" +
			"  return " + ty + "(m[1][1], -m[0][1], -m[1][0], m[0][0]) * (1.0 / d);\n"
	case 3:
		body = "  let a = m[0];\n  let b = m[1];\n  let c = m[2];\n" +
			"  let r0 = cross(b, c);\n  let r1 = cross(c, a);\n  let r2 = cross(a, b);\n" +
			"  let d = dot(a, r0);\n" +
			"  return transpose(" + ty + "(r0, r1, r2)) * (1.0 / d);\n"
	default:
		body = inverse4Body(ty, e.tname(t.Elem))
	}
	e.helpers = append(e.helpers, "fn "+name+"(m: "+ty+") -> "+ty+" {\n"+body+"}\n")
	return name
}

// inverse4Body writes the inverse of a 4x4 matrix from cross products of its columns split into xyz and
// w parts (the adjugate over the determinant); r0..r3 are the rows of the inverse.
func inverse4Body(ty string, el string) string {
	v4 := "vec4<" + el + ">"
	return `  let a = m[0].xyz;
  let b = m[1].xyz;
  let c = m[2].xyz;
  let d = m[3].xyz;
  let x = m[0].w;
  let y = m[1].w;
  let z = m[2].w;
  let w = m[3].w;
  var s = cross(a, b);
  var t = cross(c, d);
  var u = a * y - b * x;
  var v = c * w - d * z;
  let id = 1.0 / (dot(s, v) + dot(t, u));
  s = s * id;
  t = t * id;
  u = u * id;
  v = v * id;
  let r0 = cross(b, v) + t * y;
  let r1 = cross(v, a) - t * x;
  let r2 = cross(d, u) + s * w;
  let r3 = cross(u, c) - s * z;
  return transpose(` + ty + `(` + v4 + `(r0, -dot(b, t)), ` + v4 + `(r1, dot(a, t)), ` + v4 + `(r2, -dot(d, s)), ` + v4 + `(r3, dot(c, s))));
`
}
