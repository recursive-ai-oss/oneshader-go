package dxil

import (
	"math"
	"math/rand"
	"testing"
)

// evalF32 evaluates the straight-line float32 code the inverse lowering builds: constants, arguments bound in env,
// binary operations, comparisons, selects and the absolute-value operation. Every operation rounds to float32.
func evalF32(t *testing.T, v lval, env map[lval]float32, memo map[lval]float64) float64 {
	t.Helper()
	if r, ok := memo[v]; ok {
		return r
	}
	var r float64
	switch v := v.(type) {
	case *lconst:
		if v.k == cFloat {
			r = float64(math.Float32frombits(uint32(v.bits)))
		} else {
			r = float64(int64(v.bits))
		}
	case *larg:
		r = float64(env[v])
	case *linst:
		ev := func(i int) float64 { return evalF32(t, v.ops[i], env, memo) }
		switch v.k {
		case kBin:
			a, b := ev(0), ev(1)
			switch v.sub {
			case bAdd:
				r = float64(float32(a + b))
			case bSub:
				r = float64(float32(a - b))
			case bMul:
				r = float64(float32(float32(a) * float32(b)))
			case bSDiv:
				r = float64(float32(a / b))
			default:
				t.Fatalf("binary operation %d", v.sub)
			}
		case kCmp:
			a, b := ev(0), ev(1)
			var ok bool
			switch v.sub {
			case pFOGT:
				ok = a > b
			case pEQ:
				ok = a == b
			default:
				t.Fatalf("comparison %d", v.sub)
			}
			if ok {
				r = 1
			}
		case kSelect:
			if ev(0) != 0 {
				r = ev(1)
			} else {
				r = ev(2)
			}
		case kCall:
			if v.callee.name == "dx.op.unary.f32" && v.ops[0].(*lconst).bits == opFAbs {
				r = math.Abs(ev(1))
			} else {
				t.Fatalf("call %s", v.callee.name)
			}
		default:
			t.Fatalf("instruction kind %d", v.k)
		}
	default:
		t.Fatalf("value %T", v)
	}
	memo[v] = r
	return r
}

// inverse64 is the reference: Gauss-Jordan elimination with partial pivoting in float64.
func inverse64(m []float64, n int) []float64 {
	a := append([]float64(nil), m...)
	b := make([]float64, n*n)
	for i := 0; i < n; i++ {
		b[i*n+i] = 1
	}
	for c := 0; c < n; c++ {
		p := c
		for r := c + 1; r < n; r++ {
			if math.Abs(a[r*n+c]) > math.Abs(a[p*n+c]) {
				p = r
			}
		}
		for j := 0; j < n; j++ {
			a[c*n+j], a[p*n+j] = a[p*n+j], a[c*n+j]
			b[c*n+j], b[p*n+j] = b[p*n+j], b[c*n+j]
		}
		d := a[c*n+c]
		for j := 0; j < n; j++ {
			a[c*n+j] /= d
			b[c*n+j] /= d
		}
		for r := 0; r < n; r++ {
			if r == c {
				continue
			}
			f := a[r*n+c]
			for j := 0; j < n; j++ {
				a[r*n+j] -= f * a[c*n+j]
				b[r*n+j] -= f * b[c*n+j]
			}
		}
	}
	return b
}

// TestInverseAbove4x4 checks the elimination the lowering emits for 5x5 to 8x8 matrices against a float64 reference,
// element by element, including matrices whose diagonal is zero so that the row swaps matter.
func TestInverseAbove4x4(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for _, n := range []int{5, 6, 7, 8} {
		for trial := 0; trial < 6; trial++ {
			vals := make([]float64, n*n)
			for i := range vals {
				vals[i] = float64(float32(rng.Float64()*2 - 1))
			}
			switch trial {
			case 0: // diagonally dominant
				for i := 0; i < n; i++ {
					vals[i*n+i] += float64(n)
				}
			case 1: // a zero diagonal: the pivot rows decide
				for i := 0; i < n; i++ {
					vals[i*n+i] = 0
					vals[i*n+(i+1)%n] += 3
				}
			case 2: // a permutation matrix
				for i := range vals {
					vals[i] = 0
				}
				for i := 0; i < n; i++ {
					vals[i*n+(i*3+1)%n] = 1
				}
				if n%3 == 0 {
					continue
				}
			}
			x := &fx{b: newLBuild(), cur: &lblock{}}
			f32 := x.b.tt.f32
			env := map[lval]float32{}
			in := make([]lval, n*n)
			for i := range in {
				a := &larg{t: f32}
				env[a] = float32(vals[i])
				in[i] = a
			}
			out := x.inverseElim(in, n)
			ref := inverse64(vals, n)
			memo := map[lval]float64{}
			for i, o := range out {
				got := evalF32(t, o, env, memo)
				if d := math.Abs(got - ref[i]); d > 1e-3*(1+math.Abs(ref[i])) {
					t.Fatalf("%dx%d trial %d element %d: got %g, want %g", n, n, trial, i, got, ref[i])
				}
			}
		}
	}
}
