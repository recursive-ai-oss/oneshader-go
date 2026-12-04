package wgsl

import (
	"math"
	"math/rand"
	"strings"
	"testing"
)

type v3 [3]float64

func (a v3) cross(b v3) v3 {
	return v3{a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]}
}
func (a v3) dot(b v3) float64   { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }
func (a v3) scale(k float64) v3 { return v3{a[0] * k, a[1] * k, a[2] * k} }
func (a v3) add(b v3) v3        { return v3{a[0] + b[0], a[1] + b[1], a[2] + b[2]} }
func (a v3) sub(b v3) v3        { return v3{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }

// inverse4Formula is inverse4Body's arithmetic, statement for statement, on columns m[0..3] of a column-major
// matrix; it returns the inverse as rows.
func inverse4Formula(m [4][4]float64) (rows [4][4]float64) {
	a, b, c, d := v3{m[0][0], m[0][1], m[0][2]}, v3{m[1][0], m[1][1], m[1][2]}, v3{m[2][0], m[2][1], m[2][2]}, v3{m[3][0], m[3][1], m[3][2]}
	x, y, z, w := m[0][3], m[1][3], m[2][3], m[3][3]
	s, t := a.cross(b), c.cross(d)
	u, v := a.scale(y).sub(b.scale(x)), c.scale(w).sub(d.scale(z))
	id := 1 / (s.dot(v) + t.dot(u))
	s, t, u, v = s.scale(id), t.scale(id), u.scale(id), v.scale(id)
	r0 := b.cross(v).add(t.scale(y))
	r1 := v.cross(a).sub(t.scale(x))
	r2 := d.cross(u).add(s.scale(w))
	r3 := u.cross(c).sub(s.scale(z))
	return [4][4]float64{{r0[0], r0[1], r0[2], -b.dot(t)}, {r1[0], r1[1], r1[2], a.dot(t)}, {r2[0], r2[1], r2[2], -d.dot(s)}, {r3[0], r3[1], r3[2], c.dot(s)}}
}

// TestInverse4 checks the emitted formula numerically: M times the result is the identity for random matrices.
// The statements above mirror the helper text; the text test below pins that the helper still has them.
func TestInverse4(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	worst := 0.0
	for n := 0; n < 2000; n++ {
		var m [4][4]float64 // m[col][row]
		for i := range m {
			for j := range m[i] {
				m[i][j] = rng.Float64()*4 - 2
			}
		}
		if n%2 == 0 { // affine-like: last row 0 0 0 1
			for i := 0; i < 3; i++ {
				m[i][3] = 0
			}
			m[3][3] = 1
		}
		inv := inverse4Formula(m)
		for r := 0; r < 4; r++ {
			for c := 0; c < 4; c++ {
				var sum float64 // (inv * M)[r][c] = sum_k inv[r][k] * M[k][c] with M[k][c] = m[c][k]
				for k := 0; k < 4; k++ {
					sum += inv[r][k] * m[c][k]
				}
				want := 0.0
				if r == c {
					want = 1
				}
				worst = math.Max(worst, math.Abs(sum-want))
			}
		}
	}
	if worst > 1e-8 {
		t.Fatalf("worst identity error %g", worst)
	}
}

func TestInverse4TextMatchesFormula(t *testing.T) {
	body := inverse4Body("mat4x4<f32>", "f32")
	for _, s := range []string{"var s = cross(a, b);", "var t = cross(c, d);", "var u = a * y - b * x;", "var v = c * w - d * z;",
		"let id = 1.0 / (dot(s, v) + dot(t, u));", "let r0 = cross(b, v) + t * y;", "let r1 = cross(v, a) - t * x;",
		"let r2 = cross(d, u) + s * w;", "let r3 = cross(u, c) - s * z;", "vec4<f32>(r0, -dot(b, t))", "vec4<f32>(r1, dot(a, t))",
		"vec4<f32>(r2, -dot(d, s))", "vec4<f32>(r3, dot(c, s))"} {
		if !strings.Contains(body, s) {
			t.Errorf("helper lacks %q", s)
		}
	}
}
