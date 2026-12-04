package oneshader

import (
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/shader"
)

// The IR cannot import shader, so it numbers stages itself; the two must agree because a stage converts by
// value.
func TestStageNumbering(t *testing.T) {
	pairs := []struct {
		ir ir.Stage
		sh shader.Stage
	}{{ir.StageVertex, shader.Vertex}, {ir.StageFragment, shader.Pixel}, {ir.StageCompute, shader.Compute}}
	for _, p := range pairs {
		if uint8(p.ir) != uint8(p.sh) || stageOf(p.ir) != p.sh {
			t.Errorf("ir stage %d is shader stage %d", p.ir, p.sh)
		}
	}
}

func TestTargetSpellings(t *testing.T) {
	for tg := Target(0); tg < shader.NumTargets; tg++ {
		back, ok := ParseTarget(tg.String())
		if !ok || back != tg {
			t.Errorf("%d: String %q parses to %d, %v", tg, tg.String(), back, ok)
		}
	}
	for _, bad := range []string{"", "SPIR-V", "SPIRV", "Msl", "glsl"} {
		if _, ok := ParseTarget(bad); ok {
			t.Errorf("ParseTarget(%q) succeeded", bad)
		}
	}
	if Target(shader.NumTargets).Valid() {
		t.Error("an out-of-range target is valid")
	}
}
