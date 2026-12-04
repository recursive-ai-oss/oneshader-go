package msl_test

import (
	"regexp"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader"
)

const fallThroughHLSL = `
RWStructuredBuffer<uint> Out;
uint Fall(uint op, uint x)
{
    uint r = x;
    switch (op)
    {
    case 0:
        r += 1;
    case 1:
        r *= 3;
        break;
    default:
        r ^= 0x55;
    case 3:
        r += 100;
        break;
    }
    return r;
}
[shader("compute")] [numthreads(1, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) { Out[id.x] = Fall(id.x % 4, id.x * 7 + 3); }
`

// A case entered by falling through from the case above must not start with the copies of the jump from the
// switch: they would overwrite the value the case above left (op 0 must compute (x+1)*3, not x*3).
func TestSwitchFallThroughKeepsPhiValues(t *testing.T) {
	res, _ := oneshader.Compile([]byte(fallThroughHLSL), oneshader.WithName("f.hlsl"), oneshader.WithTargets(oneshader.TargetMSL),
		oneshader.WithOptimize(true))
	if res == nil || !res.Success() || len(res.Blobs) == 0 {
		t.Fatalf("compile failed: %+v", res)
	}
	text := string(res.Blobs[0].Data)
	sw := strings.Index(text, "switch (")
	if sw < 0 {
		t.Fatalf("no switch in\n%s", text)
	}
	copyLine := regexp.MustCompile(`^\s*\w+ = \w+;$`)
	lines := strings.Split(text[sw:], "\n")
	for i, l := range lines {
		if !strings.HasPrefix(strings.TrimSpace(l), "case ") || i+2 >= len(lines) {
			continue
		}
		// the first statement after "case N:" and "{"
		j := i + 1
		for j < len(lines) && (strings.HasPrefix(strings.TrimSpace(lines[j]), "case ") || strings.TrimSpace(lines[j]) == "{" || strings.TrimSpace(lines[j]) == "default:") {
			j++
		}
		if j < len(lines) && copyLine.MatchString(lines[j]) {
			t.Errorf("a case starts with a plain copy %q:\n%s", strings.TrimSpace(lines[j]), text[sw:])
			return
		}
	}
}
