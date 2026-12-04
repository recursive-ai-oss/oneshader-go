package oneshader

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

const dxilPreciseSample = `
StructuredBuffer<float> inp : register(t1);
RWStructuredBuffer<float> outp : register(u0);
[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
    float d = inp[0], s = inp[1];
    int e = (int)inp[2];
    precise float m = float(e) * d;
    precise float r = m + s;
    outp[0] = r;
    float q = float(e + 1) * d + s;
    outp[1] = q;
}
`

// The DXIL spec ("Precise qualifier"): a non-precise floating-point operation carries the `fast` flags and may be
// refactored or fused by the driver; a precise one carries none. Without the distinction a driver may contract the
// precise multiply and add into one fused operation and round once instead of twice.
func TestDXILPreciseFlags(t *testing.T) {
	dir := os.Getenv("ONESHADER_DXC")
	if dir == "" {
		t.Skip("ONESHADER_DXC is not set")
	}
	res, err := Compile([]byte(dxilPreciseSample), WithName("p.hlsl"), WithTargets(TargetDXIL))
	if err != nil {
		t.Fatal(err)
	}
	b, _ := res.Find("main", TargetDXIL)
	if msg := dxilCheck(t, b.Data); msg != "" {
		t.Fatalf("validator: %s", msg)
	}
	file := filepath.Join(t.TempDir(), "p.dxil")
	if err := os.WriteFile(file, b.Data, 0o644); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(filepath.Join(dir, "bin", "dxc"), "-dumpbin", file)
	cmd.Env = append(os.Environ(), "LD_LIBRARY_PATH="+filepath.Join(dir, "lib"))
	out, err := cmd.Output()
	if err != nil {
		t.Fatal(err)
	}
	var plain, fast int
	for _, l := range strings.Split(string(out), "\n") {
		switch {
		case strings.Contains(l, "= fmul float") || strings.Contains(l, "= fadd float"):
			plain++
		case strings.Contains(l, "= fmul fast float") || strings.Contains(l, "= fadd fast float"):
			fast++
		}
	}
	if plain != 2 || fast != 2 {
		t.Errorf("want the precise multiply and add plain and the other pair fast, got %d plain and %d fast:\n%s", plain, fast, out)
	}
}
