package oneshader

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

const dxilSelectSample = `
StructuredBuffer<uint> A : register(t0);
Texture2D<float4> T0 : register(t2);
Texture2D<float4> T1 : register(t3);
Texture2D<float4> T2 : register(t4);
StructuredBuffer<uint> Sel : register(t7);
RWStructuredBuffer<float4> Out : register(u8);
[shader("compute")] [numthreads(16, 1, 1)]
void main(uint t : SV_GroupIndex)
{
    uint c = Sel[t];
    Texture2D<float4> tex = T0;
    if (c & 2) { tex = T1; if (c & 4) tex = T2; }
    Out[t] = tex.Load(int3(t & 3, t >> 2, 0));
}
`

// A resource variable assigned on some paths only leaves a flag that is not set on the others. The flag reads as false
// there: an undefined value feeding a branch condition made WARP remove the device.
func TestDXILUndefinedValuesAreZero(t *testing.T) {
	dir := os.Getenv("ONESHADER_DXC")
	if dir == "" {
		t.Skip("ONESHADER_DXC is not set")
	}
	res, err := Compile([]byte(dxilSelectSample), WithName("s.hlsl"), WithTargets(TargetDXIL))
	if err != nil {
		t.Fatal(err)
	}
	b, _ := res.Find("main", TargetDXIL)
	file := filepath.Join(t.TempDir(), "s.dxil")
	if err := os.WriteFile(file, b.Data, 0o644); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(filepath.Join(dir, "bin", "dxc"), "-dumpbin", file)
	cmd.Env = append(os.Environ(), "LD_LIBRARY_PATH="+filepath.Join(dir, "lib"))
	out, err := cmd.Output()
	if err != nil {
		t.Fatal(err)
	}
	for _, l := range strings.Split(string(out), "\n") {
		if strings.Contains(l, "= phi") && strings.Contains(l, "undef") {
			t.Errorf("a phi has an undef incoming value: %s", strings.TrimSpace(l))
		}
	}
}
