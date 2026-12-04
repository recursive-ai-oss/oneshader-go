package cli

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// gen must hand every target the debug options a plain compile gets: with -debug lines the MSL blob
// carries line directives naming the file relative to the project folder.
func TestGenDebugReachesMSL(t *testing.T) {
	wd, _ := os.Getwd()
	dir := t.TempDir()
	src := "[shader(\"compute\")] [numthreads(1,1,1)] void CSMain(uint3 id : SV_DispatchThreadID) {}\n"
	_ = os.Mkdir(filepath.Join(dir, "sub"), 0o755)
	if err := os.WriteFile(filepath.Join(dir, "sub", "k.hlsl"), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(dir); err != nil {
		t.Fatal(err)
	}
	defer os.Chdir(wd)
	out := filepath.Join(dir, "out")
	var stderr bytes.Buffer
	if code := Run([]string{"gen", "-pkg", "p", "-targets", "msl", "-debug", "lines", "-o", out, "sub/k.hlsl"}, Env{Stderr: &stderr}); code != 0 {
		t.Fatalf("exit %d: %s", code, stderr.String())
	}
	found := false
	ents, _ := os.ReadDir(out)
	for _, e := range ents {
		if strings.HasSuffix(e.Name(), ".metal") {
			b, _ := os.ReadFile(filepath.Join(out, e.Name()))
			found = true
			if !strings.Contains(string(b), "#line") || !strings.Contains(string(b), `"k.hlsl"`) {
				t.Errorf("%s has no #line directive naming k.hlsl without its folder:\n%s", e.Name(), b)
			}
		}
	}
	if !found {
		t.Fatalf("no .metal blob in %v", ents)
	}
}
