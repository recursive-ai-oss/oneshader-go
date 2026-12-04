package dxil_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/dxil"
	"recursiveai.org/go/oneshader/ir"
)

// validate runs the DXIL validator on data when ONESHADER_DXC names a directory holding bin/dxv and lib/.
func validate(t testing.TB, name string, data []byte) {
	t.Helper()
	dir := os.Getenv("ONESHADER_DXC")
	if dir == "" {
		return
	}
	file := filepath.Join(t.TempDir(), "shader.dxil")
	if err := os.WriteFile(file, data, 0o644); err != nil {
		t.Fatal(err)
	}
	if out := os.Getenv("DXIL_OUT"); out != "" {
		_ = os.WriteFile(filepath.Join(out, name+".dxil"), data, 0o644)
	}
	cmd := exec.Command(filepath.Join(dir, "bin", "dxv"), file)
	cmd.Env = append(os.Environ(), "LD_LIBRARY_PATH="+filepath.Join(dir, "lib"))
	var buf bytes.Buffer
	cmd.Stdout, cmd.Stderr = &buf, &buf
	if err := cmd.Run(); err != nil || !strings.Contains(buf.String(), "Validation succeeded") {
		t.Errorf("dxv rejected %s: %v\n%s", name, err, firstLines(buf.String(), 12))
	}
}

func firstLines(s string, n int) string {
	l := strings.SplitN(s, "\n", n+1)
	if len(l) > n {
		l = l[:n]
	}
	return strings.Join(l, "\n")
}

// refused lists modules DXIL cannot express, with the reason.
var refused = map[string]string{
	"coop_matrix": "cooperative matrices",
	"double_sqrt": "double-precision square root",
}

func TestModules(t *testing.T) {
	for _, c := range modCases {
		t.Run(c.name, func(t *testing.T) {
			m := c.build(newTB(t))
			data, err := dxil.Emit(m, dxil.Options{Enable16: true})
			if why, ok := refused[c.name]; ok {
				if !errors.Is(err, dxil.ErrUnsupported) {
					t.Fatalf("expected a refusal (%s), got %v", why, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			again, err := dxil.Emit(c.build(newTB(t)), dxil.Options{Enable16: true})
			if err != nil || !bytes.Equal(data, again) {
				t.Fatalf("output is not deterministic (%v)", err)
			}
			validate(t, c.name, data)
			sum := sha256.Sum256(data)
			if want, ok := golden[c.name]; ok && want != hex.EncodeToString(sum[:8]) {
				t.Errorf("hash %s, golden %s", hex.EncodeToString(sum[:8]), want)
			}
		})
	}
}

// golden holds the leading bytes of each module's SHA-256; it changes with the emitter.
var golden = map[string]string{
	"aggregate_copy":      "3e6e262e456e2122",
	"calls_and_depth":     "5fbd889f1bc1ce03",
	"compute_structured":  "5bfaaeb062e22e0a",
	"control_flow":        "7fc8da8955b54084",
	"descriptors_atomics": "b4d0a7c9482a04fa",
	"dot4_packed":         "5b7d527ea5fc3db8",
	"intrinsics":          "2be3946ffe5f1711",
	"matrices":            "8cf9b3d9049b0d69",
	"pixel_textures":      "c7d707162a6f5235",
	"spec_constants":      "43ed838bf6bb9872",
	"types_16_64":         "b62eb532bc466b9b",
	"vertex_cbuffer_push": "ec86c8b55e6bee23",
	"wave_ops":            "0bb32c00ba9e264c",
}

var _ = ir.OpAdd
