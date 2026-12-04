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
var refused = map[string]struct{ why, message string }{
	"coop_matrix":    {"cooperative matrices", "no portable DXIL form: shader model 6.6"},
	"double_sqrt":    {"double-precision square root", "double"},
	"num_workgroups": {"the workgroup count", "has no DXIL instruction in shader model 6.6"},
}

func TestModules(t *testing.T) {
	for _, c := range modCases {
		t.Run(c.name, func(t *testing.T) {
			m := c.build(newTB(t))
			data, err := emitOne(m, dxil.Options{Enable16BitTypes: true})
			if why, ok := refused[c.name]; ok {
				if !errors.Is(err, dxil.ErrUnsupported) {
					t.Fatalf("expected a refusal (%s), got %v", why.why, err)
				}
				if !strings.Contains(err.Error(), why.message) {
					t.Errorf("the refusal for %s does not say why (want %q): %v", why.why, why.message, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			again, err := emitOne(c.build(newTB(t)), dxil.Options{Enable16BitTypes: true})
			if err != nil || !bytes.Equal(data, again) {
				t.Fatalf("output is not deterministic (%v)", err)
			}
			validate(t, c.name, data)
			// The same module at shader model 6.6, where every resource handle comes from
			// CreateHandleFromBinding and AnnotateHandle.
			sm66, err := emitOne(c.build(newTB(t)), dxil.Options{Enable16BitTypes: true, ShaderModel: 6})
			if err != nil {
				t.Fatalf("shader model 6.6: %v", err)
			}
			validate(t, c.name+"_sm66", sm66)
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
	"intrinsics":          "0da4ab51c0d14085",
	"matrices":            "6d294c0aaf5bd41f",
	"pixel_textures":      "7bfabc509ba6bf7d",
	"spec_constants":      "43ed838bf6bb9872",
	"types_16_64":         "fd5321a8693f0d8b",
	"vertex_cbuffer_push": "ec86c8b55e6bee23",
	"wave_ops":            "120c0015dc897978",
}

var _ = ir.OpAdd

// TestInverseEliminationModule runs every hand-built module that inverts a matrix with the elimination in place of
// the cofactors and has the validator check the containers.
func TestInverseEliminationModule(t *testing.T) {
	defer dxil.SetInverseCofactorMax(dxil.SetInverseCofactorMax(1))
	n := 0
	for _, c := range modCases {
		if c.name != "matrices" {
			continue
		}
		n++
		data, err := emitOne(c.build(newTB(t)), dxil.Options{})
		if err != nil {
			t.Fatal(err)
		}
		validate(t, "inverse_elimination", data)
	}
	if n != 1 {
		t.Fatalf("matrices module not found")
	}
}

// TestConstantBufferLoadsAreRows checks, when ONESHADER_DXC names a DXC directory, that no module reads a constant buffer with the
// byte-offset instruction: some drivers fault on it, and every access the shared layout needs is a row load plus a lane choice.
func TestConstantBufferLoadsAreRows(t *testing.T) {
	dir := os.Getenv("ONESHADER_DXC")
	if dir == "" {
		t.Skip("ONESHADER_DXC is not set")
	}
	for _, c := range modCases {
		if _, skip := refused[c.name]; skip {
			continue
		}
		data, err := emitOne(c.build(newTB(t)), dxil.Options{Enable16BitTypes: true})
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		file := filepath.Join(t.TempDir(), "shader.dxil")
		if err := os.WriteFile(file, data, 0o644); err != nil {
			t.Fatal(err)
		}
		cmd := exec.Command(filepath.Join(dir, "bin", "dxc"), "-dumpbin", file)
		cmd.Env = append(os.Environ(), "LD_LIBRARY_PATH="+filepath.Join(dir, "lib"))
		out, err := cmd.Output()
		if err != nil {
			t.Fatalf("%s: dxc -dumpbin: %v", c.name, err)
		}
		if bytes.Contains(out, []byte("@dx.op.cbufferLoad.")) {
			t.Errorf("%s reads a constant buffer with dx.op.cbufferLoad", c.name)
		}
	}
}

// TestUnusedLoadsAreDropped checks, when ONESHADER_DXC names a DXC directory, that the loads of members nobody reads are not emitted.
func TestUnusedLoadsAreDropped(t *testing.T) {
	dir := os.Getenv("ONESHADER_DXC")
	if dir == "" {
		t.Skip("ONESHADER_DXC is not set")
	}
	for _, c := range modCases {
		if c.name != "struct_copy_dead_loads" {
			continue
		}
		data, err := emitOne(c.build(newTB(t)), dxil.Options{Enable16BitTypes: true})
		if err != nil {
			t.Fatal(err)
		}
		file := filepath.Join(t.TempDir(), "shader.dxil")
		if err := os.WriteFile(file, data, 0o644); err != nil {
			t.Fatal(err)
		}
		cmd := exec.Command(filepath.Join(dir, "bin", "dxc"), "-dumpbin", file)
		cmd.Env = append(os.Environ(), "LD_LIBRARY_PATH="+filepath.Join(dir, "lib"))
		out, err := cmd.Output()
		if err != nil {
			t.Fatal(err)
		}
		if n := bytes.Count(out, []byte("= call %dx.types.ResRet.f32 @dx.op.bufferLoad.f32")); n != 1 {
			t.Errorf("%d buffer loads, want 1 (the member that is used)", n)
		}
	}
}

// emitOne emits a module with one entry point and returns its container.
func emitOne(m *ir.Module, o dxil.Options) ([]byte, error) {
	r, err := dxil.Emit(m, o)
	if err != nil {
		return nil, err
	}
	if len(r.Entries) != 1 {
		return nil, errors.New("not one entry point")
	}
	return r.Entries[0].Data, nil
}
