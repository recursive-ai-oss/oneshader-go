package cli

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The checked-in example must be what "oneshader gen" writes today: a fresh go generate gives no diff.
func TestExampleIsUpToDate(t *testing.T) {
	wd, _ := os.Getwd()
	dir := filepath.Join("..", "..", "examples", "particles")
	if err := os.Chdir(dir); err != nil {
		t.Fatal(err)
	}
	defer os.Chdir(wd)
	out := t.TempDir()
	var stderr bytes.Buffer
	code := Run([]string{"gen", "-pkg", "particles", "-targets", "spirv,wgsl", "-layout-checks", "test", "-o", out, "particles.hlsl", "sprite.hlsl"}, Env{Stderr: &stderr})
	if code != 0 {
		t.Fatalf("exit %d: %s", code, stderr.String())
	}
	files, _ := os.ReadDir(out)
	if len(files) == 0 {
		t.Fatal("nothing generated")
	}
	for _, f := range files {
		want, err := os.ReadFile(f.Name())
		if err != nil {
			t.Errorf("%s is generated but not checked in; run go generate in examples/particles", f.Name())
			continue
		}
		switch filepath.Ext(f.Name()) {
		case ".spv", ".wgsl", ".metal", ".ir":
			// Compiler blobs change with the compiler; their presence and the Go source that embeds them are what is checked.
			continue
		}
		got, _ := os.ReadFile(filepath.Join(out, f.Name()))
		if !bytes.Equal(got, want) {
			t.Errorf("%s differs from a fresh generate; run go generate in examples/particles", f.Name())
		}
	}
}

func TestCompileArgs(t *testing.T) {
	ok := [][]string{
		{"-T", "cs_6_0", "-E", "CSMain", "a.hlsl", "-Fo", "o.spv"},
		{"-Tps_6_0", "-EPSMain", "-DX=1", "-D", "Y", "-Idir", "-I", "dir2", "-Foo.spv", "a.hlsl"},
		{"--all-entries", "--target", "spirv", "--target=wgsl", "a.hlsl"},
		{"-HV", "2021", "-Zpr", "-O3", "-WX", "-enable-16bit-types", "a.hlsl"},
		{"-fvk-bind-resource-heap", "4", "2", "a.hlsl"},
		{"--target", "dxil", "-fdxil-shader-model", "5", "a.hlsl"},
		{"--target", "dxil", "-fdxil-shader-model=6", "a.hlsl"},
		{"-fspv-target-env=vulkan1.3", "-fspv-debug=vulkan-with-source", "a.hlsl"},
	}
	for _, a := range ok {
		if _, err := parseCompileArgs(a); err != nil {
			t.Errorf("%v: %v", a, err)
		}
	}
	bad := map[string]string{
		"-T":                              "-T",
		"-T gs_6_0 a.hlsl":                "gs_6_0",
		"-T zz_6_0 a.hlsl":                "zz_6_0",
		"-HV 2016 a.hlsl":                 "2016",
		"-fvk-invert-y a.hlsl":            "-fvk-invert-y",
		"-Fh x.h a.hlsl":                  "-Fh",
		"--bogus a.hlsl":                  "--bogus",
		"a.hlsl b.hlsl":                   "b.hlsl",
		"--target hlsl a.hlsl":            "hlsl",
		"--all-entries -T cs_6_0 a.hlsl":  "--all-entries",
		"-fspv-target-env=vulkan1.1 a.hl": "vulkan1.1",
		"-T cs_6_0":                       "input",
		"-fdxil-shader-model 9 a.hlsl":    "-fdxil-shader-model",
		"-fdxil-shader-model x a.hlsl":    "-fdxil-shader-model",
	}
	for args, want := range bad {
		_, err := parseCompileArgs(strings.Fields(args))
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%q: error %v does not mention %q", args, err, want)
		}
	}
}

// FuzzCommandArgs feeds arbitrary words to the command-line parser: it must return an answer or an error, never panic,
// and an accepted command line names an input file.
func FuzzCommandArgs(f *testing.F) {
	f.Add("-T\x00cs_6_0\x00-E\x00CSMain\x00a.hlsl\x00-Fo\x00o.spv")
	f.Add("--target\x00msl\x00-DA=1\x00-I\x00x\x00a.hlsl")
	f.Add("-fvk-bind-resource-heap\x004\x002\x00a.hlsl")
	f.Add("-HV\x00202x\x00-Zpr\x00-")
	f.Fuzz(func(t *testing.T, s string) {
		c, err := parseCompileArgs(strings.Split(s, "\x00"))
		if err == nil && c.input == "" && !c.help && !c.version {
			t.Fatalf("accepted %q without an input file", s)
		}
	})
}
