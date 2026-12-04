package cli

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestExpandInputs(t *testing.T) {
	dir := t.TempDir()
	for _, f := range []string{"b.hlsl", "a.hlsl", "c.txt", "sub/d.hlsl", "sub/deep/e.hlsl"} {
		p := filepath.Join(dir, filepath.FromSlash(f))
		os.MkdirAll(filepath.Dir(p), 0o755)
		os.WriteFile(p, []byte("x"), 0o644)
	}
	rel := func(ss []string) []string {
		var out []string
		for _, s := range ss {
			r, _ := filepath.Rel(dir, s)
			out = append(out, filepath.ToSlash(r))
		}
		return out
	}
	got, err := expandInputs([]string{filepath.Join(dir, "*.hlsl"), "missing.hlsl"})
	if err != nil || !reflect.DeepEqual(rel(got[:2]), []string{"a.hlsl", "b.hlsl"}) || got[2] != "missing.hlsl" {
		t.Fatalf("got %v, %v", got, err)
	}
	got, err = expandInputs([]string{filepath.ToSlash(dir) + "/**/*.hlsl"})
	if err != nil || !reflect.DeepEqual(rel(got), []string{"a.hlsl", "b.hlsl", "sub/d.hlsl", "sub/deep/e.hlsl"}) {
		t.Fatalf("got %v, %v", rel(got), err)
	}
	if _, err = expandInputs([]string{filepath.Join(dir, "*.nope")}); err == nil || !strings.Contains(err.Error(), "OSH0003") {
		t.Fatalf("no match should be OSH0003: %v", err)
	}
}

func TestGenWithPattern(t *testing.T) {
	dir := t.TempDir()
	const cs = "[shader(\"compute\")] [numthreads(1,1,1)] void CS() { }\n"
	os.WriteFile(filepath.Join(dir, "one.hlsl"), []byte(cs), 0o644)
	os.WriteFile(filepath.Join(dir, "two.hlsl"), []byte(cs), 0o644)
	out := t.TempDir()
	var stderr bytes.Buffer
	code := Run([]string{"gen", "-pkg", "p", "-o", out, filepath.Join(dir, "*.hlsl")}, Env{Stderr: &stderr})
	if code != 0 {
		t.Fatalf("exit %d: %s", code, stderr.String())
	}
	for _, f := range []string{"one_shader.go", "two_shader.go"} {
		if _, err := os.Stat(filepath.Join(out, f)); err != nil {
			t.Fatal(err)
		}
	}
}

// An interrupt (a cancelled Env.Context) ends both modes with the failure code and writes nothing.
func TestInterruptedCompile(t *testing.T) {
	dir := t.TempDir()
	in := filepath.Join(dir, "a.hlsl")
	os.WriteFile(in, []byte("[shader(\"compute\")] [numthreads(1,1,1)] void CS() { }\n"), 0o644)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	for _, args := range [][]string{{"gen", "-pkg", "p", "-o", dir, in}, {"-T", "cs_6_0", "-E", "CS", "-Fo", filepath.Join(dir, "o.spv"), in}} {
		var stderr bytes.Buffer
		if code := Run(args, Env{Stderr: &stderr, Context: ctx}); code != ExitFailed || !strings.Contains(stderr.String(), "interrupted") {
			t.Fatalf("%v: exit %d: %s", args[0], code, stderr.String())
		}
	}
	for _, f := range []string{"a_shader.go", "o.spv"} {
		if _, err := os.Stat(filepath.Join(dir, f)); err == nil {
			t.Fatalf("%s was written", f)
		}
	}
}
