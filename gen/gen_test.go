package gen_test

import (
	"bytes"
	"errors"
	"go/parser"
	"go/token"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader"
	"recursiveai.org/go/oneshader/gen"
)

const testShader = `
cbuffer C : register(b0) { float3 a; float b; float w[2]; float2x3 m; };
struct E { float4 v; uint k; };
RWStructuredBuffer<E> Out : register(u1);
[[vk::push_constant]] ConstantBuffer<E> P;
[shader("compute")] [numthreads(8, 1, 1)]
void CS(uint3 id : SV_DispatchThreadID) { E e; e.v = float4(a, b + w[1] + m[1][2]); e.k = P.k; Out[id.x] = e; }
`

func compile(t *testing.T, defs ...string) *oneshader.Result {
	t.Helper()
	opts := []oneshader.Option{oneshader.WithName("shaders/test.hlsl"), oneshader.WithTargets(oneshader.TargetSPIRV, oneshader.TargetWGSL)}
	for _, d := range defs {
		opts = append(opts, oneshader.WithDefine(d, "1"))
	}
	res, err := oneshader.Compile([]byte(testShader), opts...)
	if err != nil {
		t.Fatal(err)
	}
	return res
}

func TestFilesAreDeterministicGoSource(t *testing.T) {
	res := compile(t)
	a, err := gen.Files(res, gen.Options{Package: "p"})
	if err != nil {
		t.Fatal(err)
	}
	b, _ := gen.Files(compile(t), gen.Options{Package: "p"})
	if len(a) != len(b) {
		t.Fatalf("%d files, then %d", len(a), len(b))
	}
	for i := range a {
		if a[i].Name != b[i].Name || !bytes.Equal(a[i].Data, b[i].Data) {
			t.Errorf("%s differs between two runs", a[i].Name)
		}
	}
	if a[0].Name != "test_shader.go" || a[1].Name != "test_shader_layout.go" {
		t.Errorf("file names %q, %q", a[0].Name, a[1].Name)
	}
	fset := token.NewFileSet()
	for _, f := range a[:2] {
		if _, err := parser.ParseFile(fset, f.Name, f.Data, 0); err != nil {
			t.Errorf("%s does not parse: %v", f.Name, err)
		}
		if imports := strings.Contains(string(f.Data), `"unsafe"`); imports != (f.Name == "test_shader_layout.go") {
			t.Errorf("%s: imports unsafe = %v; only the layout checks may", f.Name, imports)
		}
	}
	src := string(a[0].Data)
	for _, want := range []string{"type TestC struct", "const TestCSize = 96", "type TestPushConstants struct", "var TestCS = &shader.Entry{",
		"[3]uint32{8, 1, 1}", "var TestOutBinding = shader.Resource{Name: \"Out\""} {
		if !strings.Contains(src, want) {
			t.Errorf("source lacks %q", want)
		}
	}
}

func TestUnexportedNames(t *testing.T) {
	fs, err := gen.Files(compile(t), gen.Options{Package: "p", Unexported: true})
	if err != nil {
		t.Fatal(err)
	}
	src := string(fs[0].Data)
	if !strings.Contains(src, "type testC struct") || !strings.Contains(src, "var testCS = ") || strings.Contains(src, "var TestCS") {
		t.Errorf("identifiers are not unexported:\n%.600s", src)
	}
}

func TestVariants(t *testing.T) {
	axes, err := gen.ParseAxes("A,MODE=X|Y")
	if err != nil {
		t.Fatal(err)
	}
	combos, err := gen.Expand(axes, 0)
	if err != nil {
		t.Fatal(err)
	}
	names := []string{"AOff_ModeX", "AOff_ModeY", "AOn_ModeX", "AOn_ModeY"}
	var v gen.Variants
	v.Axes = axes
	for i, c := range combos {
		if c.Name != names[i] {
			t.Errorf("variant %d is %s, want %s", i, c.Name, names[i])
		}
		v.Items = append(v.Items, gen.Variant{Name: c.Name, Defines: c.Defines, Values: c.Values, Result: compile(t)})
	}
	fs, err := gen.Files(nil, gen.Options{Package: "p", Variants: &v})
	if err != nil {
		t.Fatal(err)
	}
	src := string(fs[0].Data)
	for _, want := range []string{"type TestKey struct", "func TestLookup(k TestKey)", "type TestModeValue uint8", "TestModeY"} {
		if !strings.Contains(src, want) {
			t.Errorf("variant source lacks %q", want)
		}
	}
	if _, err := parser.ParseFile(token.NewFileSet(), "v.go", fs[0].Data, 0); err != nil {
		t.Errorf("does not parse: %v", err)
	}
}

func TestAxesErrors(t *testing.T) {
	for _, s := range []string{"", "M=A|B C", "M=", "A,A"} {
		if _, err := gen.ParseAxes(s); err == nil {
			t.Errorf("ParseAxes(%q) accepted", s)
		} else if e, ok := err.(*gen.Error); !ok || e.Code != gen.CodeBadAxes {
			t.Errorf("ParseAxes(%q): %v", s, err)
		}
	}
	axes, _ := gen.ParseAxes("A,B,C,D,E,F,G")
	if _, err := gen.Expand(axes, 0); err == nil || !strings.Contains(err.Error(), string(gen.CodeTooManyVariants)) {
		t.Errorf("128 variants against the default limit of 64: %v", err)
	}
	if _, err := gen.Expand(axes, 128); err != nil {
		t.Errorf("limit raised to 128: %v", err)
	}
}

func TestDXILTarget(t *testing.T) {
	res, err := oneshader.Compile([]byte(strings.Replace(testShader, "m[1][2]", "m._m12", 1)), oneshader.WithName("shaders/test.hlsl"),
		oneshader.WithTargets(oneshader.TargetSPIRV, oneshader.TargetDXIL))
	if err != nil {
		t.Fatal(err)
	}
	a, err := gen.Files(res, gen.Options{Package: "p"})
	if err != nil {
		t.Fatal(err)
	}
	b, _ := gen.Files(res, gen.Options{Package: "p"})
	var blob bool
	for i := range a {
		if !bytes.Equal(a[i].Data, b[i].Data) {
			t.Errorf("%s differs between two runs", a[i].Name)
		}
		if strings.HasSuffix(a[i].Name, ".dxil") && bytes.HasPrefix(a[i].Data, []byte("DXBC")) {
			blob = true
		}
	}
	if !blob {
		t.Error("no DXIL container among the generated files")
	}
	src := string(a[0].Data)
	for _, want := range []string{"shader.DXIL: ", "shader.DXIL: {Valid: true"} {
		if !strings.Contains(src, want) {
			t.Errorf("source lacks %q", want)
		}
	}
}

// genBuild writes files into a throwaway module that uses this checkout's shader package and runs go build there.
func genBuild(t *testing.T, files []gen.File) (string, error) {
	t.Helper()
	goCmd, err := exec.LookPath("go")
	if err != nil {
		t.Skip("no go command")
	}
	mod, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	// Both the throwaway module and the replaced checkout are reached through paths with a space, as macOS's
	// "Application Support" gives them: go.mod needs such paths quoted.
	root := filepath.Join(t.TempDir(), "Application Support")
	dir := filepath.Join(root, "mod")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if link := filepath.Join(root, "oneshader checkout"); os.Symlink(mod, link) == nil {
		mod = link
	}
	write := func(name string, data []byte) {
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("go.mod", []byte("module example.test/p\n\ngo 1.24\n\nrequire recursiveai.org/go/oneshader v0.0.0\n\nreplace recursiveai.org/go/oneshader => "+strconv.Quote(filepath.ToSlash(mod))+"\n"))
	for _, f := range files {
		write(f.Name, f.Data)
	}
	cmd := exec.Command(goCmd, "build", "./...")
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GOFLAGS=-mod=mod", "GOWORK=off", "CGO_ENABLED=0")
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func TestLayoutChecksBuildAndCatchAWrongLayout(t *testing.T) {
	for _, mode := range []gen.LayoutChecks{gen.LayoutCompile, gen.LayoutTest, gen.LayoutNone} {
		files, err := gen.Files(compile(t), gen.Options{Package: "p", LayoutChecks: mode})
		if err != nil {
			t.Fatal(err)
		}
		var names []string
		for _, f := range files {
			names = append(names, f.Name)
		}
		layout, test := slices.Contains(names, "test_shader_layout.go"), slices.Contains(names, "test_shader_test.go")
		if layout != (mode == gen.LayoutCompile) || test != (mode == gen.LayoutTest) {
			t.Errorf("mode %v wrote %v", mode, names)
		}
		if out, err := genBuild(t, files); err != nil {
			t.Fatalf("mode %v: generated package does not build: %v\n%s", mode, err, out)
		}
	}
	files, _ := gen.Files(compile(t), gen.Options{Package: "p"})
	for i := range files {
		switch files[i].Name {
		case "test_shader_layout.go":
			// A field the shader puts 4 bytes later, and a size 4 bytes smaller, must each stop the build.
			for _, edit := range [][2]string{{"unsafe.Offsetof(TestC{}.B) - 12", "unsafe.Offsetof(TestC{}.B) - 16"}, {"unsafe.Sizeof(TestC{}) - 96", "unsafe.Sizeof(TestC{}) - 100"}} {
				if !bytes.Contains(files[i].Data, []byte(edit[0])) {
					t.Fatalf("layout file lacks %q:\n%s", edit[0], files[i].Data)
				}
				bad := append([]gen.File(nil), files...)
				bad[i].Data = bytes.Replace(files[i].Data, []byte(edit[0]), []byte(edit[1]), 1)
				out, err := genBuild(t, bad)
				if err == nil || !strings.Contains(out, "overflows") {
					t.Errorf("a wrong layout (%s) built: err=%v\n%s", edit[1], err, out)
				}
			}
		}
	}
}

func TestMatrixAccessorsPanicOutsideTheMatrix(t *testing.T) {
	files, _ := gen.Files(compile(t), gen.Options{Package: "p"})
	src := string(files[0].Data)
	if !strings.Contains(src, "it panics outside the matrix, as indexing a slice does") {
		t.Error("the matrix accessors do not document their panic")
	}
}

func TestPaddingTypesAreUnexported(t *testing.T) {
	files, _ := gen.Files(compile(t), gen.Options{Package: "p"})
	src := string(files[0].Data)
	if !strings.Contains(src, "type testPadded0 struct") || strings.Contains(src, "TestPadded") {
		t.Errorf("the array element wrapper is not unexported:\n%.800s", src)
	}
}

func TestFilesRefuseNamesThatAreNotIdentifiers(t *testing.T) {
	res := compile(t)
	for _, o := range []gen.Options{
		{Package: "my-pkg"}, {Package: "func"}, {Package: "p", Class: "ui-rect"}, {Package: "p", Class: "9x"},
		{Package: "p", Stem: "a/b"}, {Package: "p", Stem: "a\nb"}, {Package: "p", Stem: "\xc3"}, {Package: "p", Stem: "my stem"},
	} {
		_, err := gen.Files(res, o)
		var ge *gen.Error
		if !errors.As(err, &ge) || ge.Code != gen.CodeBadResult {
			t.Errorf("%+v: err = %v, want an OSH0900 error", o, err)
		}
	}
}

// A source name that is not valid UTF-8 or holds a line break must not leak into the generated comment.
func TestFilesSourceNameInComment(t *testing.T) {
	for _, name := range []string{"\xad", "a\nvar x int", "a\u00a0b\ufeffc"} {
		res, err := oneshader.Compile([]byte(testShader), oneshader.WithName(name), oneshader.WithTargets(oneshader.TargetSPIRV))
		if err != nil {
			t.Fatal(err)
		}
		files, err := gen.Files(res, gen.Options{Package: "p"})
		if err != nil {
			t.Fatalf("%q: %v", name, err)
		}
		if _, err := parser.ParseFile(token.NewFileSet(), files[0].Name, files[0].Data, 0); err != nil {
			t.Errorf("%q: %v", name, err)
		}
	}
}
