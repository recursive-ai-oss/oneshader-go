package gen_test

import (
	"bytes"
	"go/parser"
	"go/token"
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
		opts = append(opts, oneshader.WithFlag(d))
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
	if a[0].Name != "test_shader.go" || a[1].Name != "test_shader_test.go" {
		t.Errorf("file names %q, %q", a[0].Name, a[1].Name)
	}
	fset := token.NewFileSet()
	for _, f := range a[:2] {
		if _, err := parser.ParseFile(fset, f.Name, f.Data, 0); err != nil {
			t.Errorf("%s does not parse: %v", f.Name, err)
		}
		if strings.Contains(string(f.Data), `"unsafe"`) {
			t.Errorf("%s imports unsafe", f.Name)
		}
	}
	src := string(a[0].Data)
	for _, want := range []string{"type TestC struct", "const TestCSize = 96", "type TestPushConstants struct", "var TestCS = &shader.Entry{",
		"[3]uint32{8, 1, 1}", "TestOutBinding = 1"} {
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
	axes, err := gen.ParseAxes("A;MODE=X|Y")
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
	for _, s := range []string{"", "M=A|B C", "M=", "A;A"} {
		if _, err := gen.ParseAxes(s); err == nil {
			t.Errorf("ParseAxes(%q) accepted", s)
		} else if e, ok := err.(*gen.Error); !ok || e.Code != gen.CodeBadAxes {
			t.Errorf("ParseAxes(%q): %v", s, err)
		}
	}
	axes, _ := gen.ParseAxes("A;B;C;D;E;F;G")
	if _, err := gen.Expand(axes, 0); err == nil || !strings.Contains(err.Error(), string(gen.CodeTooManyVariants)) {
		t.Errorf("128 variants against the default limit of 64: %v", err)
	}
	if _, err := gen.Expand(axes, 128); err != nil {
		t.Errorf("limit raised to 128: %v", err)
	}
}

func TestPascalName(t *testing.T) {
	for in, want := range map[string]string{"sprite": "Sprite", "msdf_text": "MsdfText", "ui-rect": "UiRect", "UI-rect": "UI_rect",
		"2d_sprite": "_2dSprite", "Quad": "Quad", "vs_main": "VsMain"} {
		if got := gen.PascalName(in); got != want {
			t.Errorf("PascalName(%q) = %q, want %q", in, got, want)
		}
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
	for _, want := range []string{"TestOutDXILRegister", "shader.DXIL: ", "shader.DXIL: {Valid: true"} {
		if !strings.Contains(src, want) {
			t.Errorf("source lacks %q", want)
		}
	}
}
