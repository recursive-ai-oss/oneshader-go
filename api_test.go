package oneshader_test

import (
	"encoding/json"
	"errors"
	"io/fs"
	"strings"
	"testing"
	"testing/fstest"

	"recursiveai.org/go/oneshader"
	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/shader"
)

const apiShader = `
cbuffer P : register(b1) { float4 Scale; };
RWStructuredBuffer<float4> Data : register(u0);
[shader("compute")] [numthreads(8, 1, 1)] void CS(uint3 id : SV_DispatchThreadID) { Data[id.x] = Scale; }
`

func TestErrorsAreTheDiagnosticsErrorList(t *testing.T) {
	res, err := oneshader.Compile([]byte("void f() { int x = ; }\n"))
	var de *oneshader.DiagnosticsError
	if !errors.As(err, &de) {
		t.Fatal(err)
	}
	got := res.Errors()
	if len(got) == 0 || len(got) != len(de.Diagnostics) || got[0] != de.Diagnostics[0] {
		t.Errorf("Result.Errors() = %v, DiagnosticsError lists %v", got, de.Diagnostics)
	}
	ok, _ := oneshader.Compile([]byte(apiShader))
	if len(ok.Errors()) != 0 {
		t.Errorf("a good compile has errors: %v", ok.Errors())
	}
}

func TestDiagnosticsErrorUnwrapsTheIOCause(t *testing.T) {
	_, err := oneshader.CompileFS(fstest.MapFS{}, "missing.hlsl")
	if !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("a missing main file: %v does not wrap fs.ErrNotExist", err)
	}
	fsys := fstest.MapFS{"main.hlsl": {Data: []byte("#include \"nothere.h\"\n")}}
	_, err = oneshader.CompileFS(fsys, "main.hlsl")
	var de *oneshader.DiagnosticsError
	if !errors.As(err, &de) || !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("a missing include: %v does not wrap fs.ErrNotExist", err)
	}
	_, err = oneshader.Compile([]byte("void f() { int x = ; }\n"))
	if errors.Unwrap(err) != nil {
		t.Errorf("a syntax error has an I/O cause: %v", errors.Unwrap(err))
	}
}

func TestOutOfRangeOptionsAreDiagnostics(t *testing.T) {
	for name, opt := range map[string]oneshader.Option{
		"HLSL version":    oneshader.WithHLSLVersion(-1),
		"SPIR-V version":  oneshader.WithSPIRVVersion(99),
		"heap binding":    oneshader.WithResourceHeapBinding(-1, 0),
		"sampler heap":    oneshader.WithSamplerHeapBinding(0, -3),
		"entry stage":     oneshader.WithEntryPoints(oneshader.EntryRequest{Name: "CS", Stage: oneshader.Stage(9)}),
		"entry with name": oneshader.WithEntryPoints(oneshader.EntryRequest{Stage: oneshader.StageCompute}),
	} {
		res, err := oneshader.Compile([]byte(apiShader), opt)
		if err == nil {
			t.Errorf("%s: no error", name)
			continue
		}
		found := false
		for _, d := range res.Diagnostics {
			found = found || d.Code == diag.CodeBadOption
		}
		if !found {
			t.Errorf("%s: %v has no OSH0005 diagnostic", name, res.Diagnostics)
		}
	}
	// In-range values stay valid, and a zero HLSL version means the default.
	if _, err := oneshader.Compile([]byte(apiShader), oneshader.WithHLSLVersion(0), oneshader.WithSPIRVVersion(0), oneshader.WithSPIRVVersion(6)); err != nil {
		t.Errorf("valid options: %v", err)
	}
}

func TestResourceSlotByTarget(t *testing.T) {
	res, err := oneshader.Compile([]byte(apiShader), oneshader.WithTargets(oneshader.TargetSPIRV, oneshader.TargetWGSL))
	if err != nil {
		t.Fatal(err)
	}
	r := &res.Reflection.Resources[1]
	for _, tgt := range []oneshader.Target{oneshader.TargetSPIRV, oneshader.TargetWGSL} {
		s, ok := r.Slot(tgt)
		if !ok || s.Target != tgt {
			t.Errorf("Slot(%v) = %+v, %v", tgt, s, ok)
		}
	}
	if _, ok := r.Slot(oneshader.TargetMSL); ok {
		t.Error("Slot for a target the compile did not select")
	}
}

func TestVertexFormatAndVectorComponents(t *testing.T) {
	res, err := oneshader.Compile([]byte(`
struct VIn { float3 p : POSITION; uint2 q : TEXCOORD0; };
float4 main(VIn v) : SV_Position { return float4(v.p, v.q.x); }`), oneshader.WithTargets(oneshader.TargetSPIRV),
		oneshader.WithEntryPoints(oneshader.EntryRequest{Name: "main", Stage: oneshader.StageVertex}))
	if err != nil {
		t.Fatal(err)
	}
	if doc := res.Reflection.AppendJSON(nil); !json.Valid(doc) || !strings.Contains(string(doc), `"format": "float32x3"`) {
		t.Errorf("the reflection JSON of a vertex shader is not valid or lacks the vertex format:\n%s", doc)
	}
	in := res.Reflection.EntryPoints[0].Inputs
	if in[0].Format != shader.VertexFormat("float32x3") || in[1].Format != shader.VertexFormat("uint32x2") {
		t.Errorf("formats %q %q", in[0].Format, in[1].Format)
	}
}

func TestVersionIsOneWord(t *testing.T) {
	if v := oneshader.Version(); v == "" || strings.ContainsAny(v, " \n") {
		t.Errorf("Version() = %q", v)
	}
}

func TestMarshalJSONIsCompactAndAppendJSONIsStable(t *testing.T) {
	res, err := oneshader.Compile([]byte(apiShader), oneshader.WithTargets(oneshader.TargetSPIRV))
	if err != nil {
		t.Fatal(err)
	}
	compact, err := res.Reflection.MarshalJSON()
	if err != nil || strings.Contains(string(compact), "\n") {
		t.Fatalf("MarshalJSON: %v, has newline %v", err, strings.Contains(string(compact), "\n"))
	}
	pretty := res.Reflection.AppendJSON([]byte("x"))
	if string(pretty[:1]) != "x" || !strings.Contains(string(pretty), "\n  ") {
		t.Errorf("AppendJSON does not append an indented document: %.60q", pretty)
	}
	var a, b oneshader.Reflection
	if err := a.UnmarshalJSON(compact); err != nil {
		t.Fatal(err)
	}
	if err := b.UnmarshalJSON(pretty[1:]); err != nil || !a.Equal(&b) || !a.Equal(res.Reflection) {
		t.Errorf("the two forms do not read back to the same reflection: %v", err)
	}
}
