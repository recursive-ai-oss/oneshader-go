package oneshader

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"recursiveai.org/go/oneshader/diag"
	"sort"
	"strings"
	"testing"
)

// dxilCheck runs the DXIL validator on data when ONESHADER_DXC names a directory holding bin/dxv and lib/.
// It returns "" when the validator accepts the container or is not configured, else its first error line.
func dxilCheck(t testing.TB, data []byte) string {
	t.Helper()
	dir := os.Getenv("ONESHADER_DXC")
	if dir == "" {
		return ""
	}
	file := filepath.Join(t.TempDir(), "shader.dxil")
	if err := os.WriteFile(file, data, 0o644); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(filepath.Join(dir, "bin", "dxv"), file)
	cmd.Env = append(os.Environ(), "LD_LIBRARY_PATH="+filepath.Join(dir, "lib"))
	var buf bytes.Buffer
	cmd.Stdout, cmd.Stderr = &buf, &buf
	if err := cmd.Run(); err == nil && strings.Contains(buf.String(), "Validation succeeded") {
		return ""
	}
	for _, l := range strings.Split(buf.String(), "\n") {
		if strings.Contains(l, "error") {
			return strings.TrimSpace(l)
		}
	}
	return strings.TrimSpace(buf.String())
}

const dxilSample = `
struct P { float scale; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[[vk::binding(0, 1)]] RWStructuredBuffer<float> data;
[[vk::binding(3, 2)]] StructuredBuffer<float> src;
[shader("compute")]
[numthreads(8, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { data[id.x] = src[id.x] * pc.scale; }
`

func TestDXILTarget(t *testing.T) {
	res, err := Compile([]byte(dxilSample), WithName("s.hlsl"), WithTargets(TargetSPIRV, TargetDXIL))
	if err != nil {
		t.Fatal(err)
	}
	b, ok := res.Find("main", TargetDXIL)
	if !ok {
		t.Fatal("no DXIL blob")
	}
	if len(b.Data) < 4 || string(b.Data[:4]) != "DXBC" {
		t.Fatalf("not a DXIL container: % x", b.Data[:min(8, len(b.Data))])
	}
	if msg := dxilCheck(t, b.Data); msg != "" {
		t.Fatalf("dxv: %s", msg)
	}
	want := map[string][2]uint32{"data": {1, 0}, "src": {2, 3}}
	for _, r := range res.Reflection.Resources {
		var got *Slot
		for i := range r.Slots {
			if r.Slots[i].Target == TargetDXIL {
				got = &r.Slots[i]
			}
		}
		if got == nil {
			t.Fatalf("%s has no DXIL slot: %+v", r.Name, r.Slots)
		}
		if w, ok := want[r.Name]; ok && (got.Set != w[0] || got.Binding != w[1]) {
			t.Errorf("%s slot %d,%d, want %v", r.Name, got.Set, got.Binding, w)
		}
	}
	if len(res.Reflection.PushConstants) != 1 || len(res.Reflection.PushConstants[0].Slots) == 0 {
		t.Errorf("push constant has no DXIL slot: %+v", res.Reflection.PushConstants)
	}
	again, _ := Compile([]byte(dxilSample), WithName("s.hlsl"), WithTargets(TargetSPIRV, TargetDXIL))
	if b2, _ := again.Find("main", TargetDXIL); !bytes.Equal(b.Data, b2.Data) {
		t.Error("DXIL output is not deterministic")
	}
	j, err := res.Reflection.MarshalJSON()
	if err != nil || !bytes.Contains(j, []byte(`"Dxil"`)) {
		t.Errorf("reflection JSON does not name the DXIL target (%v)", err)
	}
}

func TestDXILRefusalIsDiagnostic(t *testing.T) {
	// A stage may write at most eight clip and cull distance components; nine have no DXIL form.
	src := `struct VO { float4 p : SV_Position; float c[9] : SV_ClipDistance; };
[shader("vertex")] VO main(float3 q : POSITION) { VO o; o.p = float4(q, 1); for (int i = 0; i < 9; i++) o.c[i] = q.x; return o; }`
	_, err := Compile([]byte(src), WithName("d.hlsl"), WithTargets(TargetDXIL))
	var ce *DiagnosticsError
	if err == nil || !errors.As(err, &ce) {
		t.Fatalf("want a compile error, got %v", err)
	}
	if !strings.Contains(err.Error(), "OSH53") {
		t.Errorf("diagnostic lacks the DXIL code: %v", err)
	}
}

// TestDXILCorpusSweep compiles every shader under the directory ONESHADER_CORPUS that compiles to SPIR-V to
// DXIL and runs the validator on each result; it reports counts grouped by cause and fails on a validator
// rejection or an internal error. Refusals of constructs DXIL cannot express are counted, not failed.
func TestDXILCorpusSweep(t *testing.T) {
	t.Run("default", func(t *testing.T) { sweepDXIL(t, 0) })
	t.Run("sm66", func(t *testing.T) { sweepDXIL(t, 6) })
}

func sweepDXIL(t *testing.T, model int) {
	root := os.Getenv("ONESHADER_CORPUS")
	if root == "" || os.Getenv("ONESHADER_DXC") == "" {
		t.Skip("set ONESHADER_CORPUS and ONESHADER_DXC to sweep")
	}
	var files []string
	_ = filepath.Walk(root, func(p string, fi os.FileInfo, err error) error {
		if err == nil && strings.HasSuffix(p, ".hlsl") {
			files = append(files, p)
		}
		return nil
	})
	sort.Strings(files)
	var spirvOK, dxilOK, blobs int
	groups := map[string][]string{}
	for _, f := range files {
		opts := []Option{WithEnable16BitTypes(true), WithDXILShaderModel(model)}
		if _, err := CompileFile(f, append(opts, WithTargets(TargetSPIRV))...); err != nil {
			continue
		}
		spirvOK++
		res, err := CompileFile(f, append(opts, WithTargets(TargetDXIL))...)
		rel, _ := filepath.Rel(root, f)
		if err != nil {
			groups["refused: "+firstDiag(err)] = append(groups["refused: "+firstDiag(err)], rel)
			continue
		}
		bad := false
		for _, b := range res.Blobs {
			if b.Target != TargetDXIL {
				continue
			}
			blobs++
			if msg := dxilCheck(t, b.Data); msg != "" {
				groups["dxv: "+msg] = append(groups["dxv: "+msg], rel+"#"+b.Entry)
				bad = true
			}
		}
		if !bad {
			dxilOK++
		}
	}
	var keys []string
	for k := range groups {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	t.Logf("shaders %d, compile to SPIR-V %d, DXIL accepted by dxv %d (%d containers)", len(files), spirvOK, dxilOK, blobs)
	for _, k := range keys {
		ex := groups[k]
		t.Logf("%3d  %s   e.g. %s", len(ex), k, ex[0])
		if strings.HasPrefix(k, "dxv:") || strings.Contains(k, "internal") {
			t.Errorf("%s", k)
		}
	}
}

func firstDiag(err error) string {
	s := err.Error()
	if i := strings.Index(s, "\n"); i >= 0 {
		s = s[:i]
	}
	if i := strings.Index(s, "OSH"); i >= 0 {
		s = s[i:]
	}
	return strings.Join(strings.Fields(fmt.Sprint(s)), " ")
}

const dxilLinkSample = `
struct VO { float4 pos : SV_Position; float2 uv : TEXCOORD0; float ca : SV_ClipDistance0; float cb : SV_ClipDistance1; };
struct VP { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
[shader("vertex")]
VO VSClip(uint id : SV_VertexID) { VO o; o.pos = float4(0, 0, 0, 1); o.uv = float2(id, 1); o.ca = 1; o.cb = 2; return o; }
[shader("vertex")]
VP VSPlain(uint id : SV_VertexID) { VP o; o.pos = float4(0, 0, 0, 1); o.uv = float2(id, 1); return o; }
[shader("pixel")]
float4 PSPlain(VP i) : SV_Target { return float4(i.uv, 0, 1); }
[shader("pixel")]
float4 PSFront(VP i, bool front : SV_IsFrontFace) : SV_Target { return front ? float4(i.uv, 0, 1) : 0; }
`

// The runtime links a vertex and a pixel shader by register: the interpolant must sit in the same one in both,
// whatever else the stages declare (clip distances on the vertex side, the front-face flag on the pixel side).
func TestDXILStageRegistersMatch(t *testing.T) {
	dir := os.Getenv("ONESHADER_DXC")
	if dir == "" {
		t.Skip("ONESHADER_DXC is not set")
	}
	reg := func(entry, table string) string {
		res, err := Compile([]byte(dxilLinkSample), WithName("l.hlsl"), WithTargets(TargetDXIL))
		if err != nil {
			t.Fatal(err)
		}
		b, _ := res.Find(entry, TargetDXIL)
		file := filepath.Join(t.TempDir(), entry+".dxil")
		if err := os.WriteFile(file, b.Data, 0o644); err != nil {
			t.Fatal(err)
		}
		cmd := exec.Command(filepath.Join(dir, "bin", "dxc"), "-dumpbin", file)
		cmd.Env = append(os.Environ(), "LD_LIBRARY_PATH="+filepath.Join(dir, "lib"))
		out, err := cmd.Output()
		if err != nil {
			t.Fatal(err)
		}
		on := false
		for _, l := range strings.Split(string(out), "\n") {
			if strings.HasPrefix(l, "; "+table+" signature:") {
				on = true
			} else if strings.HasPrefix(l, "; Input signature:") || strings.HasPrefix(l, "; Output signature:") {
				on = false
			}
			if f := strings.Fields(strings.TrimPrefix(l, ";")); on && len(f) > 4 && f[0] == "TEXCOORD" {
				return f[3]
			}
		}
		t.Fatalf("no TEXCOORD in %s %s", entry, table)
		return ""
	}
	for _, pair := range [][2]string{{"VSClip", "PSPlain"}, {"VSPlain", "PSFront"}} {
		if v, p := reg(pair[0], "Output"), reg(pair[1], "Input"); v != p {
			t.Errorf("%s writes TEXCOORD to register %s but %s reads it from %s", pair[0], v, pair[1], p)
		}
	}
}

const dxilNoPosSample = `
struct VO { float4 pos : SV_Position; [[vk::builtin("PointSize")]] float size : PSIZE; float4 color : COLOR0; };
[shader("vertex")]
VO VSMain(float4 p : POSITION, float4 c : COLOR0) { VO o; o.pos = p; o.size = 1.0; o.color = c; return o; }
[shader("pixel")]
float4 PSMain(float4 color : COLOR0) : SV_Target { return color; }
[shader("pixel")]
float4 PSPos(float4 pos : SV_Position, float4 color : COLOR0) : SV_Target { return color * pos.w; }
`

// A pixel shader that omits SV_Position lists its interpolants from register 0, one above where a vertex shader that writes
// SV_Position puts them, and the runtime refuses the pair; WithDXILPixelPosition keeps row 0 for the position. The point
// size never moves an interpolant. A pixel shader that declares the position is the same with or without the option.
func TestDXILPixelPosition(t *testing.T) {
	dir := os.Getenv("ONESHADER_DXC")
	if dir == "" {
		t.Skip("ONESHADER_DXC is not set")
	}
	sig := func(entry, table string, on bool) map[string]string {
		res, err := Compile([]byte(dxilNoPosSample), WithName("p.hlsl"), WithTargets(TargetDXIL), WithDXILPixelPosition(on))
		if err != nil {
			t.Fatal(err)
		}
		b, _ := res.Find(entry, TargetDXIL)
		file := filepath.Join(t.TempDir(), entry+".dxil")
		if err := os.WriteFile(file, b.Data, 0o644); err != nil {
			t.Fatal(err)
		}
		cmd := exec.Command(filepath.Join(dir, "bin", "dxc"), "-dumpbin", file)
		cmd.Env = append(os.Environ(), "LD_LIBRARY_PATH="+filepath.Join(dir, "lib"))
		out, err := cmd.Output()
		if err != nil {
			t.Fatal(err)
		}
		rows, on2 := map[string]string{}, false
		for _, l := range strings.Split(string(out), "\n") {
			if strings.HasPrefix(l, "; "+table+" signature:") {
				on2 = true
			} else if strings.HasPrefix(l, "; Input signature:") || strings.HasPrefix(l, "; Output signature:") {
				on2 = false
			}
			if f := strings.Fields(strings.TrimPrefix(l, ";")); on2 && len(f) > 4 && f[1] == "0" {
				rows[f[0]] = f[3]
			}
		}
		return rows
	}
	vs := sig("VSMain", "Output", false)
	if vs["SV_Position"] != "0" || vs["COLOR"] != "1" || vs["PSIZE"] != "2" {
		t.Errorf("vertex outputs %v: want position 0, COLOR 1, PSIZE 2", vs)
	}
	if got := sig("PSMain", "Input", false); got["COLOR"] != "0" || len(got) != 1 {
		t.Errorf("default pixel inputs %v: want DXC's, COLOR alone at register 0", got)
	}
	if got := sig("PSMain", "Input", true); got["COLOR"] != vs["COLOR"] || got["SV_Position"] != "0" {
		t.Errorf("pixel inputs with the option %v: want SV_Position 0 and COLOR %s as in the vertex outputs", got, vs["COLOR"])
	}
	off, on := sig("PSPos", "Input", false), sig("PSPos", "Input", true)
	if fmt.Sprint(off) != fmt.Sprint(on) {
		t.Errorf("a pixel shader that declares SV_Position changed with the option: %v and %v", off, on)
	}
}

// Partitioned subgroup operations exist in shader model 6.5 only: they compile when DXIL is the one target and are refused
// (OSH0350) when any other target, or none, is asked for.
func TestPartitionedWavesOnlyForDXIL(t *testing.T) {
	src := `RWStructuredBuffer<uint> Out : register(u0);
[shader("compute")] [numthreads(8, 1, 1)]
void CSMain(uint3 t : SV_GroupThreadID) {
    uint4 m = WaveMatch(t.x & 1);
    Out[t.x] = WaveMultiPrefixSum(t.x + 1, m) + WaveMultiPrefixCountBits((t.x & 2) != 0, m);
}`
	res, err := Compile([]byte(src), WithName("w.hlsl"), WithTargets(TargetDXIL))
	if err != nil {
		t.Fatalf("DXIL alone: %v", err)
	}
	b, ok := res.Find("CSMain", TargetDXIL)
	if !ok {
		t.Fatal("no DXIL output")
	}
	if msg := dxilCheck(t, b.Data); msg != "" {
		t.Errorf("dxv: %s", msg)
	}
	for _, ts := range [][]Target{nil, {TargetSPIRV}, {TargetSPIRV, TargetDXIL}, {TargetMSL}} {
		opts := []Option{WithName("w.hlsl")}
		if ts != nil {
			opts = append(opts, WithTargets(ts...))
		}
		_, err := Compile([]byte(src), opts...)
		var ce *DiagnosticsError
		if !errors.As(err, &ce) || !strings.Contains(err.Error(), string(diag.CodeUnsupported)) {
			t.Errorf("targets %v: want OSH0350, got %v", ts, err)
		}
	}
}

// A structure copied from a buffer loads every member; a member nobody reads loses its load, and when that was the last
// use of an operation the module must not declare it either (the validator rejects unused external functions).
func TestDXILUnusedLoadDeclaration(t *testing.T) {
	src := `
struct Item { float4 a; uint mode; float pad; };
[[vk::binding(0, 0)]] StructuredBuffer<Item> items;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> outv;
[shader("compute")]
[numthreads(1, 1, 1)]
void main() { Item s = items[0]; outv[0] = s.a.x; }
`
	res, err := Compile([]byte(src), WithName("d.hlsl"), WithTargets(TargetDXIL))
	if err != nil {
		t.Fatal(err)
	}
	b, ok := res.Find("main", TargetDXIL)
	if !ok {
		t.Fatal("no DXIL blob")
	}
	if msg := dxilCheck(t, b.Data); msg != "" {
		t.Fatalf("dxv: %s", msg)
	}
}

const dxilModelSample = `groupshared float tile[64];
RWStructuredBuffer<uint> o : register(u0);
[shader("compute")] [numthreads(64,1,1)] void main(uint t : SV_GroupIndex) {
	tile[t] = (float)t;
	GroupMemoryBarrierWithGroupSync();
	uint4 m = WaveMatch(t);
	o[t] = m.x + (uint)tile[63 - t];
}`

func TestDXILShaderModelOption(t *testing.T) {
	// The default picks the lowest model that has every feature; WaveMatch needs 6.5.
	res, err := Compile([]byte(dxilModelSample), WithName("m.hlsl"), WithTargets(TargetDXIL))
	if err != nil {
		t.Fatal(err)
	}
	if got := res.Blobs[0].Data; len(got) == 0 {
		t.Fatal("no blob")
	}
	// A model too low is a diagnostic that names the feature and the model it needs.
	_, err = Compile([]byte(dxilModelSample), WithName("m.hlsl"), WithTargets(TargetDXIL), WithDXILShaderModel(3))
	var de *DiagnosticsError
	if !errors.As(err, &de) || !strings.Contains(err.Error(), "WaveMatch needs shader model 6.5") {
		t.Fatalf("want a diagnostic naming WaveMatch and 6.5, got %v", err)
	}
	// 6.5 and above compile and differ from each other only in the model.
	r5, err := Compile([]byte(dxilModelSample), WithName("m.hlsl"), WithTargets(TargetDXIL), WithDXILShaderModel(5))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(r5.Blobs[0].Data, res.Blobs[0].Data) {
		t.Error("an explicit 6.5 differs from the default pick")
	}
	r6, err := Compile([]byte(dxilModelSample), WithName("m.hlsl"), WithTargets(TargetDXIL), WithDXILShaderModel(6))
	if err != nil || bytes.Equal(r6.Blobs[0].Data, res.Blobs[0].Data) {
		t.Errorf("6.6 should differ from 6.5 (%v)", err)
	}
	if _, err = Compile([]byte(dxilModelSample), WithName("m.hlsl"), WithTargets(TargetDXIL), WithDXILShaderModel(9)); err == nil {
		t.Error("shader model 6.9 should be refused")
	}
}

func TestDXILDropNames(t *testing.T) {
	keep, err := Compile([]byte(dxilModelSample), WithName("m.hlsl"), WithTargets(TargetDXIL))
	if err != nil {
		t.Fatal(err)
	}
	drop, err := Compile([]byte(dxilModelSample), WithName("m.hlsl"), WithTargets(TargetDXIL), WithKeepNames(false))
	if err != nil {
		t.Fatal(err)
	}
	if len(drop.Blobs[0].Data) >= len(keep.Blobs[0].Data) {
		t.Errorf("dropping names should shrink the container: %d, kept %d", len(drop.Blobs[0].Data), len(keep.Blobs[0].Data))
	}
	if msg := dxilCheck(t, drop.Blobs[0].Data); msg != "" {
		t.Errorf("validator rejects the container without names: %s", msg)
	}
}
