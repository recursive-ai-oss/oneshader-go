package oneshader_test

import (
	"bytes"
	"encoding/binary"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader"
)

// backlogStage compiles main as the stage a profile such as "cs_6_6" names.
func backlogStage(profile string) oneshader.Option {
	st := map[string]oneshader.Stage{"vs": oneshader.StageVertex, "ps": oneshader.StagePixel, "cs": oneshader.StageCompute}[profile[:2]]
	return oneshader.WithEntryPoints(oneshader.EntryRequest{Name: "main", Stage: st})
}

// backlogCompile compiles src for every backend and fails the test on an error.
func backlogCompile(t *testing.T, name, src string, stage string, targets ...oneshader.Target) *oneshader.Result {
	t.Helper()
	res, err := oneshader.Compile([]byte(src), oneshader.WithName(name), backlogStage(stage), oneshader.WithTargets(targets...))
	if err != nil || res == nil || !res.Success() {
		t.Fatalf("%s: compile failed: %v %+v", name, err, res)
	}
	return res
}

func backlogBlob(t *testing.T, res *oneshader.Result, target oneshader.Target) []byte {
	t.Helper()
	for _, b := range res.Blobs {
		if b.Target == target {
			return b.Data
		}
	}
	t.Fatalf("no %v blob", target)
	return nil
}

// [[vk::builtin("PointSize")]] reaches SPIR-V (BuiltIn 11), MSL ([[point_size]]) and DXIL (a PSIZE user element, as DXC writes
// it); WGSL has no point size and leaves the member out.
func TestPointSizeBuiltin(t *testing.T) {
	const src = `struct VO { float4 pos : SV_Position; [[vk::builtin("PointSize")]] float ps : PSIZE; };
VO main(float4 p : POSITION) { VO o; o.pos = p; o.ps = 4.0; return o; }`
	res := backlogCompile(t, "ps.hlsl", src, "vs_6_6", oneshader.TargetSPIRV, oneshader.TargetMSL, oneshader.TargetWGSL, oneshader.TargetDXIL)
	// OpDecorate %id BuiltIn PointSize: word count 4, opcode 71, then the decoration 11 and the built-in 1.
	spv := backlogBlob(t, res, oneshader.TargetSPIRV)
	found := false
	for i := 5 * 4; i+16 <= len(spv); i += 4 {
		w := func(k int) uint32 {
			return uint32(spv[i+4*k]) | uint32(spv[i+4*k+1])<<8 | uint32(spv[i+4*k+2])<<16 | uint32(spv[i+4*k+3])<<24
		}
		if w(0) == 4<<16|71 && w(2) == 11 && w(3) == 1 {
			found = true
		}
	}
	if !found {
		t.Error("SPIR-V has no BuiltIn PointSize decoration")
	}
	if msl := string(backlogBlob(t, res, oneshader.TargetMSL)); !strings.Contains(msl, "float ps [[point_size]];") {
		t.Errorf("MSL lacks [[point_size]]:\n%s", msl)
	}
	if wgsl := string(backlogBlob(t, res, oneshader.TargetWGSL)); strings.Contains(wgsl, "ps") && strings.Contains(wgsl, "@builtin(point") {
		t.Errorf("WGSL mentions a point size:\n%s", wgsl)
	}
	if !bytes.Contains(backlogBlob(t, res, oneshader.TargetDXIL), []byte("PSIZE")) {
		t.Error("DXIL has no PSIZE signature element")
	}
	// A member that is not a float is an error that says so.
	bad, _ := oneshader.Compile([]byte(`struct VO { float4 pos : SV_Position; [[vk::builtin("PointSize")]] int2 ps : PSIZE; };
VO main(float4 p : POSITION) { VO o; o.pos = p; o.ps = 4; return o; }`), backlogStage("vs_6_6"))
	if bad == nil || bad.Success() {
		t.Error("an int2 point size compiled")
	}
}

// The entry point's result and out parameters take [[vk::builtin("PointSize")]] as a struct member does; on a parameter that is
// not an output, or on a stage that has no point size, it is an error that says where it belongs.
func TestPointSizeOnResultAndOutParameter(t *testing.T) {
	forms := map[string]string{
		"result":    `[[vk::builtin("PointSize")]] float main(float4 p : POSITION, out float4 pos : SV_Position) : PSIZE { pos = p; return 4.0; }`,
		"out param": `void main(float4 p : POSITION, out float4 pos : SV_Position, [[vk::builtin("PointSize")]] out float ps : PSIZE) { pos = p; ps = 4.0; }`,
	}
	for name, src := range forms {
		res := backlogCompile(t, "ps.hlsl", src, "vs_6_6", oneshader.TargetSPIRV, oneshader.TargetMSL, oneshader.TargetWGSL, oneshader.TargetDXIL)
		if !bytes.Contains(backlogBlob(t, res, oneshader.TargetSPIRV), []byte{11, 0, 0, 0, 1, 0, 0, 0}) {
			t.Errorf("%s: SPIR-V has no BuiltIn PointSize decoration", name)
		}
		if msl := string(backlogBlob(t, res, oneshader.TargetMSL)); !strings.Contains(msl, "[[point_size]]") {
			t.Errorf("%s: MSL lacks [[point_size]]:\n%s", name, msl)
		}
		if wgsl := string(backlogBlob(t, res, oneshader.TargetWGSL)); strings.Contains(wgsl, "point") || strings.Contains(wgsl, "ps") {
			t.Errorf("%s: WGSL mentions a point size:\n%s", name, wgsl)
		}
		if !bytes.Contains(backlogBlob(t, res, oneshader.TargetDXIL), []byte("PSIZE")) {
			t.Errorf("%s: DXIL has no PSIZE signature element", name)
		}
	}
	for name, src := range map[string]string{
		"input":     `float4 main(float4 p : POSITION, [[vk::builtin("PointSize")]] float ps : PSIZE) : SV_Position { return p * ps; }`,
		"not float": `void main(float4 p : POSITION, out float4 pos : SV_Position, [[vk::builtin("PointSize")]] out float2 ps : PSIZE) { pos = p; ps = 4.0; }`,
	} {
		res, _ := oneshader.Compile([]byte(src), backlogStage("vs_6_6"))
		if res == nil || res.Success() {
			t.Errorf("%s: compiled", name)
		}
	}
}

// Under the Vulkan memory model (switched on by a cooperative matrix) Device scope needs the VulkanMemoryModelDeviceScope
// capability, which many devices lack (SPIR-V 3.27 Scope, Vulkan 1.3 appendix on memory model scopes), so every atomic and
// barrier uses QueueFamily scope there; without the model Device scope stays.
func TestAtomicScopeUnderVulkanMemoryModel(t *testing.T) {
	const body = `RWByteAddressBuffer B : register(u0);
RWStructuredBuffer<uint> S : register(u1);
RWStructuredBuffer<float> C : register(u2);
RWTexture2D<uint> T : register(u3);
groupshared uint G[32];
[numthreads(32, 1, 1)] void main(uint t : SV_GroupIndex) {
  uint o;
  B.InterlockedAnd(0, t, o); B.InterlockedOr(4, t, o); InterlockedAdd(S[0], 1, o);
  InterlockedCompareExchange(S[1], 1, 2, o); InterlockedMax(G[t], 3, o); InterlockedAdd(T[uint2(t, 0)], 1, o);
  AllMemoryBarrierWithGroupSync(); DeviceMemoryBarrier();
`
	const coop = `  CooperativeMatrix<float, 16, 16, MatrixUse::Accumulator> acc = CooperativeMatrix<float, 16, 16, MatrixUse::Accumulator>::Zero();
  acc.Store(C, 0, 16, MatrixLayout::RowMajor);
`
	for _, tc := range []struct {
		name  string
		src   string
		model bool
		scope uint32
	}{{"vulkan model", body + coop + "}", true, 5}, {"glsl450", strings.Replace(body, "RWStructuredBuffer<float> C : register(u2);\n", "", 1) + "}", false, 1}} {
		res := backlogCompile(t, "a.hlsl", tc.src, "cs_6_6", oneshader.TargetSPIRV)
		spv := backlogBlob(t, res, oneshader.TargetSPIRV)
		w := func(i int) uint32 { return binary.LittleEndian.Uint32(spv[4*i:]) }
		consts := map[uint32]uint32{}
		var atomics, barriers int
		for i := 5; i < len(spv)/4; {
			op, n := w(i)&0xffff, int(w(i)>>16)
			if n == 0 {
				t.Fatal("zero-length instruction")
			}
			switch {
			case op == 43 && n == 4: // OpConstant: type, id, value
				consts[w(i+2)] = w(i + 3)
			case op == 17 && w(i+1) == 5346: // OpCapability VulkanMemoryModelDeviceScope
				t.Errorf("%s: declares VulkanMemoryModelDeviceScope", tc.name)
			case op >= 229 && op <= 242 && op != 231 && op != 232 && op != 233: // atomics with a result: type, id, pointer, scope
				atomics++
				if got := consts[w(i+4)]; got != tc.scope && got != 2 {
					t.Errorf("%s: atomic with scope %d, want %d (or Workgroup 2)", tc.name, got, tc.scope)
				}
			case op == 225: // OpMemoryBarrier: scope, semantics
				barriers++
				if got := consts[w(i+1)]; got != tc.scope && got != 2 {
					t.Errorf("%s: memory barrier with scope %d, want %d", tc.name, got, tc.scope)
				}
			case op == 224: // OpControlBarrier: execution, memory, semantics
				barriers++
				if got := consts[w(i+2)]; got != tc.scope && got != 2 {
					t.Errorf("%s: control barrier with scope %d, want %d", tc.name, got, tc.scope)
				}
			}
			i += n
		}
		if atomics < 6 || barriers < 2 {
			t.Errorf("%s: found %d atomics and %d barriers; the scan is not seeing the module", tc.name, atomics, barriers)
		}
	}
}

// Metal's 1D textures have no mipmaps and no level or bias overload of sample, so SampleLevel and SampleBias on Texture1D and
// Texture1DArray leave the argument out; 2D textures keep it.
func TestMSLOneDimensionalSampleHasNoLevel(t *testing.T) {
	const src = `Texture1D<float4> T : register(t0);
Texture1DArray<float4> A : register(t1);
Texture2D<float4> B : register(t2);
SamplerState S : register(s5);
RWStructuredBuffer<float4> O : register(u7);
[numthreads(1, 1, 1)] void main() { O[0] = T.SampleLevel(S, 0.5, 0) + A.SampleLevel(S, float2(0.5, 1), 0) + T.SampleBias(S, 0.5, 1) + B.SampleLevel(S, float2(0.5, 0.5), 0); }`
	res := backlogCompile(t, "t1d.hlsl", src, "cs_6_6", oneshader.TargetMSL)
	msl := string(backlogBlob(t, res, oneshader.TargetMSL))
	for _, want := range []string{"T.sample(S, 0.5f)", "A.sample(S, "} {
		if !strings.Contains(msl, want) {
			t.Errorf("MSL lacks %q:\n%s", want, msl)
		}
	}
	if n := strings.Count(msl, "level("); n != 1 {
		t.Errorf("%d level arguments, want 1 (the 2D texture's):\n%s", n, msl)
	}
	if strings.Contains(msl, "bias(") {
		t.Errorf("a 1D sample has a bias argument:\n%s", msl)
	}
}

// (S)0 and (S)x convert the scalar to every member (previously OSH0399, an internal error).
func TestScalarCastToStruct(t *testing.T) {
	const src = `struct In { float2 v; uint k; };
struct S { float a; int2 b; In n; float3 c[2]; bool f; };
RWStructuredBuffer<float> Out : register(u0);
[numthreads(1,1,1)] void main(uint3 id : SV_DispatchThreadID) {
  S z = (S)0; S w = (S)2.5; z.a = id.x;
  Out[0] = z.a + z.b.x + w.n.v.y + w.c[1].z + (w.f ? 1.0 : 0.0);
}`
	backlogCompile(t, "zc.hlsl", src, "cs_6_6", oneshader.TargetSPIRV, oneshader.TargetMSL, oneshader.TargetWGSL, oneshader.TargetDXIL)
}

// A resource variable chosen by a branch is used once per candidate; a rebinding inside a loop is refused with a message that says so.
func TestBranchSelectedResources(t *testing.T) {
	const src = `[[vk::binding(0)]] Texture2D<float4> A;
[[vk::binding(1)]] Texture2D<float4> B;
[[vk::binding(2)]] SamplerState S;
[[vk::binding(3)]] cbuffer C { int c; int d; };
float4 main(float2 uv : TEXCOORD0) : SV_Target {
  Texture2D<float4> t = c > 0 ? A : B;
  Texture2D<float4> u;
  if (d > 1) u = A; else u = B;
  if (c > 5) { u = B; }
  return t.Sample(S, uv) + u.Load(int3(0, 0, 0));
}`
	res := backlogCompile(t, "sel.hlsl", src, "ps_6_6", oneshader.TargetSPIRV, oneshader.TargetMSL, oneshader.TargetWGSL, oneshader.TargetDXIL)
	// Three selections, so no select instruction can have produced an image: the texture is sampled once per candidate.
	msl := string(backlogBlob(t, res, oneshader.TargetMSL))
	if n := strings.Count(msl, ".sample("); n != 2 {
		t.Errorf("MSL samples %d times, want 2 (one per candidate of t)", n)
	}
	r, _ := oneshader.Compile([]byte(`[[vk::binding(0)]] Texture2D<float4> A;
[[vk::binding(1)]] Texture2D<float4> B;
[[vk::binding(2)]] cbuffer C { int c; };
float4 main() : SV_Target {
  Texture2D<float4> t = A;
  for (int i = 0; i < c; i++) { t = B; }
  return t.Load(int3(0, 0, 0));
}`), backlogStage("ps_6_6"), oneshader.WithTargets(oneshader.TargetSPIRV))
	if r == nil || r.Success() {
		t.Fatal("rebinding a resource inside a loop compiled")
	}
	if msg := r.Diagnostics[0].Message; !strings.Contains(msg, "loop") {
		t.Errorf("diagnostic %q does not mention the loop", msg)
	}
}

// RWByteAddressBuffer.InterlockedAdd64 and kin (shader model 6.6): SPIR-V and DXIL compile them, Metal only the unsigned minimum and
// maximum, WGSL none.
func TestByteAddress64BitAtomics(t *testing.T) {
	const src = `[[vk::binding(0)]] RWByteAddressBuffer U;
[numthreads(8,1,1)] void main(uint3 id : SV_DispatchThreadID) {
  uint64_t o;
  U.InterlockedAdd64(0, 5ull, o);
  U.InterlockedMax64(8, (uint64_t)id.x);
  U.InterlockedCompareExchange64(16, 1ull, 2ull, o);
  U.Store2(24, uint2((uint)o, (uint)(o >> 32)));
}`
	backlogCompile(t, "a64.hlsl", src, "cs_6_6", oneshader.TargetSPIRV, oneshader.TargetDXIL)
	for target, code := range map[oneshader.Target]string{oneshader.TargetMSL: "OSH5102", oneshader.TargetWGSL: "OSH5202"} {
		r, _ := oneshader.Compile([]byte(src), backlogStage("cs_6_6"), oneshader.WithTargets(target))
		if r == nil || r.Success() || string(r.Diagnostics[0].Code) != code {
			t.Errorf("%v: want error %s, got %+v", target, code, r)
		}
	}
	backlogCompile(t, "a64m.hlsl", `[[vk::binding(0)]] RWByteAddressBuffer U;
[numthreads(8,1,1)] void main(uint3 id : SV_DispatchThreadID) { U.InterlockedMax64(8 * id.x, (uint64_t)id.x); U.InterlockedMin64(0, 5ull); }`, "cs_6_6", oneshader.TargetMSL)
}

// ResourceDescriptorHeap and SamplerDescriptorHeap are unbounded arrays: a runtime array in SPIR-V, an unbounded range in DXIL.
func TestDescriptorHeapsAreUnboundedArrays(t *testing.T) {
	res := backlogCompile(t, "heap.hlsl", `[[vk::binding(0)]] RWStructuredBuffer<float> o;
[numthreads(8,1,1)] void main(uint3 id : SV_DispatchThreadID) {
  Texture2D<float4> t = ResourceDescriptorHeap[id.x];
  SamplerState s = SamplerDescriptorHeap[id.x];
  o[id.x] = t.SampleLevel(s, float2(0, 0), 0).x;
}`, "cs_6_6", oneshader.TargetSPIRV, oneshader.TargetDXIL)
	spv := backlogBlob(t, res, oneshader.TargetSPIRV)
	runtimeArrays := 0
	for i := 5 * 4; i+4 <= len(spv); {
		w := uint32(spv[i]) | uint32(spv[i+1])<<8 | uint32(spv[i+2])<<16 | uint32(spv[i+3])<<24
		n := int(w >> 16)
		if n == 0 {
			break
		}
		if w&0xffff == 29 { // OpTypeRuntimeArray
			runtimeArrays++
		}
		i += 4 * n
	}
	if runtimeArrays < 3 { // the output buffer's array and one for each heap
		t.Errorf("SPIR-V has %d runtime arrays, want at least 3", runtimeArrays)
	}
	heaps := 0
	for _, r := range res.Reflection.Resources {
		if r.Heap != oneshader.HeapNone {
			heaps++
			if r.Count != 0 {
				t.Errorf("heap %s has count %d, want 0 (unbounded)", r.Name, r.Count)
			}
			if len(r.Slots) < 2 {
				t.Errorf("heap %s has slots %+v, want SPIR-V and DXIL", r.Name, r.Slots)
			}
		}
	}
	if heaps != 2 {
		t.Errorf("%d heaps reflected, want 2", heaps)
	}
}

// Integer and bool matrices compile on every target (arrays of row vectors); a column-major one in a buffer, and any bool
// matrix in a buffer, is OSH0332 as DXC refuses them.
func TestIntAndBoolMatrices(t *testing.T) {
	const src = `[[vk::binding(0)]] RWStructuredBuffer<int> O;
[numthreads(1,1,1)] void main() {
  int2x3 a = int2x3(O[1], 2, 3, 4, 5, 6);
  int3x2 b = int3x2(1, 2, 3, 4, 5, 6);
  int2x2 c = mul(a, b);
  int3x2 tr = transpose(a);
  bool2x2 m = bool2x2(O[2] > 0, true, false, true);
  O[0] = c[1][1] + tr[2][1] + (m[1][1] ? 1 : 0);
}`
	backlogCompile(t, "m.hlsl", src, "cs_6_6", oneshader.TargetSPIRV, oneshader.TargetMSL, oneshader.TargetWGSL)
	for _, ty := range []string{"int2x2", "bool2x2"} {
		r, _ := oneshader.Compile([]byte("RWStructuredBuffer<"+ty+"> O;\n[numthreads(1,1,1)] void main() { O[0] = "+ty+"(1, 0, 0, 1); }"),
			backlogStage("cs_6_6"), oneshader.WithTargets(oneshader.TargetSPIRV))
		if r == nil || r.Success() || string(r.Diagnostics[0].Code) != "OSH0332" {
			t.Errorf("%s in a buffer: want OSH0332, got %+v", ty, r)
		}
	}
	backlogCompile(t, "rm.hlsl", `struct B { row_major int2x3 m; int k; };
[[vk::binding(0)]] RWStructuredBuffer<B> O;
[numthreads(1,1,1)] void main() { O[0].m = int2x3(1, 2, 3, 4, 5, 6); O[0].k = O[0].m[1][2]; }`, "cs_6_6", oneshader.TargetSPIRV, oneshader.TargetMSL, oneshader.TargetWGSL)
}
