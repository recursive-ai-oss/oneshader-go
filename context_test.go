package oneshader

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"testing"
	"testing/fstest"
	"time"
)

const ctxSimple = "[shader(\"compute\")] [numthreads(1, 1, 1)] void CSMain() { }\n"

func ctxBigSource(n int) []byte {
	var b strings.Builder
	b.WriteString("RWStructuredBuffer<uint> o;\n" + hostileEntry)
	for i := 0; i < n; i++ {
		fmt.Fprintf(&b, "x += o[%d & 7] * %d;\n", i, i)
	}
	b.WriteString("o[0] = x; }\n")
	return []byte(b.String())
}

func TestCompileContextAlreadyCancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	res, err := CompileContext(ctx, []byte(ctxSimple), WithTargets(TargetSPIRV))
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if res == nil || len(res.Blobs) != 0 || res.Reflection != nil {
		t.Fatalf("a cancelled compile must hand out nothing, got %+v", res)
	}
}

func TestCompileContextCancelsWhileRunning(t *testing.T) {
	src := ctxBigSource(40000)
	// Without cancellation the source compiles; with it the compile ends early with the context's error.
	start := time.Now()
	if _, err := Compile(src, WithTargets(TargetSPIRV)); err != nil {
		t.Fatalf("uncancelled compile: %v", err)
	}
	full := time.Since(start)
	ctx, cancel := context.WithTimeout(context.Background(), full/20)
	defer cancel()
	start = time.Now()
	res, err := CompileContext(ctx, src, WithTargets(TargetSPIRV))
	took := time.Since(start)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v, want context.DeadlineExceeded", err)
	}
	if len(res.Blobs) != 0 {
		t.Fatal("blobs after cancellation")
	}
	if took > full/2+50*time.Millisecond {
		t.Fatalf("cancelled compile took %v of a full %v", took, full)
	}
}

func TestCompileContextNotCancelledMatchesCompile(t *testing.T) {
	a, err := Compile([]byte(ctxSimple), WithTargets(TargetSPIRV, TargetWGSL))
	if err != nil {
		t.Fatal(err)
	}
	b, err := CompileContext(context.Background(), []byte(ctxSimple), WithTargets(TargetSPIRV, TargetWGSL))
	if err != nil {
		t.Fatal(err)
	}
	if len(a.Blobs) != len(b.Blobs) || len(a.Blobs) != 2 {
		t.Fatalf("blobs %d and %d", len(a.Blobs), len(b.Blobs))
	}
	for i := range a.Blobs {
		if string(a.Blobs[i].Data) != string(b.Blobs[i].Data) {
			t.Fatalf("blob %d differs", i)
		}
	}
}

func TestCompileFSAndFileContextCancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	dir := t.TempDir()
	path := dir + "/a.hlsl"
	if err := os.WriteFile(path, []byte(ctxSimple), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := CompileFileContext(ctx, path); !errors.Is(err, context.Canceled) {
		t.Fatalf("CompileFileContext: %v", err)
	}
	if _, err := CompileFSContext(ctx, fstest.MapFS{"a.hlsl": {Data: []byte(ctxSimple)}}, "a.hlsl"); !errors.Is(err, context.Canceled) {
		t.Fatalf("CompileFSContext: %v", err)
	}
	// A file that cannot be read stays a diagnostic, cancelled or not.
	if _, err := CompileFileContext(context.Background(), dir+"/missing.hlsl"); err == nil || errors.Is(err, context.Canceled) {
		t.Fatalf("missing file: %v", err)
	}
}

func TestCacheCompileStopsWithContext(t *testing.T) {
	c := NewCache(4)
	src := ctxBigSource(40000)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	if _, err := c.Compile(ctx, src, WithTargets(TargetSPIRV)); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v", err)
	}
	if c.Len() != 0 {
		t.Fatal("a cancelled compile was cached")
	}
}

// Compile has no shared state: concurrent compiles of different shaders give the answers they give alone.
func TestCompileConcurrent(t *testing.T) {
	want := map[int]string{}
	srcs := map[int][]byte{}
	for i := 0; i < 8; i++ {
		srcs[i] = []byte(fmt.Sprintf("RWStructuredBuffer<uint> o;\n[shader(\"compute\")] [numthreads(%d, 1, 1)] void CSMain(uint3 id : SV_DispatchThreadID) { o[id.x] = %d; }\n", i+1, i))
		r, err := Compile(srcs[i], WithTargets(TargetSPIRV, TargetMSL, TargetWGSL))
		if err != nil {
			t.Fatal(err)
		}
		var sb strings.Builder
		for _, b := range r.Blobs {
			sb.Write(b.Data)
		}
		want[i] = sb.String()
	}
	var wg sync.WaitGroup
	for g := 0; g < 16; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 8; i++ {
				r, err := Compile(srcs[i], WithTargets(TargetSPIRV, TargetMSL, TargetWGSL))
				if err != nil {
					t.Error(err)
					return
				}
				var sb strings.Builder
				for _, b := range r.Blobs {
					sb.Write(b.Data)
				}
				if sb.String() != want[i] {
					t.Errorf("shader %d differs under concurrency", i)
				}
			}
		}()
	}
	wg.Wait()
}

func TestBlobTextAndWriteTo(t *testing.T) {
	res, err := Compile([]byte(ctxSimple), WithTargets(TargetWGSL))
	if err != nil {
		t.Fatal(err)
	}
	b := res.Blobs[0]
	if !strings.Contains(string(b.Data), "@compute") {
		t.Fatalf("WGSL text: %q", string(b.Data))
	}
	var sb strings.Builder
	n, err := b.WriteTo(&sb)
	if err != nil || int(n) != len(b.Data) || sb.String() != string(b.Data) {
		t.Fatalf("WriteTo: %d %v", n, err)
	}
}

func TestReflectionUsesSubgroups(t *testing.T) {
	plain, _ := Compile([]byte(ctxSimple), WithTargets(TargetSPIRV))
	if plain.Reflection.UsesSubgroups() || plain.Reflection.EntryPoints[0].UsesSubgroups() {
		t.Fatal("no subgroup operation used")
	}
	wave, err := Compile([]byte("RWStructuredBuffer<uint> o;\n[shader(\"compute\")] [numthreads(32, 1, 1)] void CS(uint3 id : SV_DispatchThreadID) { o[id.x] = WaveActiveSum(id.x); }\n"), WithTargets(TargetSPIRV))
	if err != nil {
		t.Fatal(err)
	}
	if !wave.Reflection.UsesSubgroups() || !wave.Reflection.EntryPoints[0].UsesSubgroups() {
		t.Fatal("WaveActiveSum is a subgroup operation")
	}
}
