package oneshader

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/fstest"
	"time"
)

const cacheSrc = `#include "inc.hlsli"
RWStructuredBuffer<uint> Out : register(u0);
[shader("compute")] [numthreads(1, 1, 1)] void CSMain(uint3 id : SV_DispatchThreadID) { Out[0] = A; }
`

func cacheFS(inc string) fstest.MapFS {
	return fstest.MapFS{"main.hlsl": {Data: []byte(cacheSrc)}, "inc.hlsli": {Data: []byte(inc)}}
}

// A new option added to config must be part of the cache key (or be one of the two resolver fields).
func TestCacheKeyCoversConfig(t *testing.T) {
	known := map[string]bool{"name": true, "defines": true, "resolver": true, "includeFS": true, "includeDirs": true,
		"limits": true, "hlslVersion": true, "profile": true, "spirv": true, "spirvMinor": true, "targets": true,
		"enable16": true, "dxilModel": true, "dxilPixelPos": true, "packing": true, "noOptimize": true, "dropNames": true,
		"debug": true, "debugRoot": true, "entries": true, "specs": true, "resHeap": true, "sampHeap": true}
	typ := reflect.TypeOf(config{})
	for i := 0; i < typ.NumField(); i++ {
		if !known[typ.Field(i).Name] {
			t.Errorf("config.%s is not in cacheKey; add it there and to this list", typ.Field(i).Name)
		}
	}
}

func TestCacheHitAndInvalidate(t *testing.T) {
	c := NewCache(4)
	ctx := context.Background()
	fsys := cacheFS("static const uint A = 1u;\n")
	opts := []Option{WithTargets(TargetSPIRV)}
	a, err := c.CompileFS(ctx, fsys, "main.hlsl", opts...)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := c.CompileFS(ctx, fsys, "main.hlsl", opts...)
	if a != b || c.Stats() != (CacheStats{Hits: 1, Misses: 1}) {
		t.Fatalf("second call: same=%v stats=%+v", a == b, c.Stats())
	}
	// Same text rewritten: still a hit.
	fsys["inc.hlsli"] = &fstest.MapFile{Data: []byte("static const uint A = 1u;\n")}
	if b2, _ := c.CompileFS(ctx, fsys, "main.hlsl", opts...); b2 != a {
		t.Fatal("rewriting an include with the same bytes missed")
	}
	// Changed include: compile again.
	fsys["inc.hlsli"] = &fstest.MapFile{Data: []byte("static const uint A = 2u;\n")}
	n, _ := c.CompileFS(ctx, fsys, "main.hlsl", opts...)
	if n == a || string(n.Blobs[0].Data) == string(a.Blobs[0].Data) {
		t.Fatal("a changed include did not change the result")
	}
	// A file appearing earlier on the search path.
	fsys["main.hlsl"] = &fstest.MapFile{Data: []byte(strings.Replace(cacheSrc, `"inc.hlsli"`, "<inc.hlsli>", 1))}
	fsys["early/inc.hlsli"] = &fstest.MapFile{Data: []byte("static const uint A = 3u;\n")}
	e1, _ := c.CompileFS(ctx, fsys, "main.hlsl", append(opts, WithIncludeDirs("early", "."))...)
	delete(fsys, "early/inc.hlsli")
	fsys["inc.hlsli"] = &fstest.MapFile{Data: []byte("static const uint A = 2u;\n")}
	e2, _ := c.CompileFS(ctx, fsys, "main.hlsl", append(opts, WithIncludeDirs("early", "."))...)
	if e1 == e2 {
		t.Fatal("a removed early file kept the old result")
	}
	// Options are part of the key.
	if o, _ := c.CompileFS(ctx, fsys, "main.hlsl", WithTargets(TargetSPIRV), WithOptimize(false)); o == n {
		t.Fatal("WithOptimize is not part of the key")
	}
}

func TestCacheBounds(t *testing.T) {
	if c := NewCache(0); c.max != DefaultCacheEntries {
		t.Fatalf("NewCache(0) keeps %d, want the default", c.max)
	}
	var zero Cache
	if _, err := zero.Compile(context.Background(), []byte("int x;")); err != nil || zero.Len() != 1 || zero.max != DefaultCacheEntries {
		t.Fatalf("zero Cache: err=%v len=%d max=%d", err, zero.Len(), zero.max)
	}
	c := NewCache(2)
	ctx := context.Background()
	src := []byte("RWStructuredBuffer<uint> O : register(u0);\n[shader(\"compute\")] [numthreads(1,1,1)] void M() { O[0] = V; }\n")
	get := func(v string) *Result {
		r, err := c.Compile(ctx, src, WithTargets(TargetSPIRV), WithDefine("V", v))
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	a := get("1")
	get("2")
	if get("1") != a {
		t.Fatal("hit expected")
	}
	get("3") // evicts 2, the least recently used
	if c.Len() != 2 {
		t.Fatalf("Len = %d", c.Len())
	}
	before := c.Stats().Misses
	get("2")
	if c.Stats().Misses != before+1 {
		t.Fatal("2 should have been evicted")
	}
	c.Clear()
	if c.Len() != 0 {
		t.Fatal("Clear")
	}
}

func TestCacheCancelAndShare(t *testing.T) {
	c := NewCache(4)
	var calls atomic.Int32
	gate := make(chan struct{})
	res := ResolverFunc(func(req IncludeRequest) (IncludeFile, error) {
		calls.Add(1)
		<-gate
		return IncludeFile{Path: "inc.hlsli", Data: []byte("static const uint A = 1u;\n")}, nil
	})
	opts := []Option{WithTargets(TargetSPIRV), WithIncludeResolver(res)}
	ctx := context.Background()

	// Eight callers, one compile.
	var wg sync.WaitGroup
	results := make([]*Result, 8)
	for i := range results {
		wg.Add(1)
		go func() {
			defer wg.Done()
			results[i], _ = c.Compile(ctx, []byte(cacheSrc), opts...)
		}()
	}
	time.Sleep(50 * time.Millisecond)
	close(gate)
	wg.Wait()
	for _, r := range results {
		if r != results[0] || r == nil {
			t.Fatal("callers did not share one result")
		}
	}
	// Each of the 8 either led the one compile or waited for it; later validation replays are not compiles.
	if m := c.Stats().Misses; m != 1 {
		t.Fatalf("misses = %d", m)
	}

	// Cancelled before the call.
	c2 := NewCache(4)
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := c2.Compile(cctx, []byte(cacheSrc), opts...); !errors.Is(err, context.Canceled) || c2.Len() != 0 {
		t.Fatalf("cancel before: %v len %d", err, c2.Len())
	}
	// Cancelled during the compile: the resolver blocks, the context ends, nothing is kept.
	gate2 := make(chan struct{})
	entered := make(chan struct{}, 1)
	blocking := ResolverFunc(func(req IncludeRequest) (IncludeFile, error) {
		entered <- struct{}{}
		<-gate2
		return IncludeFile{Path: "inc.hlsli", Data: []byte("static const uint A = 1u;\n")}, nil
	})
	dctx, dcancel := context.WithCancel(ctx)
	errc := make(chan error, 1)
	go func() {
		_, err := c2.Compile(dctx, []byte(cacheSrc), WithTargets(TargetSPIRV), WithIncludeResolver(blocking))
		errc <- err
	}()
	<-entered
	dcancel()
	close(gate2)
	if err := <-errc; !errors.Is(err, context.Canceled) || c2.Len() != 0 {
		t.Fatalf("cancel during: %v len %d", err, c2.Len())
	}
}
