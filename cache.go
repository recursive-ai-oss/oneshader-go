package oneshader

import (
	"container/list"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"sync"

	"recursiveai.org/go/oneshader/preprocess"
)

// DefaultCacheEntries is the number of results a Cache keeps when the caller has no reason to choose another.
const DefaultCacheEntries = 256

// ErrCacheSize is returned by NewCache for a limit below 1.
var ErrCacheSize = errors.New("oneshader: a cache must keep at least one result")

// CacheStats counts what a Cache answered.
type CacheStats struct {
	// Hits counts calls answered from memory, including callers that shared another caller's compile.
	Hits uint64
	// Misses counts compiles the cache started and finished or abandoned after the start; calls refused
	// before any work (a cancelled context, an unreadable main file) count neither.
	Misses uint64
}

// Cache remembers compile results so a tool that recompiles on every file change (hot reload, a watch
// loop, an editor) only pays for what changed. It is safe for concurrent use; callers asking for the same
// key at the same moment share one compile, and different keys compile in parallel.
//
// A result is found again when the source, its name and every option that affects the output are equal and
// every file the compile read through #include still resolves to the same path with the same bytes, and
// every place an earlier compile searched without finding a file still lacks it. A changed include, a file
// appearing earlier on the search path or a removed include therefore compiles again, with no
// timestamps involved. Results, error results included, are kept up to the limit given to NewCache; the
// least recently used goes first.
//
// The *Result a call returns is shared with other callers of the same key: treat it, its blobs and its
// reflection as read-only.
type Cache struct {
	max int

	mu       sync.Mutex
	entries  map[[32]byte]*list.Element
	order    *list.List // front = most recently used
	inflight map[[32]byte]*flight
	stats    CacheStats
}

type cacheEntry struct {
	key  [32]byte
	res  *Result
	err  error
	deps []dep
}

type flight struct {
	done      chan struct{}
	res       *Result
	err       error
	abandoned bool // the leader's context ended; waiters compile for themselves
}

// dep is one answer an include resolver gave during a compile.
type dep struct {
	req   preprocess.IncludeRequest
	found bool
	path  string
	hash  [32]byte
}

// NewCache returns a Cache that keeps at most maxEntries results; DefaultCacheEntries is a good value. A
// limit below 1 is ErrCacheSize.
func NewCache(maxEntries int) (*Cache, error) {
	if maxEntries < 1 {
		return nil, fmt.Errorf("%w (got %d)", ErrCacheSize, maxEntries)
	}
	return &Cache{max: maxEntries, entries: map[[32]byte]*list.Element{}, order: list.New(), inflight: map[[32]byte]*flight{}}, nil
}

// Len returns the number of results kept.
func (c *Cache) Len() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.order.Len()
}

// Stats returns the hit and miss counts so far.
func (c *Cache) Stats() CacheStats {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.stats
}

// Clear drops every kept result. Compiles in progress finish and are kept.
func (c *Cache) Clear() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.entries = map[[32]byte]*list.Element{}
	c.order.Init()
}

// Compile is oneshader.Compile through the cache. A cancelled ctx, before the call or while it waits for
// another caller's compile, returns ctx.Err() and caches nothing; a compile that ctx ends is abandoned at
// its next include lookup and caches nothing either.
func (c *Cache) Compile(ctx context.Context, src []byte, opts ...Option) (*Result, error) {
	cfg := config{name: "main.hlsl"}
	for _, o := range opts {
		o(&cfg)
	}
	return c.compile(ctx, src, &cfg)
}

// CompileFS is oneshader.CompileFS through the cache. A file that cannot be read is the diagnostic
// OSH0003 and is not cached.
func (c *Cache) CompileFS(ctx context.Context, fsys fs.FS, name string, opts ...Option) (*Result, error) {
	src, err := fs.ReadFile(fsys, name)
	if err != nil {
		return unreadable(name, err)
	}
	cfg := config{name: name, includeFS: fsys}
	for _, o := range opts {
		o(&cfg)
	}
	if cfg.includeFS == nil && cfg.resolver == nil {
		cfg.includeFS = fsys
	}
	return c.compile(ctx, src, &cfg)
}

// CompileFile is oneshader.CompileFile through the cache. A file that cannot be read is the diagnostic
// OSH0003 and is not cached.
func (c *Cache) CompileFile(ctx context.Context, path string, opts ...Option) (*Result, error) {
	src, err := os.ReadFile(path)
	if err != nil {
		return unreadable(path, err)
	}
	cfg := config{name: filepath.ToSlash(path)}
	for _, o := range opts {
		o(&cfg)
	}
	if cfg.resolver == nil && cfg.includeFS == nil {
		cfg.resolver = &preprocess.SearchPath{Dirs: cfg.includeDirs, Read: func(p string) ([]byte, error) {
			return os.ReadFile(filepath.FromSlash(p))
		}}
	}
	return c.compile(ctx, src, &cfg)
}

func unreadable(path string, err error) (*Result, error) {
	d := Diagnostic{Severity: SeverityError, Code: CodeFileNotReadable, Message: "cannot read " + path + ": " + err.Error()}
	return &Result{Diagnostics: []Diagnostic{d}, Files: []string{path}}, &DiagnosticsError{Diagnostics: []Diagnostic{d}}
}

func (c *Cache) compile(ctx context.Context, src []byte, cfg *config) (*Result, error) {
	// Fold an fs.FS into a resolver so one wrapper sees every lookup.
	var inner IncludeResolver
	switch {
	case cfg.resolver != nil:
		inner = cfg.resolver
	case cfg.includeFS != nil:
		inner = preprocess.FSResolver(cfg.includeFS, cfg.includeDirs...)
	}
	key := cacheKey(src, cfg)
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		c.mu.Lock()
		if el, ok := c.entries[key]; ok {
			e := el.Value.(*cacheEntry)
			c.mu.Unlock()
			if depsHold(ctx, inner, e.deps) {
				c.mu.Lock()
				if cur, ok := c.entries[key]; ok && cur == el {
					c.order.MoveToFront(el)
				}
				c.stats.Hits++
				c.mu.Unlock()
				return e.res, e.err
			}
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			c.mu.Lock()
			if cur, ok := c.entries[key]; ok && cur == el {
				c.order.Remove(el)
				delete(c.entries, key)
			}
		}
		if f, ok := c.inflight[key]; ok {
			c.mu.Unlock()
			select {
			case <-f.done:
			case <-ctx.Done():
				return nil, ctx.Err()
			}
			if f.abandoned {
				continue
			}
			c.mu.Lock()
			c.stats.Hits++
			c.mu.Unlock()
			return f.res, f.err
		}
		f := &flight{done: make(chan struct{})}
		c.inflight[key] = f
		c.stats.Misses++
		c.mu.Unlock()
		return c.lead(ctx, key, f, src, cfg, inner)
	}
}

// lead runs the compile for a key this caller owns and publishes the outcome to its waiters.
func (c *Cache) lead(ctx context.Context, key [32]byte, f *flight, src []byte, cfg *config, inner IncludeResolver) (*Result, error) {
	rec := &recorder{ctx: ctx, inner: inner}
	run := *cfg
	run.includeFS = nil
	if inner != nil {
		run.resolver = rec
	}
	res, err := compile(src, &run)

	c.mu.Lock()
	defer c.mu.Unlock()
	delete(c.inflight, key)
	if cerr := ctx.Err(); cerr != nil {
		f.abandoned = true
		close(f.done)
		return nil, cerr
	}
	f.res, f.err = res, err
	if !rec.failed {
		el := c.order.PushFront(&cacheEntry{key: key, res: res, err: err, deps: rec.deps})
		if old, ok := c.entries[key]; ok {
			c.order.Remove(old)
		}
		c.entries[key] = el
		for c.order.Len() > c.max {
			last := c.order.Back()
			c.order.Remove(last)
			delete(c.entries, last.Value.(*cacheEntry).key)
		}
	}
	close(f.done)
	return res, err
}

// recorder wraps the include resolver of one compile: it notes every answer and stops the compile once its
// context ends.
type recorder struct {
	ctx    context.Context
	inner  IncludeResolver
	deps   []dep
	failed bool // a lookup failed for a reason other than "not found"; such a result is not cached
}

func (r *recorder) Resolve(req preprocess.IncludeRequest) (preprocess.IncludeFile, error) {
	if err := r.ctx.Err(); err != nil {
		return preprocess.IncludeFile{}, err
	}
	f, err := r.inner.Resolve(req)
	if cerr := r.ctx.Err(); cerr != nil {
		return preprocess.IncludeFile{}, cerr
	}
	d := dep{req: req}
	switch {
	case err == nil:
		d.found, d.path, d.hash = true, f.Path, sha256.Sum256(f.Data)
	case errors.Is(err, preprocess.ErrNotFound) || errors.Is(err, fs.ErrNotExist):
	default:
		r.failed = true
	}
	r.deps = append(r.deps, d)
	return f, err
}

// depsHold replays the lookups of an earlier compile and reports whether each still answers the same.
func depsHold(ctx context.Context, inner IncludeResolver, deps []dep) bool {
	if len(deps) == 0 {
		return true
	}
	if inner == nil {
		return false
	}
	for _, d := range deps {
		if ctx.Err() != nil {
			return false
		}
		f, err := inner.Resolve(d.req)
		if err != nil {
			if d.found || !(errors.Is(err, preprocess.ErrNotFound) || errors.Is(err, fs.ErrNotExist)) {
				return false
			}
			continue
		}
		if !d.found || f.Path != d.path || sha256.Sum256(f.Data) != d.hash {
			return false
		}
	}
	return true
}

// cacheKey hashes everything but the include resolver that decides the output. Every config field
// appears here or in the list of fields that do not matter; TestCacheKeyCoversConfig fails when a new
// option is added to config without being put in one of the two.
func cacheKey(src []byte, c *config) [32]byte {
	h := sha256.New()
	var tmp [8]byte
	num := func(n uint64) {
		binary.LittleEndian.PutUint64(tmp[:], n)
		h.Write(tmp[:])
	}
	str := func(s string) {
		num(uint64(len(s)))
		h.Write([]byte(s))
	}
	flag := func(b bool) {
		if b {
			num(1)
		} else {
			num(0)
		}
	}
	str(c.name)
	for _, d := range c.defines {
		str(d.Name)
		str(d.Value)
		flag(d.HasValue)
	}
	num(uint64(len(c.defines)))
	for _, d := range c.includeDirs {
		str(d)
	}
	num(uint64(len(c.includeDirs)))
	str(fmt.Sprintf("%+v", c.limits.WithDefaults()))
	num(uint64(c.hlslVersion))
	str(c.profile)
	flag(c.spirv)
	num(uint64(c.spirvMinor))
	for _, t := range c.targets {
		num(uint64(t))
	}
	num(uint64(len(c.targets)))
	flag(c.enable16)
	num(uint64(c.packing))
	str(c.debugRoot)
	flag(c.noOptimize)
	flag(c.dropNames)
	num(uint64(c.debug))
	for _, e := range c.entries {
		str(e.Name)
		num(uint64(e.Stage))
	}
	num(uint64(len(c.entries)))
	for _, sp := range c.specs {
		str(sp.name)
		num(math.Float64bits(sp.value))
	}
	num(uint64(len(c.specs)))
	for _, hp := range []*HeapBinding{c.resHeap, c.sampHeap} {
		flag(hp != nil)
		if hp != nil {
			num(uint64(hp.Binding))
			num(uint64(hp.Set))
		}
	}
	num(uint64(len(src)))
	h.Write(src)
	var out [32]byte
	h.Sum(out[:0])
	return out
}
