package pipeline_test

import (
	"math"
	"testing"
	"time"

	"recursiveai.org/go/oneshader/pipeline"
	"recursiveai.org/go/oneshader/shader"
)

// Entry layouts come from files and generated code, so New and the conversions must answer hostile ones with
// an error or a layout, never a panic, and in time proportional to their size.
func TestNewSurvivesHostileLayouts(t *testing.T) {
	huge := make([]pipeline.Resource, 20000)
	for i := range huge {
		huge[i] = pipeline.Resource{Name: "r", Kind: shader.ResourceKind(i % 40), Set: uint32(i % 7), Binding: uint32(i),
			Count: math.MaxUint32, Stages: shader.StageSet(i % 9), MetalIndex: uint32(i)}
	}
	members := make([]pipeline.PushMember, 5000)
	for i := range members {
		members[i] = pipeline.PushMember{Offset: math.MaxUint32 - uint32(i), Size: math.MaxUint32, Type: "x"}
	}
	attrs := make([]pipeline.VertexAttribute, 3000)
	for i := range attrs {
		attrs[i] = pipeline.VertexAttribute{Location: math.MaxUint32, Format: "no-such-format", Offset: math.MaxUint32}
	}
	cases := map[string][]*pipeline.EntryLayout{
		"none":              nil,
		"nil entry":         {nil},
		"two nils":          {nil, nil},
		"empty":             {{}},
		"bad stage":         {{Name: "x", Stage: shader.Stage(200)}},
		"same stage twice":  {{Name: "a", Stage: shader.Compute}, {Name: "b", Stage: shader.Compute}},
		"huge resources":    {{Name: "a", Stage: shader.Compute, Resources: huge}},
		"huge push block":   {{Name: "a", Stage: shader.Compute, Push: &pipeline.PushBlock{Name: "p", Size: math.MaxUint32, Members: members}}},
		"hostile vertex":    {{Name: "v", Stage: shader.Vertex, Vertex: &pipeline.VertexLayout{Stride: math.MaxUint32, Attributes: attrs}}},
		"zero unbounded":    {{Name: "a", Stage: shader.Pixel, Resources: []pipeline.Resource{{Name: "u", Kind: shader.SampledTexture, Unbounded: true, Heap: 200, HeapKinds: []shader.ResourceKind{250}}}}},
		"conflicting slots": {{Name: "a", Stage: shader.Vertex, Resources: huge[:50]}, {Name: "b", Stage: shader.Pixel, Resources: huge[:50]}},
	}
	for name, entries := range cases {
		t.Run(name, func(t *testing.T) {
			start := time.Now()
			l, err := pipeline.New(entries...)
			if err == nil {
				_ = l.Vulkan(pipeline.VulkanOptions{})
				_, _ = l.Metal()
				_, _ = l.WebGPU(pipeline.WebGPUOptions{})
				_ = l.Bindings(pipeline.BindingOptions{})
			}
			if d := time.Since(start); d > 5*time.Second {
				t.Errorf("took %v", d)
			}
		})
	}
	// NewUnion takes any number of entry points; a thousand of them must not go quadratic in a way that matters.
	many := make([]*pipeline.EntryLayout, 1000)
	for i := range many {
		many[i] = &pipeline.EntryLayout{Name: "e", Stage: shader.Compute, Resources: huge[:20]}
	}
	start := time.Now()
	if l, err := pipeline.NewUnion(many, pipeline.UnionOptions{}); err == nil {
		_ = l.Vulkan(pipeline.VulkanOptions{})
	}
	if d := time.Since(start); d > 10*time.Second {
		t.Errorf("a union of %d entries took %v", len(many), d)
	}
}
