package pipeline_test

import (
	"errors"
	"fmt"
	"testing"

	"recursiveai.org/go/oneshader/pipeline"
	"recursiveai.org/go/oneshader/shader"
)

func spriteEntries() (*pipeline.EntryLayout, *pipeline.EntryLayout) {
	frame := pipeline.Resource{Name: "Frame", Kind: shader.ConstantBuffer, Set: 0, Binding: 0, Count: 1, MetalIndex: pipeline.NoIndex}
	vs := frame
	vs.Stages = shader.StagesVertex
	ps := frame
	ps.Stages = shader.StagesPixel
	tex := pipeline.Resource{Name: "Tex", Kind: shader.SampledTexture, Set: 0, Binding: 1, Count: 1, Stages: shader.StagesPixel,
		Dimension: pipeline.Dim2D, Texel: pipeline.TexelFloat, MetalIndex: pipeline.NoIndex}
	return &pipeline.EntryLayout{Name: "VS", Stage: shader.Vertex, Resources: []pipeline.Resource{vs},
			Vertex: &pipeline.VertexLayout{Stride: 20, Attributes: []pipeline.VertexAttribute{{Location: 0, Format: "float32x3", Offset: 0}, {Location: 1, Format: "float32x2", Offset: 12}}}},
		&pipeline.EntryLayout{Name: "PS", Stage: shader.Pixel, Resources: []pipeline.Resource{ps, tex}}
}

func Example() {
	vs, ps := spriteEntries()
	l, err := pipeline.New(vs, ps)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, set := range l.Vulkan(pipeline.VulkanOptions{}).SetLayouts {
		for _, b := range set.Bindings {
			fmt.Printf("set %d binding %d: type %d x%d stages %#x\n", set.Set, b.Binding, b.DescriptorType, b.Count, b.StageFlags)
		}
	}
	// Output:
	// set 0 binding 0: type 6 x1 stages 0x11
	// set 0 binding 1: type 2 x1 stages 0x10
}

func TestConflictsAreValues(t *testing.T) {
	vs, ps := spriteEntries()
	ps.Resources[1].Kind = shader.ConstantBuffer
	ps.Resources[1].Binding = 0
	ps.Resources[1].Name = "Other"
	_, err := pipeline.New(vs, ps)
	if !errors.Is(err, pipeline.ResourceConflict) {
		t.Fatalf("want ResourceConflict, got %v", err)
	}
	if _, err := pipeline.New(vs, vs); !errors.Is(err, pipeline.DuplicateStage) {
		t.Fatalf("want DuplicateStage, got %v", err)
	}
	if _, err := pipeline.NewUnion([]*pipeline.EntryLayout{vs, vs}, pipeline.UnionOptions{}); err != nil {
		t.Fatalf("union of one entry twice: %v", err)
	}
	if _, err := pipeline.New(); !errors.Is(err, pipeline.NoEntryPoints) {
		t.Fatalf("want NoEntryPoints, got %v", err)
	}
}

func TestMetalNeedsMSL(t *testing.T) {
	vs, ps := spriteEntries()
	l, _ := pipeline.New(vs, ps)
	if _, err := l.Metal(); !errors.Is(err, pipeline.MissingTarget) {
		t.Fatalf("want MissingTarget, got %v", err)
	}
	if _, err := l.WebGPU(pipeline.WebGPUOptions{}); err != nil {
		t.Fatal(err)
	}
}

func TestVertexSplitAndOverrides(t *testing.T) {
	vs, _ := spriteEntries()
	s, err := vs.Vertex.Split([]pipeline.VertexStream{{FirstLocation: 0, Stride: 12}, {FirstLocation: 1, Stride: 8, Step: pipeline.StepInstance}}, pipeline.VertexOverrides{})
	if err != nil {
		t.Fatal(err)
	}
	if got := s.Streams[1].Attributes[0].Offset; got != 0 {
		t.Fatalf("stream 1 offset %d, want 0", got)
	}
	m, err := s.Metal(30)
	if err != nil || m[1].BufferIndex != 29 || m[1].StepFunction != pipeline.MetalStepPerInstance {
		t.Fatalf("metal %+v %v", m, err)
	}
	if _, err := vs.Vertex.Split([]pipeline.VertexStream{{FirstLocation: 0, Stride: 8}}, pipeline.VertexOverrides{}); !errors.Is(err, pipeline.InvalidVertexInput) {
		t.Fatalf("stride too small: %v", err)
	}
	off := uint32(14)
	_, err = vs.Vertex.WithOverrides(pipeline.VertexOverrides{Attributes: map[uint32]pipeline.AttributeOverride{1: {Offset: &off}}})
	if !errors.Is(err, pipeline.InvalidVertexInput) {
		t.Fatalf("misaligned offset: %v", err)
	}
}

func TestSpecValues(t *testing.T) {
	e := &pipeline.EntryLayout{Spec: []pipeline.SpecConstant{{Name: "A", ID: 3, Type: pipeline.SpecFloat, Default: 0x3fc00000, MetalIndex: 3}}}
	v := pipeline.NewSpecValues(e)
	if err := v.SetInt("A", 1); err == nil {
		t.Fatal("setting a float constant as int must fail")
	}
	if err := v.SetFloat("A", 2.5); err != nil {
		t.Fatal(err)
	}
	if d := v.Vulkan().Data; len(d) != 4 || d[2] != 0x20 || d[3] != 0x40 {
		t.Fatalf("data %v", d)
	}
	if got := v.WebGPU()["3"]; got != 2.5 {
		t.Fatalf("webgpu %v", got)
	}
}
