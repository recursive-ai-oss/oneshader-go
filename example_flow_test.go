package oneshader_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"recursiveai.org/go/oneshader"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/pipeline"
)

const flowShader = `
cbuffer Params : register(b0) { float4 Scale; };
RWStructuredBuffer<float4> Data : register(u1);

[shader("compute")] [numthreads(64, 1, 1)]
void Scale4(uint3 id : SV_DispatchThreadID) { Data[id.x] = Data[id.x] * Scale; }
`

func ExampleResult_Find() {
	res, err := oneshader.Compile([]byte(flowShader), oneshader.WithTargets(oneshader.TargetSPIRV, oneshader.TargetWGSL))
	if err != nil {
		fmt.Println(err)
		return
	}
	spirv, _ := res.Find("Scale4", oneshader.TargetSPIRV)
	_, hasMSL := res.Find("Scale4", oneshader.TargetMSL)
	fmt.Println(spirv.Entry, spirv.Stage, spirv.Target, spirv.Data[0] == 0x03 && spirv.Data[3] == 0x07, hasMSL)
	// Output: Scale4 Compute spirv true false
}

func ExampleCompileContext() {
	ctx, cancel := context.WithCancel(context.Background())
	cancel() // a build that was interrupted
	_, err := oneshader.CompileContext(ctx, []byte(flowShader), oneshader.WithTargets(oneshader.TargetSPIRV))
	fmt.Println(errors.Is(err, context.Canceled))
	// Output: true
}

func ExampleReflection() {
	res, _ := oneshader.Compile([]byte(flowShader), oneshader.WithTargets(oneshader.TargetSPIRV))
	r := res.Reflection
	for _, rs := range r.Resources {
		fmt.Println(rs.Name, rs.Kind, rs.Slots[0].Set, rs.Slots[0].Binding)
	}
	ep := r.EntryPoints[0]
	fmt.Println(ep.Name, ep.WorkgroupSize, ep.UsedResources)
	// Output:
	// Params ConstantBuffer 0 0
	// Data StorageBuffer 0 1
	// Scale4 [64 1 1] [Params Data]
}

// A reflection is plain text: write it next to the blobs, read it back later without the compiler.
func ExampleReflection_WriteTo() {
	res, _ := oneshader.Compile([]byte(flowShader), oneshader.WithTargets(oneshader.TargetSPIRV))
	var buf bytes.Buffer
	if _, err := res.Reflection.WriteTo(&buf); err != nil {
		fmt.Println(err)
		return
	}
	back, err := oneshader.ReadReflection(&buf)
	fmt.Println(err, back.Equal(res.Reflection))
	// Output: <nil> true
}

// A renderer needs descriptor set layouts, not reflection; the pipeline package converts.
func ExampleReflection_EntryLayout() {
	res, _ := oneshader.Compile([]byte(flowShader), oneshader.WithTargets(oneshader.TargetSPIRV))
	entry, err := res.Reflection.EntryLayout("Scale4")
	if err != nil {
		fmt.Println(err)
		return
	}
	l, err := pipeline.New(entry)
	if err != nil {
		fmt.Println(err)
		return
	}
	vk := l.Vulkan(pipeline.VulkanOptions{})
	for _, set := range vk.SetLayouts {
		for _, b := range set.Bindings {
			fmt.Println(set.Set, b.Binding, b.Name, b.DescriptorType)
		}
	}
	// Output:
	// 0 0 Params 6
	// 0 1 Data 7
}

func ExampleWithSpecConstant() {
	src := []byte(`[[vk::constant_id(1)]] const uint Tile = 8;
RWStructuredBuffer<uint> o;
[shader("compute")] [numthreads(1, 1, 1)] void CS() { o[0] = Tile; }`)
	open, _ := oneshader.Compile(src, oneshader.WithTargets(oneshader.TargetSPIRV))
	fixed, _ := oneshader.Compile(src, oneshader.WithTargets(oneshader.TargetSPIRV), oneshader.WithSpecConstant("Tile", 16))
	fmt.Println(len(open.Reflection.SpecConstants), len(fixed.Reflection.SpecConstants))
	// Output: 1 0
}

// ReflectedTypeFromLayout describes a type the way reflection describes a buffer element, for code that
// builds layouts itself.
func ExampleReflectedTypeFromLayout() {
	t := layout.Array(layout.Vector(layout.Scalar(layout.Float), 3), 4)
	l, err := layout.Compute(t, layout.RulesStorage, layout.Options{})
	if err != nil {
		fmt.Println(err)
		return
	}
	r := oneshader.ReflectedTypeFromLayout(l)
	fmt.Println(r.Kind, r.Size, r.ArrayLength, r.ArrayStride, r.Element.Kind, r.Element.Components)
	// Output: Array 64 4 16 Vector 3
}

// The JSON document is the form `oneshader --reflect` writes; encoding/json reads it back.
func ExampleReflection_AppendJSON() {
	res, _ := oneshader.Compile([]byte(flowShader), oneshader.WithTargets(oneshader.TargetSPIRV))
	doc := res.Reflection.AppendJSON(nil)
	var back oneshader.Reflection
	err := json.Unmarshal(doc, &back)
	fmt.Println(err, back.Equal(res.Reflection))
	// Output: <nil> true
}
