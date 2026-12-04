package sema

import (
	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

type methodSpec struct {
	min, max int
	ret      func(t *layout.ResourceType, x *syntax.CallExpr) layout.Type
	// sampler: arg 0 must be a sampler (comparison when cmp).
	sampler, cmp bool
}

func elemRet(t *layout.ResourceType, x *syntax.CallExpr) layout.Type {
	if t.Element == nil {
		return tUInt
	}
	return t.Element
}
func floatRet(*layout.ResourceType, *syntax.CallExpr) layout.Type { return tFloat }
func voidRet(*layout.ResourceType, *syntax.CallExpr) layout.Type  { return tVoid }
func gatherRet(t *layout.ResourceType, x *syntax.CallExpr) layout.Type {
	if _, e, _, _ := shapeOf(t.Element); e != nil {
		return layout.Vector(e, 4)
	}
	return layout.Vector(tFloat, 4)
}

var textureMethods = map[string]methodSpec{
	"Sample":                          {2, 5, elemRet, true, false},
	"SampleLevel":                     {3, 4, elemRet, true, false},
	"SampleBias":                      {3, 5, elemRet, true, false},
	"SampleGrad":                      {4, 6, elemRet, true, false},
	"SampleCmp":                       {3, 5, floatRet, true, true},
	"SampleCmpLevelZero":              {3, 4, floatRet, true, true},
	"SampleCmpLevel":                  {4, 5, floatRet, true, true},
	"Gather":                          {2, 4, gatherRet, true, false},
	"GatherRed":                       {2, 4, gatherRet, true, false},
	"GatherGreen":                     {2, 4, gatherRet, true, false},
	"GatherBlue":                      {2, 4, gatherRet, true, false},
	"GatherAlpha":                     {2, 4, gatherRet, true, false},
	"GatherCmp":                       {3, 4, gatherRet, true, true},
	"GatherCmpRed":                    {3, 4, gatherRet, true, true},
	"GatherCmpGreen":                  {3, 4, gatherRet, true, true},
	"GatherCmpBlue":                   {3, 4, gatherRet, true, true},
	"GatherCmpAlpha":                  {3, 4, gatherRet, true, true},
	"CalculateLevelOfDetail":          {2, 2, floatRet, true, false},
	"CalculateLevelOfDetailUnclamped": {2, 2, floatRet, true, false},
	"Load":                            {1, 3, elemRet, false, false},
	"GetDimensions":                   {1, 5, voidRet, false, false},
	"GetSamplePosition":               {1, 1, func(*layout.ResourceType, *syntax.CallExpr) layout.Type { return layout.Vector(tFloat, 2) }, false, false},
}

func (fc *fnCtx) resourceMethod(x *syntax.CallExpr, me *syntax.MemberExpr, t *layout.ResourceType, recv operand, args []operand) operand {
	c := fc.c
	name := me.Member.Text
	unknown := func() operand {
		c.errorf(diag.CodeBadMember, me.Member.Span, "'%s' has no method '%s'", t.String(), name)
		return errOp()
	}
	record := func(ret layout.Type) operand {
		fc.body.Calls[x] = &Callee{Intrinsic: t.Resource.String() + "." + name, Receiver: me.X, Ret: ret}
		return operand{t: ret}
	}
	count := func(min, max int) bool {
		if len(args) < min || len(args) > max {
			want := itoa(min)
			if max != min {
				want += " to " + itoa(max)
			}
			c.errorf(diag.CodeArgumentCount, x.Span(), "'%s.%s' takes %s argument%s but %d were given", t.Resource.String(), name, want, plural(max), len(args))
			return false
		}
		return true
	}
	if anyBad(args) {
		return errOp()
	}
	rk := t.Resource
	switch {
	case rk.IsTexture():
		spec, ok := textureMethods[name]
		if !ok {
			return unknown()
		}
		if rk.IsReadWrite() && name != "Load" && name != "GetDimensions" {
			return unknown()
		}
		if (name == "GetSamplePosition") != (rk == layout.Texture2DMS || rk == layout.Texture2DMSArray) && name == "GetSamplePosition" {
			return unknown()
		}
		min, max := spec.min, spec.max
		if name == "Load" && (rk == layout.Texture2DMS || rk == layout.Texture2DMSArray) {
			min, max = 2, 3
		}
		if !count(min, max) {
			return errOp()
		}
		if spec.sampler {
			if sm, ok := args[0].t.(*layout.SamplerType); !ok {
				c.errorf(diag.CodeTypeMismatch, x.Args[0].Span(), "'%s' needs a sampler as its first argument, not '%s'", name, args[0].t.String())
				return errOp()
			} else if spec.cmp && !sm.Comparison {
				c.errorf(diag.CodeTypeMismatch, x.Args[0].Span(), "'%s' needs a SamplerComparisonState as its first argument", name)
				return errOp()
			} else if !spec.cmp && sm.Comparison {
				c.errorf(diag.CodeTypeMismatch, x.Args[0].Span(), "'%s' needs a SamplerState; a comparison sampler is used with SampleCmp", name)
				return errOp()
			}
		}
		if name == "GetDimensions" {
			for i := range args {
				// The forms with a mip level (three or more arguments) take it first, as a value.
				if i == 0 && len(args) >= 3 && !rk.IsReadWrite() {
					continue
				}
				if !args[i].lv {
					c.errorf(diag.CodeNotAssignable, x.Args[i].Span(), "GetDimensions writes its results to variables; pass a variable")
				}
			}
		}
		return record(spec.ret(t, x))
	case rk == layout.ByteAddressBuffer || rk == layout.RWByteAddressBuffer:
		return fc.byteAddressMethod(x, me, t, args, count, record, unknown)
	case rk == layout.BufferResource || rk == layout.RWBuffer || rk == layout.StructuredBuffer || rk == layout.RWStructuredBuffer ||
		rk == layout.AppendStructuredBuffer || rk == layout.ConsumeStructuredBuffer:
		switch name {
		case "Load":
			if rk == layout.AppendStructuredBuffer || rk == layout.ConsumeStructuredBuffer || !count(1, 2) {
				if rk == layout.AppendStructuredBuffer || rk == layout.ConsumeStructuredBuffer {
					return unknown()
				}
				return errOp()
			}
			return record(t.Element)
		case "GetDimensions":
			max := 1
			if rk.IsStorageBuffer() {
				max = 2
			}
			if !count(1, max) {
				return errOp()
			}
			return record(tVoid)
		case "IncrementCounter", "DecrementCounter":
			if rk != layout.RWStructuredBuffer && rk != layout.AppendStructuredBuffer && rk != layout.ConsumeStructuredBuffer || !count(0, 0) {
				if rk != layout.RWStructuredBuffer {
					return unknown()
				}
				return errOp()
			}
			return record(tUInt)
		case "Append":
			if rk != layout.AppendStructuredBuffer {
				return unknown()
			}
			if !count(1, 1) {
				return errOp()
			}
			fc.convertTo(x.Args[0], args[0], t.Element)
			return record(tVoid)
		case "Consume":
			if rk != layout.ConsumeStructuredBuffer {
				return unknown()
			}
			if !count(0, 0) {
				return errOp()
			}
			return record(t.Element)
		}
		return unknown()
	}
	return unknown()
}

func (fc *fnCtx) byteAddressMethod(x *syntax.CallExpr, me *syntax.MemberExpr, t *layout.ResourceType, args []operand, count func(int, int) bool, record func(layout.Type) operand, unknown func() operand) operand {
	c := fc.c
	name := me.Member.Text
	rw := t.Resource == layout.RWByteAddressBuffer
	switch name {
	case "Load", "Load2", "Load3", "Load4":
		if !count(1, 2) {
			return errOp()
		}
		n := 1
		if len(name) == 5 {
			n = int(name[4] - '0')
		}
		if name == "Load" && len(x.TemplateArgs) == 1 {
			rt := c.templateArgType(fc.sc, x.TemplateArgs[0], fc.body)
			return record(rt)
		}
		if n == 1 {
			return record(tUInt)
		}
		return record(layout.Vector(tUInt, n))
	case "GetDimensions":
		if !count(1, 1) {
			return errOp()
		}
		return record(tVoid)
	case "Store", "Store2", "Store3", "Store4":
		if !rw {
			return unknown()
		}
		if !count(2, 2) {
			return errOp()
		}
		if name == "Store" && len(x.TemplateArgs) == 1 {
			rt := c.templateArgType(fc.sc, x.TemplateArgs[0], fc.body)
			fc.convertTo(x.Args[1], args[1], rt)
			return record(tVoid)
		}
		n := 1
		if len(name) == 6 {
			n = int(name[5] - '0')
		}
		var vt layout.Type = tUInt
		if n > 1 {
			vt = layout.Vector(tUInt, n)
		}
		fc.convertTo(x.Args[1], args[1], vt)
		return record(tVoid)
	case "InterlockedAdd64", "InterlockedAnd64", "InterlockedOr64", "InterlockedXor64", "InterlockedMin64", "InterlockedMax64",
		"InterlockedExchange64", "InterlockedCompareExchange64", "InterlockedCompareStore64":
		// Shader model 6.6: the 64-bit integer at a byte offset (a multiple of 8).
		if !rw {
			return unknown()
		}
		min, max := 2, 3
		switch name {
		case "InterlockedCompareExchange64":
			min, max = 4, 4
		case "InterlockedCompareStore64":
			min, max = 3, 3
		}
		if !count(min, max) {
			return errOp()
		}
		for i := 1; i < len(args); i++ {
			if i == len(args)-1 && (name == "InterlockedCompareExchange64" && i == 3 || name != "InterlockedCompareExchange64" && name != "InterlockedCompareStore64" && i == 2) {
				if !args[i].lv && !args[i].bad() {
					c.errorf(diag.CodeNotAssignable, x.Args[i].Span(), "the last argument of %s receives the original value and must be a variable", name)
				}
				continue
			}
			fc.convertTo(x.Args[i], args[i], layout.Scalar(layout.UInt64))
		}
		return record(tVoid)
	case "InterlockedAdd", "InterlockedAnd", "InterlockedOr", "InterlockedXor", "InterlockedMin", "InterlockedMax", "InterlockedExchange",
		"InterlockedCompareExchange", "InterlockedCompareStore":
		if !rw {
			return unknown()
		}
		min, max := 2, 3
		switch name {
		case "InterlockedCompareExchange":
			min, max = 4, 4
		case "InterlockedCompareStore":
			min, max = 3, 3
		}
		if !count(min, max) {
			return errOp()
		}
		return record(tVoid)
	}
	return unknown()
}

// ---- cooperative matrices ----

func (fc *fnCtx) coopMethod(x *syntax.CallExpr, me *syntax.MemberExpr, t *layout.CooperativeMatrixType, recv operand, args []operand) operand {
	c := fc.c
	name := me.Member.Text
	record := func(ret layout.Type) operand {
		fc.body.Calls[x] = &Callee{Intrinsic: "CooperativeMatrix." + name, Receiver: me.X, Ret: ret}
		return operand{t: ret}
	}
	if anyBad(args) {
		return errOp()
	}
	switch name {
	case "Length":
		if len(args) != 0 {
			c.errorf(diag.CodeArgumentCount, x.Span(), "Length() takes no arguments")
			return errOp()
		}
		return record(tUInt)
	case "Load", "Store":
		if len(args) != 4 {
			c.errorf(diag.CodeArgumentCount, x.Span(), "%s takes 4 arguments: (buffer, elementIndex, stride, MatrixLayout::...), %d were given", name, len(args))
			return errOp()
		}
		if name == "Store" && !recv.lv && false {
			return errOp()
		}
		if name == "Load" && !recv.lv {
			c.errorf(diag.CodeNotAssignable, me.X.Span(), "Load fills the matrix, so it must be called on a variable")
			return errOp()
		}
		ok := false
		switch b := args[0].t.(type) {
		case *layout.ResourceType:
			ok = (name == "Load" && (b.Resource == layout.StructuredBuffer || b.Resource == layout.RWStructuredBuffer)) ||
				(name == "Store" && b.Resource == layout.RWStructuredBuffer)
		case *layout.ArrayType:
			ok = true
		}
		if !ok {
			c.errorf(diag.CodeBadCooperativeMatrix, x.Args[0].Span(), "%s needs a structured buffer or a groupshared array as its first argument, not '%s'", name, args[0].t.String())
			return errOp()
		}
		fc.convertTo(x.Args[1], args[1], tUInt)
		fc.convertTo(x.Args[2], args[2], tUInt)
		return record(tVoid)
	}
	c.errorf(diag.CodeBadMember, me.Member.Span, "'%s' has no method '%s'; cooperative matrices have Load, Store and Length", t.String(), name)
	return errOp()
}

func (fc *fnCtx) coopStatic(x *syntax.CallExpr, t *layout.CooperativeMatrixType, name string, args []operand) operand {
	c := fc.c
	record := func(ret layout.Type) operand {
		fc.body.Calls[x] = &Callee{Intrinsic: "CooperativeMatrix." + name, Ret: ret}
		return operand{t: ret}
	}
	if anyBad(args) {
		return errOp()
	}
	switch name {
	case "Zero":
		if len(args) != 0 {
			c.errorf(diag.CodeArgumentCount, x.Span(), "Zero() takes no arguments")
			return errOp()
		}
		return record(t)
	case "MulAdd":
		if len(args) != 3 {
			c.errorf(diag.CodeArgumentCount, x.Span(), "MulAdd takes 3 arguments (a, b, accumulator), %d were given", len(args))
			return errOp()
		}
		a, aok := args[0].t.(*layout.CooperativeMatrixType)
		b, bok := args[1].t.(*layout.CooperativeMatrixType)
		acc, cok := args[2].t.(*layout.CooperativeMatrixType)
		if !aok || !bok || !cok || a.Use != layout.CoopA || b.Use != layout.CoopB || acc.Use != layout.CoopAccumulator ||
			a.Cols != b.Rows || a.Rows != acc.Rows || b.Cols != acc.Cols {
			c.errorf(diag.CodeBadCooperativeMatrix, x.Span(), "MulAdd needs an A matrix (rows x k), a B matrix (k x columns) and an accumulator (rows x columns)")
			return errOp()
		}
		return record(acc)
	}
	c.errorf(diag.CodeBadMember, x.Span(), "'%s' has no function '%s'; use Zero() or MulAdd(a, b, c)", t.String(), name)
	return errOp()
}
