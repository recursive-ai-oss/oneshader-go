// Package sema checks a parsed HLSL file: it resolves names, types and overloads, evaluates constants,
// validates attributes, semantics, bindings and layouts, and records what it found next to the syntax
// tree in Info, which the lowering to the IR reads. Errors, warnings and notes go to the diagnostic bag
// with their OSHnnnn codes.
package sema

import (
	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/layout"
	"recursiveai.org/go/oneshader/syntax"
)

// Options configure Check.
type Options struct {
	// Enable16BitTypes allows int16_t, uint16_t and float16_t, and stores half and the min-precision types
	// in 16 bits.
	Enable16BitTypes bool
	// DefaultMatrixPacking is the packing of matrices without a qualifier.
	DefaultMatrixPacking layout.MatrixPacking
	// MaxInstantiationDepth bounds nested template instantiation (default 64).
	MaxInstantiationDepth int
	// MaxTemplateInstantiations bounds the distinct template instantiations of one file (default
	// the default).
	MaxTemplateInstantiations int
	// MaxArrayBytes bounds the size in bytes of one array (all dimensions) or struct (default
	// the default).
	MaxArrayBytes int64
	// WarnSharedWebGPU and WarnSharedMetal ask for warning OSH0369 when an entry point's groupshared
	// memory is more than WebGPU (16384 bytes) or Metal (32768 bytes) guarantee.
	WarnSharedWebGPU, WarnSharedMetal bool
	// PartitionedWaves allows WaveMatch and WaveMultiPrefix*, which only DXIL can express: set when DXIL is the only target.
	PartitionedWaves bool
	// EntryPoints, when not empty, replaces discovery by [shader(...)] attributes: exactly these functions
	// are entry points, with the given stages.
	EntryPoints []EntryRequest
}

// EntryRequest names a function to compile as an entry point of the given stage.
type EntryRequest struct {
	Name  string
	Stage Stage
}

// VarKind says where a variable lives.
type VarKind uint8

// Variable kinds.
const (
	VarLocal VarKind = iota
	VarParam
	VarGlobal      // a plain global: uniform (in the implicit constant buffer) or static
	VarResource    // a texture, sampler or buffer resource
	VarCBufferItem // a member of a cbuffer or tbuffer
	VarField       // a struct member
	VarStaticField // a static member of a struct
	VarEnumerator  // an enum constant
	VarSpecConst   // a [[vk::constant_id]] constant
)

// ConstValue is a compile-time constant: an integer, a float or a bool.
type ConstValue struct {
	Kind  layout.ScalarKind // Int, Float or Bool
	Int   int64
	Float float64
	// Spec is set for a specialization constant's default: usable as a value, not as a constant expression.
	Spec bool
}

// Var is a variable, parameter, field or constant.
type Var struct {
	Name string
	Type layout.Type
	Kind VarKind
	Mods syntax.Modifiers
	Span diag.Span
	Decl *syntax.Declarator
	Init syntax.Expr
	// Const is the compile-time value of a constant with a constant initializer.
	Const *ConstValue
	// Owner and Index place a field in its struct.
	Owner *Struct
	Index int
	// Global resources.
	Register       *syntax.RegisterAnnotation
	VkBinding      *VkBinding
	CounterBinding *VkBinding
	ImageFormat    string
	Semantic       string
	PushConstant   bool
	SpecID         int
	CBuffer        *CBuffer
	PackOffset     *int
	// Builtin is the stage built-in an entry point parameter selects with [[vk::builtin("...")]] ("PointSize"), "" if none.
	Builtin string
	// Func is the function a local or parameter belongs to.
	Func *Func
}

// VkBinding is an explicit [[vk::binding(binding, set)]].
type VkBinding struct{ Binding, Set int }

// CBuffer is a cbuffer or tbuffer block with its members and byte layout (constant-buffer rules).
type CBuffer struct {
	Name      string
	Decl      *syntax.CBufferDecl
	Members   []*Var
	IsTBuffer bool
	Register  *syntax.RegisterAnnotation
	VkBinding *VkBinding
	Layout    *layout.Layout
	Struct    *layout.Struct
}

// Struct is the front end's record of a struct, class, or instantiated template struct.
type Struct struct {
	Type    *layout.Struct
	Decl    *syntax.StructDecl
	Base    *Struct
	Methods map[string]*FuncSet
	Statics map[string]*Var
	scope   *scope
	// Template and Args are set for an instance of a struct template.
	Template *syntax.StructDecl
	Args     []layout.Type
	// building is true while the fields are being resolved; hasRes caches whether a completed struct holds a resource.
	building bool
	hasRes   int8 // 0 unknown, 1 yes, 2 no
}

// Func is a function, method, intrinsic stub or template instance with a checked body.
type Func struct {
	Name   string
	Decl   *syntax.FuncDecl
	Ret    layout.Type
	Params []*Var
	Owner  *Struct // for a method
	Static bool
	// Body holds the checked body's annotations; nil for a prototype that was never defined.
	Body *Body
	// TemplateArgs are the types a template instance was made with.
	TemplateArgs []layout.Type
	// RetBuiltin is the built-in [[vk::builtin("...")]] on an entry point selects for its result ("PointSize"), "" if none.
	RetBuiltin string
	// Entry is set when the function is a shader entry point.
	Entry *Entry
	// Calls lists the user functions this function calls, in order.
	Calls    []*Func
	defined  bool
	declared bool
	scope    *scope
	tmpl     *funcTemplate
	discards []diag.Span
	barriers []diag.Span
	nameSpan diag.Span
	called   bool
}

// FuncSet is the overload set of one name in one scope.
type FuncSet struct {
	Name  string
	Funcs []*Func
}

// Body holds what the checker learned about one function body, keyed by syntax node.
type Body struct {
	// Types is the type of every checked expression. An implicit conversion's target is in Conv.
	Types map[syntax.Expr]layout.Type
	// Conv is the type an expression is implicitly converted to where it is used (arguments, initializers,
	// assignments, returns); absent when no conversion is needed.
	Conv map[syntax.Expr]layout.Type
	// Refs maps names and members to what they denote: *Var, *Func, layout.Type for a type name.
	Refs map[syntax.Node]any
	// Calls maps a call to its target.
	Calls map[*syntax.CallExpr]*Callee
	// Consts holds the value of every constant expression.
	Consts map[syntax.Expr]*ConstValue
	// Locals lists the function's local variables in declaration order.
	Locals []*Var
	// Decls maps a declarator to its variable.
	Decls map[*syntax.Declarator]*Var
	// Types of declared type expressions.
	TypeExprs map[syntax.TypeExpr]layout.Type
	// Swizzles maps a swizzle MemberExpr to the component indices it selects.
	Swizzles map[*syntax.MemberExpr][]int
	// Operators maps an expression that calls a user-defined operator method to that method.
	Operators map[syntax.Expr]*Func
}

func newBody() *Body {
	return &Body{Types: map[syntax.Expr]layout.Type{}, Conv: map[syntax.Expr]layout.Type{},
		Refs: map[syntax.Node]any{}, Calls: map[*syntax.CallExpr]*Callee{}, Consts: map[syntax.Expr]*ConstValue{},
		Decls: map[*syntax.Declarator]*Var{}, TypeExprs: map[syntax.TypeExpr]layout.Type{},
		Swizzles: map[*syntax.MemberExpr][]int{}, Operators: map[syntax.Expr]*Func{}}
}

// Callee is what a call resolved to: a user function, an intrinsic or a resource or matrix method.
type Callee struct {
	Func *Func
	// Intrinsic is the intrinsic's HLSL name ("sin", "InterlockedAdd"), or a method name prefixed by its
	// receiver kind ("Texture2D.Sample", "CooperativeMatrix.Load"); empty for user functions.
	Intrinsic string
	// Receiver is the object a method is called on, nil for functions and static calls.
	Receiver syntax.Expr
	// Ret is the call's result type.
	Ret layout.Type
	// Constructor is set for a call that constructs Ret from its arguments.
	Constructor bool
}

// Stage is a shader stage.
type Stage uint8

// Stages.
const (
	StageVertex Stage = iota
	StagePixel
	StageCompute
)

// String returns "vertex", "pixel" or "compute".
func (s Stage) String() string { return [...]string{"vertex", "pixel", "compute"}[s] }

// Entry is a shader entry point.
type Entry struct {
	Func       *Func
	Stage      Stage
	Name       string
	NumThreads [3]int
}

// Info is the result of Check.
type Info struct {
	// Packing is the matrix packing in effect at the end of the unit: the option, or the last #pragma pack_matrix.
	Packing layout.MatrixPacking
	Unit    *syntax.Unit
	// Funcs lists every function that has a checked body: free functions, methods and template
	// instances, in the order their bodies were checked.
	Funcs []*Func
	// Globals lists global variables and resources in declaration order.
	Globals []*Var
	// CBuffers lists cbuffer and tbuffer blocks in declaration order.
	CBuffers []*CBuffer
	// Entries lists the shader entry points in declaration order.
	Entries []*Entry
	// Structs lists declared and instantiated structs in the order they were completed.
	Structs []*Struct
	// Init holds the annotations of global declarations and initializers.
	Init *Body
	// Opts is what Check ran with.
	Opts Options
}

// Entry returns the entry point called name, or nil.
func (i *Info) Entry(name string) *Entry {
	for _, e := range i.Entries {
		if e.Name == name {
			return e
		}
	}
	return nil
}
