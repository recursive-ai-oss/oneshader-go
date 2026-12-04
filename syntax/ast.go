package syntax

import (
	"strings"

	"recursiveai.org/go/oneshader/diag"
)

// Node is any node of the syntax tree.
type Node interface {
	// Span is the node's extent from its first token to its last, in the file of the first token.
	Span() Span
}

type node struct{ span Span }

func (n node) Span() Span { return n.span }

// Ident is a name and where it was written.
type Ident struct {
	Text string
	Span Span
	// Args holds explicit template arguments written after this component of a qualified name in an
	// expression, as in "CooperativeMatrix<float, 16, 16>::Zero()". The arguments of the last
	// component of a called name are in CallExpr.TemplateArgs instead.
	Args []*TemplateArg
}

// QualifiedName is a name with optional namespace or class qualifiers: "N::M::f", or "::f" when Global.
type QualifiedName struct {
	Global bool
	Parts  []Ident
}

// String joins the parts with "::".
func (q QualifiedName) String() string {
	var b strings.Builder
	if q.Global {
		b.WriteString("::")
	}
	for i, p := range q.Parts {
		if i > 0 {
			b.WriteString("::")
		}
		b.WriteString(p.Text)
	}
	return b.String()
}

// Last returns the final component, or "" for an empty name.
func (q QualifiedName) Last() string {
	if len(q.Parts) == 0 {
		return ""
	}
	return q.Parts[len(q.Parts)-1].Text
}

// Modifiers is the set of storage, interpolation, precision and direction keywords on a declaration.
type Modifiers uint32

// Modifier bits.
const (
	ModStatic Modifiers = 1 << iota
	ModConst
	ModUniform
	ModVolatile
	ModExtern
	ModShared
	ModGroupShared
	ModPrecise
	ModInline
	ModRowMajor
	ModColumnMajor
	ModNoInterpolation
	ModLinear
	ModCentroid
	ModSample
	ModNoPerspective
	ModUnorm
	ModSnorm
	ModGloballyCoherent
	ModExport
	ModIn
	ModOut
	ModInOut = ModIn | ModOut
)

var modWords = [...]struct {
	m Modifiers
	w string
}{
	{ModStatic, "static"}, {ModConst, "const"}, {ModUniform, "uniform"}, {ModVolatile, "volatile"},
	{ModExtern, "extern"}, {ModShared, "shared"}, {ModGroupShared, "groupshared"}, {ModPrecise, "precise"},
	{ModInline, "inline"}, {ModRowMajor, "row_major"}, {ModColumnMajor, "column_major"},
	{ModNoInterpolation, "nointerpolation"}, {ModLinear, "linear"}, {ModCentroid, "centroid"},
	{ModSample, "sample"}, {ModNoPerspective, "noperspective"}, {ModUnorm, "unorm"}, {ModSnorm, "snorm"},
	{ModGloballyCoherent, "globallycoherent"}, {ModExport, "export"},
}

// Words returns the keywords in m in a fixed order (static, const, ... export, then in, out or inout).
func (m Modifiers) Words() []string {
	var out []string
	for _, e := range modWords {
		if m&e.m != 0 {
			out = append(out, e.w)
		}
	}
	switch {
	case m&ModInOut == ModInOut:
		out = append(out, "inout")
	case m&ModIn != 0:
		out = append(out, "in")
	case m&ModOut != 0:
		out = append(out, "out")
	}
	return out
}

// Unit is a parsed file after preprocessing: its top-level declarations in source order.
type Unit struct {
	node
	Decls []Decl
	// Diagnostics lists what the parser reported, in order. It is empty when ParseOptions.Bag was set.
	Diagnostics []diag.Diagnostic
}

// Decl is a declaration: *FuncDecl, *StructDecl, *EnumDecl, *TypedefDecl, *NamespaceDecl, *CBufferDecl,
// *VarDecl, *PragmaDecl, *UsingDecl or *BadDecl.
type Decl interface {
	Node
	declNode()
}

// FuncDecl is a function, method or prototype (Body is nil for a prototype). A constructor has no
// ReturnType.
type FuncDecl struct {
	node
	Attrs             []*Attribute
	TemplateParams    []*TemplateParam
	Mods              Modifiers
	ReturnType        TypeExpr
	Name              QualifiedName
	ReturnAnnotations []Annotation
	Params            []*Param
	Body              *BlockStmt
}

// Param is a function parameter. Name is nil for an unnamed parameter of a prototype; an unsized array
// dimension is a nil entry in Dims.
type Param struct {
	node
	Attrs       []*Attribute
	Mods        Modifiers
	Type        TypeExpr
	Name        *Ident
	Dims        []Expr
	Annotations []Annotation
	Default     Expr
}

// StructDecl is a struct or class, with methods and nested declarations among its members.
type StructDecl struct {
	node
	IsClass        bool
	Attrs          []*Attribute
	TemplateParams []*TemplateParam
	Name           *Ident
	Bases          []*NamedType
	Members        []Decl
	// Forward is true for "struct S;" with no body.
	Forward bool
}

// EnumDecl is an enum, scoped ("enum class") or not, with an optional underlying type.
type EnumDecl struct {
	node
	Attrs      []*Attribute
	Name       *Ident
	IsScoped   bool
	Underlying TypeExpr
	Members    []*EnumMember
}

// EnumMember is one enumerator.
type EnumMember struct {
	node
	Name  Ident
	Value Expr
}

// TypedefDecl is a typedef: Type with each declarator naming an alias.
type TypedefDecl struct {
	node
	Attrs       []*Attribute
	Mods        Modifiers
	Type        TypeExpr
	Declarators []*Declarator
}

// NamespaceDecl is a namespace.
type NamespaceDecl struct {
	node
	Attrs   []*Attribute
	Name    *Ident
	Members []Decl
}

// CBufferDecl is a cbuffer or tbuffer block.
type CBufferDecl struct {
	node
	IsTBuffer   bool
	Attrs       []*Attribute
	Name        *Ident
	Annotations []Annotation
	Members     []Decl
}

// VarDecl declares one or more variables of one type: a global, a constant-buffer member, a struct
// field or (in a DeclStmt) a local.
type VarDecl struct {
	node
	Attrs       []*Attribute
	Mods        Modifiers
	Type        TypeExpr
	Declarators []*Declarator
}

// Declarator is one declared name with its array dimensions (a nil entry is unsized), annotations and
// initializer.
type Declarator struct {
	node
	Name        *Ident
	Dims        []Expr
	Annotations []Annotation
	// BitWidth is the width of a bit field ("uint a : 3"), nil otherwise.
	BitWidth Expr
	Init     Expr
}

// PragmaDecl is a #pragma line the preprocessor passed through; Text is the directive after "#pragma".
type PragmaDecl struct {
	node
	Text string
}

// UsingDecl is "using namespace N;" (Namespace true) or "using N::name;".
type UsingDecl struct {
	node
	Namespace bool
	Name      QualifiedName
}

// BadDecl marks tokens the parser skipped while recovering from an error.
type BadDecl struct{ node }

func (*FuncDecl) declNode()      {}
func (*StructDecl) declNode()    {}
func (*EnumDecl) declNode()      {}
func (*TypedefDecl) declNode()   {}
func (*NamespaceDecl) declNode() {}
func (*CBufferDecl) declNode()   {}
func (*VarDecl) declNode()       {}
func (*PragmaDecl) declNode()    {}
func (*UsingDecl) declNode()     {}
func (*BadDecl) declNode()       {}

// TypeExpr is a type as written: *NamedType or *DeclaredType.
type TypeExpr interface {
	Node
	typeNode()
}

// NamedType is a possibly qualified type name with template arguments: float4, Texture2D<float4>,
// N::Arr<int, 3>.
type NamedType struct {
	node
	Name QualifiedName
	Args []*TemplateArg
}

// DeclaredType is a type declared in place: the struct or enum in "struct S { int a; } s;".
type DeclaredType struct {
	node
	Decl Decl
}

func (*NamedType) typeNode()    {}
func (*DeclaredType) typeNode() {}

// TemplateArg is one template argument: a type or a constant expression.
type TemplateArg struct {
	node
	Type  TypeExpr
	Value Expr
}

// TemplateParam is one template parameter. A type parameter ("typename T") has IsType; a value
// parameter ("int N") has ValueType. DefaultType or DefaultValue holds the default, if any.
type TemplateParam struct {
	node
	Name         *Ident
	IsType       bool
	ValueType    TypeExpr
	DefaultType  TypeExpr
	DefaultValue Expr
}

// Attribute is a bracketed attribute: [numthreads(8, 8, 1)] or [[vk::binding(0, 1)]].
type Attribute struct {
	node
	Name          QualifiedName
	DoubleBracket bool
	Args          []Expr
}

// Annotation is what follows a colon after a declarator or function: *SemanticAnnotation,
// *RegisterAnnotation or *PackOffsetAnnotation.
type Annotation interface {
	Node
	annotationNode()
}

// SemanticAnnotation is a semantic such as SV_Position or TEXCOORD0.
type SemanticAnnotation struct {
	node
	Name string
}

// RegisterAnnotation is register([profile,] class index [, spaceN]).
type RegisterAnnotation struct {
	node
	Profile string
	Class   string // "t", "u", "b" or "s"
	Index   int
	Space   int
}

// PackOffsetAnnotation is packoffset(cN[.component]); ByteOffset is 16*Register + 4*Component.
type PackOffsetAnnotation struct {
	node
	Register   int
	Component  int
	ByteOffset int
}

func (*SemanticAnnotation) annotationNode()   {}
func (*RegisterAnnotation) annotationNode()   {}
func (*PackOffsetAnnotation) annotationNode() {}

// Stmt is a statement.
type Stmt interface {
	Node
	stmtNode()
}

// BlockStmt is "{ ... }".
type BlockStmt struct {
	node
	Attrs []*Attribute
	Stmts []Stmt
}

// IfStmt is an if with an optional else.
type IfStmt struct {
	node
	Attrs []*Attribute
	Cond  Expr
	Then  Stmt
	Else  Stmt
}

// ForStmt is a for loop; Init is a DeclStmt or ExprStmt (nil when empty), Cond and Step may be nil.
type ForStmt struct {
	node
	Attrs []*Attribute
	Init  Stmt
	Cond  Expr
	Step  Expr
	Body  Stmt
}

// WhileStmt is a while loop.
type WhileStmt struct {
	node
	Attrs []*Attribute
	Cond  Expr
	Body  Stmt
}

// DoWhileStmt is a do-while loop.
type DoWhileStmt struct {
	node
	Attrs []*Attribute
	Body  Stmt
	Cond  Expr
}

// SwitchStmt is a switch; each section holds the labels that share its statements.
type SwitchStmt struct {
	node
	Attrs    []*Attribute
	Selector Expr
	Sections []*SwitchSection
}

// SwitchSection is consecutive labels and the statements after them.
type SwitchSection struct {
	node
	Labels []*SwitchLabel
	Stmts  []Stmt
}

// SwitchLabel is "case value:" or "default:".
type SwitchLabel struct {
	node
	IsDefault bool
	Value     Expr
}

// BreakStmt is "break;".
type BreakStmt struct{ node }

// ContinueStmt is "continue;".
type ContinueStmt struct{ node }

// DiscardStmt is "discard;".
type DiscardStmt struct{ node }

// EmptyStmt is ";".
type EmptyStmt struct{ node }

// ReturnStmt is a return with an optional value.
type ReturnStmt struct {
	node
	Value Expr
}

// ExprStmt is an expression followed by a semicolon.
type ExprStmt struct {
	node
	Attrs []*Attribute
	X     Expr
}

// DeclStmt is a declaration in statement position (a local variable, typedef, struct or enum).
type DeclStmt struct {
	node
	Decl Decl
}

// BadStmt marks a statement the parser skipped while recovering from an error.
type BadStmt struct{ node }

func (*BlockStmt) stmtNode()    {}
func (*IfStmt) stmtNode()       {}
func (*ForStmt) stmtNode()      {}
func (*WhileStmt) stmtNode()    {}
func (*DoWhileStmt) stmtNode()  {}
func (*SwitchStmt) stmtNode()   {}
func (*BreakStmt) stmtNode()    {}
func (*ContinueStmt) stmtNode() {}
func (*DiscardStmt) stmtNode()  {}
func (*EmptyStmt) stmtNode()    {}
func (*ReturnStmt) stmtNode()   {}
func (*ExprStmt) stmtNode()     {}
func (*DeclStmt) stmtNode()     {}
func (*BadStmt) stmtNode()      {}

// Expr is an expression.
type Expr interface {
	Node
	exprNode()
}

// LiteralKind says what a LiteralExpr holds.
type LiteralKind uint8

// Literal kinds.
const (
	LiteralInt LiteralKind = iota
	LiteralFloat
	LiteralBool
	LiteralString
	LiteralChar
)

// String returns "integer", "float", "bool", "string" or "char".
func (k LiteralKind) String() string {
	switch k {
	case LiteralInt:
		return "integer"
	case LiteralFloat:
		return "float"
	case LiteralBool:
		return "bool"
	case LiteralString:
		return "string"
	}
	return "char"
}

// LiteralExpr is a literal. Text is the spelling; for a string it is the contents without the quotes
// and with escapes left as written. Uint is the value of an integer literal, Float of a float literal
// (suffixes dropped).
type LiteralExpr struct {
	node
	Kind  LiteralKind
	Text  string
	Uint  uint64
	Float float64
	// Suffix is the literal's suffix in lower case ("u", "ul", "f", "h", "l", ...), possibly empty.
	Suffix string
}

// NameExpr is a possibly qualified name used as a value.
type NameExpr struct {
	node
	Name QualifiedName
}

// BinaryExpr is a binary operator; Op is its spelling ("+", "<<", "&&", ...).
type BinaryExpr struct {
	node
	Op   string
	L, R Expr
}

// UnaryExpr is a prefix or postfix operator. Op is "+", "-", "!", "~", "pre++", "pre--", "post++" or
// "post--".
type UnaryExpr struct {
	node
	Op string
	X  Expr
}

// AssignExpr is "=" or a compound assignment; Op is its spelling ("=", "+=", "<<=", ...).
type AssignExpr struct {
	node
	Op     string
	Target Expr
	Value  Expr
}

// CallExpr is a call; the callee is a NameExpr or a MemberExpr, with explicit template arguments if any.
type CallExpr struct {
	node
	Callee       Expr
	TemplateArgs []*TemplateArg
	Args         []Expr
}

// CastExpr is a C-style cast "(T)x".
type CastExpr struct {
	node
	Type TypeExpr
	X    Expr
}

// ConstructExpr is a construction of a type by name: float4(1, 2, 3, 4).
type ConstructExpr struct {
	node
	Type TypeExpr
	Args []Expr
}

// IndexExpr is "x[i]".
type IndexExpr struct {
	node
	X     Expr
	Index Expr
}

// MemberExpr is "x.member", also a swizzle.
type MemberExpr struct {
	node
	X      Expr
	Member Ident
}

// CondExpr is "c ? a : b".
type CondExpr struct {
	node
	Cond, Then, Else Expr
}

// CommaExpr is "a, b".
type CommaExpr struct {
	node
	L, R Expr
}

// SizeofExpr is sizeof of a type (Type set) or of an expression (X set, a ParenExpr).
type SizeofExpr struct {
	node
	Type TypeExpr
	Dims []Expr // array dimensions after the type: sizeof(float[5])
	X    Expr
}

// InitListExpr is "{ a, b, ... }".
type InitListExpr struct {
	node
	Elems []Expr
}

// ThisExpr is "this".
type ThisExpr struct{ node }

// ParenExpr is "(x)".
type ParenExpr struct {
	node
	X Expr
}

// BadExpr marks an expression the parser could not read.
type BadExpr struct{ node }

func (*LiteralExpr) exprNode()   {}
func (*NameExpr) exprNode()      {}
func (*BinaryExpr) exprNode()    {}
func (*UnaryExpr) exprNode()     {}
func (*AssignExpr) exprNode()    {}
func (*CallExpr) exprNode()      {}
func (*CastExpr) exprNode()      {}
func (*ConstructExpr) exprNode() {}
func (*IndexExpr) exprNode()     {}
func (*MemberExpr) exprNode()    {}
func (*CondExpr) exprNode()      {}
func (*CommaExpr) exprNode()     {}
func (*SizeofExpr) exprNode()    {}
func (*InitListExpr) exprNode()  {}
func (*ThisExpr) exprNode()      {}
func (*ParenExpr) exprNode()     {}
func (*BadExpr) exprNode()       {}
