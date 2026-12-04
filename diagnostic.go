package oneshader

import "recursiveai.org/go/oneshader/internal/core"

// Span locates text in a source file. Line and Column are 1-based; Column, Offset and Length count UTF-16
// code units of the original file, so a character outside the basic plane counts two and an editor that
// speaks the language server protocol agrees. Offset is 0-based. A macro expansion's tokens carry the span of the
// macro use; a diagnostic inside an #include names the included file. The zero Span means "no location".
type Span = core.Span

// Severity is how serious a diagnostic is.
type Severity = core.Severity

// Severities. The values are stable.
const (
	SeverityInfo    = core.Info
	SeverityWarning = core.Warning
	SeverityError   = core.Error
)

// Diagnostic is one message from the compiler. Code is a stable "OSHnnnn" value (see the Code
// constants), Message says what is wrong and what to do about it, and Span says where. Diagnostic is
// comparable.
//
// String prints "file(line,col): severity OSHnnnn: message", the form build tools and editors parse; line
// breaks in the message become spaces. A diagnostic without a location prints as
// "OneShader: severity OSHnnnn: message".
type Diagnostic = core.Diagnostic

// Bag collects diagnostics up to a cap on errors (Limits.MaxErrors); after that it adds one OSH0004 error
// and drops the rest. The zero Bag is ready to use and keeps up to 100 errors; NewBag chooses the cap.
// Items holds what was kept, in the order reported.
type Bag = core.Bag

// NewBag returns a Bag that keeps at most maxErrors errors; 0 means 100.
func NewBag(maxErrors int) *Bag { return core.NewBag(maxErrors) }

// Limits bounds what untrusted HLSL can make the compiler do; see the fields for the defaults.
type Limits = core.Limits

// Published diagnostic codes. A code is "OSH" followed by four digits, stable, and never reused for
// another problem.
const (
	CodeNotImplemented     = core.NotImplemented
	CodeTargetNotAvailable = core.TargetNotAvailable
	CodeFileNotReadable    = core.FileNotReadable
	CodeTooManyErrors      = core.TooManyErrors

	CodeUnterminatedString      = core.UnterminatedString
	CodeUnterminatedChar        = core.UnterminatedChar
	CodeUnterminatedComment     = core.UnterminatedComment
	CodeBadNumber               = core.BadNumber
	CodeEmptyChar               = core.EmptyChar
	CodeUnterminatedConditional = core.UnterminatedConditional
	CodeStrayDirective          = core.StrayDirective
	CodeElseAfterElse           = core.ElseAfterElse
	CodeUnknownDirective        = core.UnknownDirective
	CodeErrorDirective          = core.ErrorDirective
	CodeWarningDirective        = core.WarningDirective
	CodeBadCondition            = core.BadCondition
	CodeBadMacroName            = core.BadMacroName
	CodeMacroRedefined          = core.MacroRedefined
	CodeIncludeNotFound         = core.IncludeNotFound
	CodeBadInclude              = core.BadInclude
	CodeIncludeDepth            = core.IncludeDepth
	CodeBadLine                 = core.BadLine
	CodeMacroArgumentCount      = core.MacroArgumentCount
	CodeUnterminatedMacroCall   = core.UnterminatedMacroCall
	CodeBadPaste                = core.BadPaste
	CodeMacroNesting            = core.MacroNesting
	CodePreprocessorLimit       = core.PreprocessorLimit
	CodeExtraTokens             = core.ExtraTokens
	CodeDivisionByZero          = core.DivisionByZero
	CodeBadDefined              = core.BadDefined
	CodeStringifyNeedsParameter = core.StringifyNeedsParameter

	CodeSyntaxExpected           = core.SyntaxExpected
	CodeSyntaxExpectedExpression = core.SyntaxExpectedExpression
	CodeSyntaxUnexpectedToken    = core.SyntaxUnexpectedToken
	CodeSyntaxTooDeep            = core.SyntaxTooDeep
	CodeSyntaxExpectedType       = core.SyntaxExpectedType
	CodeSyntaxBadLiteral         = core.SyntaxBadLiteral
	CodeSyntaxBadAnnotation      = core.SyntaxBadAnnotation
	CodeSyntaxStrayCharacter     = core.SyntaxStrayCharacter
	CodeSyntaxUnsupported        = core.SyntaxUnsupported

	CodeUndeclared           = core.SemUndeclared
	CodeRedefinition         = core.SemRedefinition
	CodeTypeMismatch         = core.SemTypeMismatch
	CodeArgumentCount        = core.SemArgumentCount
	CodeNoOverload           = core.SemNoOverload
	CodeAmbiguousCall        = core.SemAmbiguousCall
	CodeImplicitTruncation   = core.SemImplicitTruncation
	CodeNotAssignable        = core.SemNotAssignable
	CodeBadMember            = core.SemBadMember
	CodeBadOperator          = core.SemBadOperator
	CodeNotConstant          = core.SemNotConstant
	CodeBadType              = core.SemBadType
	CodeBadReturn            = core.SemBadReturn
	CodeBadJump              = core.SemBadJump
	CodeBadAtomic            = core.SemBadAtomic
	CodeMissingReturn        = core.SemMissingReturn
	CodeBadEntryPoint        = core.SemBadEntryPoint
	CodeBadSemantic          = core.SemBadSemantic
	CodeBindingCollision     = core.SemBindingCollision
	CodeBadResource          = core.SemBadResource
	CodeBadLayout            = core.SemBadLayout
	CodeBadPushConstant      = core.SemBadPushConstant
	CodePushConstantSize     = core.SemPushConstantSize
	CodeBadSpecConstant      = core.SemBadSpecConstant
	CodeBadDescriptorHeap    = core.SemBadDescriptorHeap
	CodeBadCooperativeMatrix = core.SemBadCooperativeMatrix
	CodeBadAttribute         = core.SemBadAttribute
	CodeUnsupported          = core.SemUnsupported
	CodeBadVariable          = core.SemBadVariable
	CodeBadFunction          = core.SemBadFunction
	CodeLimit                = core.SemLimit
	CodeSharedMemory         = core.SemSharedMemory
	CodeInstantiation        = core.SemInstantiation
	CodeSixteenBitTypesOff   = core.SemSixteenBitTypesOff
	CodeDoubleNarrowed       = core.SemDoubleNarrowed
	CodeInternal             = core.SemInternal

	CodeOptimizerFallback = core.OptimizerFallback
	CodeInternalError     = core.InternalError
)
