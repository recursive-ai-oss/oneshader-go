package diag

// Published diagnostic codes. A code is "OSH" and four digits, stable, and never reused for another
// problem. Each constant is documented by its name; the message of a diagnostic says what to do.
const (
	CodeNotImplemented     Code = "OSH0001"
	CodeTargetNotAvailable Code = "OSH0002"
	CodeFileNotReadable    Code = "OSH0003"
	CodeTooManyErrors      Code = "OSH0004"
	// CodeBadOption is an option value outside its range, such as a SPIR-V minor version of 99.
	CodeBadOption Code = "OSH0005"

	// Lexer and preprocessor.

	CodeUnterminatedString      Code = "OSH0100"
	CodeUnterminatedChar        Code = "OSH0101"
	CodeUnterminatedComment     Code = "OSH0102"
	CodeBadNumber               Code = "OSH0103"
	CodeEmptyChar               Code = "OSH0104"
	CodeUnterminatedConditional Code = "OSH0110"
	CodeStrayDirective          Code = "OSH0111"
	CodeElseAfterElse           Code = "OSH0112"
	CodeUnknownDirective        Code = "OSH0113"
	CodeErrorDirective          Code = "OSH0114"
	CodeWarningDirective        Code = "OSH0115"
	CodeBadCondition            Code = "OSH0116"
	CodeBadMacroName            Code = "OSH0117"
	CodeMacroRedefined          Code = "OSH0119"
	CodeIncludeNotFound         Code = "OSH0120"
	CodeBadInclude              Code = "OSH0121"
	CodeIncludeDepth            Code = "OSH0122"
	CodeBadLine                 Code = "OSH0123"
	CodeMacroArgumentCount      Code = "OSH0124"
	CodeUnterminatedMacroCall   Code = "OSH0125"
	CodeBadPaste                Code = "OSH0126"
	CodeMacroNesting            Code = "OSH0127"
	CodePreprocessorLimit       Code = "OSH0128"
	CodeExtraTokens             Code = "OSH0129"
	CodeDivisionByZero          Code = "OSH0130"
	CodeBadDefined              Code = "OSH0131"
	CodeStringifyNeedsParameter Code = "OSH0132"

	// Syntax.

	CodeSyntaxExpected           Code = "OSH0200"
	CodeSyntaxExpectedExpression Code = "OSH0201"
	CodeSyntaxUnexpectedToken    Code = "OSH0202"
	CodeSyntaxTooDeep            Code = "OSH0203"
	CodeSyntaxExpectedType       Code = "OSH0204"
	CodeSyntaxBadLiteral         Code = "OSH0205"
	CodeSyntaxBadAnnotation      Code = "OSH0206"
	CodeSyntaxStrayCharacter     Code = "OSH0207"
	CodeSyntaxUnsupported        Code = "OSH0208"

	// Semantics (produced by later stages; the values are published now).

	CodeUndeclared           Code = "OSH0300"
	CodeRedefinition         Code = "OSH0301"
	CodeTypeMismatch         Code = "OSH0302"
	CodeArgumentCount        Code = "OSH0303"
	CodeNoOverload           Code = "OSH0304"
	CodeAmbiguousCall        Code = "OSH0305"
	CodeImplicitTruncation   Code = "OSH0306"
	CodeNotAssignable        Code = "OSH0307"
	CodeBadMember            Code = "OSH0308"
	CodeBadOperator          Code = "OSH0309"
	CodeNotConstant          Code = "OSH0310"
	CodeBadType              Code = "OSH0311"
	CodeBadReturn            Code = "OSH0312"
	CodeBadJump              Code = "OSH0313"
	CodeBadAtomic            Code = "OSH0314"
	CodeMissingReturn        Code = "OSH0315"
	CodeBadEntryPoint        Code = "OSH0320"
	CodeBadSemantic          Code = "OSH0321"
	CodeBindingCollision     Code = "OSH0330"
	CodeBadResource          Code = "OSH0331"
	CodeBadLayout            Code = "OSH0332"
	CodeBadPushConstant      Code = "OSH0333"
	CodePushConstantSize     Code = "OSH0334"
	CodeBadSpecConstant      Code = "OSH0335"
	CodeBadDescriptorHeap    Code = "OSH0336"
	CodeBadCooperativeMatrix Code = "OSH0337"
	CodeBadAttribute         Code = "OSH0340"
	CodeUnsupported          Code = "OSH0350"
	CodeBadVariable          Code = "OSH0351"
	CodeBadFunction          Code = "OSH0352"
	CodeLimit                Code = "OSH0353"
	CodeInstantiation        Code = "OSH0354"
	CodeSixteenBitTypesOff   Code = "OSH0360"
	CodeDoubleNarrowed       Code = "OSH0361"
	CodeSharedMemory         Code = "OSH0369"
	CodeInternal             Code = "OSH0399"

	// WGSL back end.

	CodeLowerUnsupported Code = "OSH5002"
	CodeWGSLUnsupported  Code = "OSH5202"
	CodeWGSLPrecise      Code = "OSH5205"

	// Optimizer and internal.

	CodeOptimizerFallback Code = "OSH6001"
	CodeInternalError     Code = "OSH7000"
)
