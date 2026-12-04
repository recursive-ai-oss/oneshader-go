package core

// Default limits. Source text is untrusted, so every count that input can drive is bounded.
const (
	DefaultMaxIncludeDepth   = 64
	DefaultMaxIncludeCount   = 4096
	DefaultMaxExpansionSteps = 5_000_000
	DefaultMaxOutputTokens   = 2_000_000
	DefaultMaxMacroNesting   = 128
	DefaultMaxNesting        = 256
	DefaultMaxErrors         = 100

	DefaultMaxIRInstructions         = 500_000
	DefaultMaxTemplateInstantiations = 100_000
	DefaultMaxArrayBytes             = 1 << 30
)
