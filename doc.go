// Package oneshader compiles modern HLSL. This release has the front end: the preprocessor, the lexer
// and the parser, with diagnostics that carry a stable code, a location and advice. Semantic analysis and
// the SPIR-V, MSL and WGSL backends follow.
//
// The happy path is Compile (or CompileFile and CompileFS for files), configured with options:
//
//	res, err := oneshader.Compile(src,
//		oneshader.WithName("sprite.hlsl"),
//		oneshader.WithIncludeFS(shaderFiles, "common"))
//	if err != nil {
//		for _, d := range res.Diagnostics {
//			fmt.Println(d) // sprite.hlsl(12,5): error OSH0201: expected an expression here, found ';'
//		}
//	}
//
// The low-level packages are oneshader/preprocess (macros, includes and their resolvers) and
// oneshader/syntax (tokens, the syntax tree and the parser). HLSL source is untrusted input: include
// depth, macro expansion, nesting and error counts are bounded by Limits.
package oneshader
