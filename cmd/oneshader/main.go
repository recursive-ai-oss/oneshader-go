// Command oneshader compiles HLSL to SPIR-V, MSL and WGSL and writes Go bindings for it.
//
//	oneshader gen [flags] file.hlsl...   Go bindings, for //go:generate
//	oneshader [compile] [options] file   a DXC-style command line
//
// Run 'oneshader --help' for the options.
package main

import (
	"os"

	"recursiveai.org/go/oneshader/internal/cli"
)

func main() { os.Exit(cli.Run(os.Args[1:], cli.Env{})) }
