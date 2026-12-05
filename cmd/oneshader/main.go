// Command oneshader compiles HLSL to SPIR-V, MSL, WGSL and DXIL (and the IR text form) and writes Go bindings for it.
//
//	oneshader gen [flags] file.hlsl...   Go bindings, for //go:generate
//	oneshader [compile] [options] file   a DXC-style command line
//
// Run 'oneshader --help' for the options.
package main

import (
	"context"
	"os"
	"os/signal"

	"recursiveai.org/go/oneshader/internal/cli"
)

func main() {
	// An interrupt ends a running compile at its next check and exits with the failure code.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	code := cli.Run(os.Args[1:], cli.Env{Context: ctx})
	stop()
	os.Exit(code)
}
