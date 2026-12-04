// Package cli implements the oneshader command: "gen" writes Go bindings for HLSL files, "compile" is a
// DXC-style command line. It reads and writes files and prints; it starts no processes and opens no network
// connections.
package cli

import (
	"context"
	"fmt"
	"io"
	"os"
	"strings"

	"recursiveai.org/go/oneshader"
)

// Env is what the command runs against: its streams and working directory handling. A zero Env uses the
// process's streams.
type Env struct {
	Stdout, Stderr io.Writer
	// Getenv reads an environment variable; the default is os.Getenv.
	Getenv func(string) string
	// Context ends compiles early (the command wires it to an interrupt); the default never ends.
	Context context.Context
	// Version is printed by --version; the default is oneshader.Version().
	Version string
}

func (e *Env) fill() {
	if e.Stdout == nil {
		e.Stdout = os.Stdout
	}
	if e.Stderr == nil {
		e.Stderr = os.Stderr
	}
	if e.Getenv == nil {
		e.Getenv = os.Getenv
	}
	if e.Version == "" {
		e.Version = oneshader.Version()
	}
}

// Exit codes.
const (
	ExitOK      = 0
	ExitFailed  = 1 // the shader did not compile, or an output could not be written
	ExitUsage   = 2 // the command line is wrong
	usageSuffix = "run 'oneshader --help' for usage"
)

// Run executes the command with args (without the program name) and returns its exit code.
func Run(args []string, env Env) int {
	env.fill()
	if len(args) > 0 {
		switch args[0] {
		case "gen":
			return runGen(args[1:], &env)
		case "compile":
			return runCompile(args[1:], &env)
		}
	}
	return runCompile(args, &env)
}

func cliErrorf(env *Env, format string, args ...any) int {
	fmt.Fprintf(env.Stderr, "oneshader: error: "+format+"\n", args...)
	return ExitUsage
}

// splitList splits a comma-separated list, dropping empty items.
func splitList(s string) []string { return splitOn(s, false) }

// splitTargets splits a target list, which also accepts ';' between items as earlier versions wrote it.
func splitTargets(s string) []string { return splitOn(s, true) }

func splitOn(s string, semicolon bool) []string {
	var out []string
	for _, p := range strings.FieldsFunc(s, func(r rune) bool { return r == ',' || semicolon && r == ';' }) {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}

// foldEq compares ASCII text without case, as the spec-defined option values require.
func foldEq(a, b string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := 0; i < len(a); i++ {
		x, y := a[i], b[i]
		if x >= 'A' && x <= 'Z' {
			x += 'a' - 'A'
		}
		if y >= 'A' && y <= 'Z' {
			y += 'a' - 'A'
		}
		if x != y {
			return false
		}
	}
	return true
}

// parseDefine splits NAME or NAME=VALUE.
func parseDefine(s string) oneshader.Define {
	if i := strings.IndexByte(s, '='); i >= 0 {
		return oneshader.Define{Name: s[:i], Value: s[i+1:], HasValue: true}
	}
	return oneshader.Define{Name: s}
}
