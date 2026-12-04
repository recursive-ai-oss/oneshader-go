package oneshader

import "runtime/debug"

// devVersion is the version Version reports when the build carries no module version, as in a checkout
// built with go build.
const devVersion = "0.1.0-dev"

// Version returns the version of this library: the module version recorded in the build information of the
// running program (the version a go.mod requires, or the main module's own), and "0.1.0-dev" when the
// program was built from a checkout and so carries none.
func Version() string {
	bi, ok := debug.ReadBuildInfo()
	if !ok {
		return devVersion
	}
	const path = "recursiveai.org/go/oneshader"
	if bi.Main.Path == path && bi.Main.Version != "" && bi.Main.Version != "(devel)" {
		return bi.Main.Version
	}
	for _, d := range bi.Deps {
		if d.Path == path {
			if d.Replace != nil && d.Replace.Version != "" {
				return d.Replace.Version
			}
			if d.Version != "" && d.Version != "(devel)" {
				return d.Version
			}
		}
	}
	return devVersion
}
