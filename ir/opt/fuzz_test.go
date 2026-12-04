package opt_test

import (
	"errors"
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/ir/opt"
)

// FuzzRun parses text IR and optimizes it. Whatever the module, Run must not panic, must not leave a
// verified module invalid, and must give the same result twice.
func FuzzRun(f *testing.F) {
	seeds := []string{
		wrap(loopAccumulate),
		"struct @P { a: u32, b: u32 }\n" + wrap(aggregates),
		hdr + funcSq + funcPick + funcFind + funcNested + "func @main() -> void {\n" + callMain + "}\n" + tail,
	}
	for _, s := range seeds {
		f.Add([]byte(s))
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<15 {
			return
		}
		m, err := ir.Parse(data)
		if err != nil || ir.Verify(m) != nil {
			return
		}
		m2, _ := ir.Parse(data)
		o := opt.Options{VerifyEachPass: true, Limits: ir.Limits{MaxInsts: 1 << 14}}
		_, err = opt.Run(m, o)
		var pe *opt.PassError
		if errors.As(err, &pe) {
			t.Fatalf("pass broke the module: %v\n%s", err, ir.Print(m))
		}
		if _, err2 := opt.Run(m2, o); (err == nil) != (err2 == nil) || err == nil && ir.Print(m) != ir.Print(m2) {
			t.Fatalf("not deterministic")
		}
	})
}
