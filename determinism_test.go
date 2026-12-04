package oneshader

import (
	"bytes"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Two compiles of one source with the same options give byte-identical blobs and reflection on every
// target. The sources are the fuzz seeds, the examples and, when ONESHADER_CORPUS names a folder, every
// .hlsl file under it (compile errors are fine: the diagnostics must repeat too).
func TestDeterministicOutput(t *testing.T) {
	type src struct {
		name string
		data []byte
	}
	var srcs []src
	for i, s := range fuzzCompileSeeds {
		srcs = append(srcs, src{"seed" + string(rune('0'+i)), []byte(s)})
	}
	roots := []string{"examples"}
	if c := os.Getenv("ONESHADER_CORPUS"); c != "" {
		roots = append(roots, c)
	}
	for _, root := range roots {
		_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
			if err == nil && !d.IsDir() && strings.HasSuffix(p, ".hlsl") {
				if b, err := os.ReadFile(p); err == nil && len(b) < 256<<10 {
					srcs = append(srcs, src{p, b})
				}
			}
			return nil
		})
	}
	targets := []Option{WithTargets(TargetSPIRV, TargetMSL, TargetWGSL, TargetDXIL)}
	for _, s := range srcs {
		opts := append([]Option{WithName(filepath.Base(s.name))}, targets...)
		if dir := filepath.Dir(s.name); dir != "." {
			opts = append(opts, WithIncludeDirs(dir))
		}
		a, ea := Compile(s.data, opts...)
		b, eb := Compile(s.data, opts...)
		if (ea == nil) != (eb == nil) || (ea != nil && ea.Error() != eb.Error()) {
			t.Errorf("%s: diagnostics differ between runs", s.name)
			continue
		}
		if len(a.Blobs) != len(b.Blobs) {
			t.Errorf("%s: %d blobs then %d", s.name, len(a.Blobs), len(b.Blobs))
			continue
		}
		for i := range a.Blobs {
			if a.Blobs[i].Entry != b.Blobs[i].Entry || a.Blobs[i].Target != b.Blobs[i].Target || !bytes.Equal(a.Blobs[i].Data, b.Blobs[i].Data) {
				t.Errorf("%s: blob %d (%s %s) differs between runs", s.name, i, a.Blobs[i].Entry, a.Blobs[i].Target)
			}
		}
		if a.Reflection != nil && b.Reflection != nil {
			ja, _ := a.Reflection.MarshalJSON()
			jb, _ := b.Reflection.MarshalJSON()
			if !bytes.Equal(ja, jb) {
				t.Errorf("%s: reflection differs between runs", s.name)
			}
		}
	}
}
