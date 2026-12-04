package msl_test

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"flag"
	"os"
	"sort"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/msl"
)

var update = flag.Bool("update", false, "rewrite testdata/golden.txt")

// refused lists the modules Metal cannot express, with the code the refusal carries.
var refused = map[string]diag.Code{
	"types_16_64": msl.CodeUnsupported,
}

func readGolden() map[string]string {
	g := map[string]string{}
	f, err := os.Open("testdata/golden.txt")
	if err != nil {
		return g
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if k, v, ok := strings.Cut(sc.Text(), " "); ok {
			g[k] = v
		}
	}
	return g
}

// TestModules emits every hand-built module, checks the text is deterministic (also across a print and
// parse round trip) and pins its hash. MSL_DUMP names a directory the sources are written to, for
// compiling with Apple's metal.
func TestModules(t *testing.T) {
	golden := readGolden()
	got := map[string]string{}
	for _, c := range modCases {
		t.Run(c.name, func(t *testing.T) {
			m := c.build(newTB(t))
			res, err := msl.Emit(m, msl.Options{})
			if code, ok := refused[c.name]; ok {
				var me *msl.Error
				if !errors.As(err, &me) || me.Code != code || !errors.Is(err, msl.ErrUnsupported) {
					t.Fatalf("want a %s refusal, got %v", code, err)
				}
				return
			}
			if err != nil {
				t.Fatalf("emit: %v", err)
			}
			m2, err := ir.Parse([]byte(ir.Print(m)))
			if err != nil {
				t.Fatalf("parse: %v", err)
			}
			// Parse drops parameter names, so the round trip is compared with names stripped.
			stripped, err := msl.Emit(m, msl.Options{DropNames: true})
			if err != nil {
				t.Fatalf("emit: %v", err)
			}
			again, err := msl.Emit(m2, msl.Options{DropNames: true})
			if err != nil || len(again.Entries) != len(res.Entries) {
				t.Fatalf("re-emit: %v", err)
			}
			twice, err := msl.Emit(m, msl.Options{})
			if err != nil {
				t.Fatalf("emit: %v", err)
			}
			h := sha256.New()
			for i, e := range res.Entries {
				if !bytes.Equal(e.Source, twice.Entries[i].Source) {
					t.Fatalf("emission of %s differs between two runs", e.Name)
				}
				if !bytes.Equal(stripped.Entries[i].Source, again.Entries[i].Source) {
					t.Fatalf("emission of %s is not deterministic across a print/parse round trip", e.Name)
				}
				h.Write(e.Source)
				if d := os.Getenv("MSL_DUMP"); d != "" {
					_ = os.WriteFile(d+"/"+c.name+"_"+e.Name+".metal", e.Source, 0o644)
				}
			}
			got[c.name] = hex.EncodeToString(h.Sum(nil))
		})
	}
	if *update {
		var names []string
		for k := range got {
			names = append(names, k)
		}
		sort.Strings(names)
		var sb strings.Builder
		for _, k := range names {
			sb.WriteString(k + " " + got[k] + "\n")
		}
		if err := os.MkdirAll("testdata", 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile("testdata/golden.txt", []byte(sb.String()), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	for k, v := range got {
		if golden[k] != v {
			t.Errorf("golden hash for %s: have %s, want %s (run with -update after checking the change)", k, v, golden[k])
		}
	}
}
