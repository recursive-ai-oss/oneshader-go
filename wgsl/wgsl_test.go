package wgsl_test

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"flag"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/wgsl"
)

var update = flag.Bool("update", false, "rewrite testdata/golden.txt")

// naga validates WGSL text with the naga command line named by $NAGA; without it the check is skipped.
func naga(t *testing.T, name, text string) {
	t.Helper()
	bin := os.Getenv("NAGA")
	if bin == "" {
		return
	}
	file := filepath.Join(t.TempDir(), name+".wgsl")
	if err := os.WriteFile(file, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	out, err := exec.Command(bin, file).CombinedOutput()
	if err != nil {
		// naga's reader does not parse the subgroups extension yet
		if strings.HasPrefix(text, "enable ") && strings.Contains(text, "enable subgroups;") && strings.Contains(string(out), "subgroups") {
			return
		}
		t.Fatalf("naga: %v\n%s\n%s", err, out, text)
	}
}

// refused lists the hand-built modules WGSL cannot express, with the number of diagnostics each draws.
var refused = map[string]int{"types_16_64": 3, "coop_matrix": 1, "descriptors_atomics": 3}

func goldenPath() string { return "testdata/golden.txt" }

func readGolden() map[string]string {
	g := map[string]string{}
	f, err := os.Open(goldenPath())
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

func TestModules(t *testing.T) {
	golden := readGolden()
	got := map[string]string{}
	for _, c := range modCases {
		t.Run(c.name, func(t *testing.T) {
			m := c.build(newTB(t))
			if err := ir.Verify(m); err != nil {
				t.Fatalf("verify: %v", err)
			}
			m2, err := ir.Parse([]byte(ir.Print(m)))
			if err != nil {
				t.Fatalf("parse: %v", err)
			}
			var all strings.Builder
			_, isRefused := refused[c.name]
			for _, en := range m.Entries {
				res, err := wgslEmit(m, wgsl.Options{EntryPoint: en.Name})
				if want, ok := refused[c.name]; ok {
					var we *wgsl.Error
					if !errors.Is(err, wgsl.ErrUnsupported) || !errors.As(err, &we) || len(wgslRefusals(we)) != want {
						t.Fatalf("want %d refusals, got %v", want, err)
					}
					for _, d := range wgslRefusals(we) {
						if d.Code != "OSH5202" {
							t.Fatalf("diagnostic %v", d)
						}
					}
					continue
				}
				if err != nil {
					t.Fatalf("emit %s: %v", en.Name, err)
				}
				text := string(res.Text)
				naga(t, c.name+"_"+en.Name, text)
				// deterministic, also across a print/parse round trip
				// (the text form keeps no parameter names, so compare without names)
				first, _ := wgslEmit(m, wgsl.Options{EntryPoint: en.Name, DropNames: true})
				again, err := wgslEmit(m2, wgsl.Options{EntryPoint: en.Name, DropNames: true})
				if err != nil || first == nil || string(again.Text) != string(first.Text) {
					if again != nil {
						t.Logf("first:\n%s\nsecond:\n%s", first.Text, again.Text)
					}
					t.Fatalf("emission is not deterministic (err %v)", err)
				}
				all.WriteString(text)
				if d := os.Getenv("WGSL_DUMP"); d != "" {
					_ = os.WriteFile(filepath.Join(d, c.name+"_"+en.Name+".wgsl"), res.Text, 0o644)
				}
			}
			sum := sha256.Sum256([]byte(all.String()))
			if isRefused {
				return
			}
			got[c.name] = hex.EncodeToString(sum[:])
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
		if err := os.WriteFile(goldenPath(), []byte(sb.String()), 0o644); err != nil {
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
