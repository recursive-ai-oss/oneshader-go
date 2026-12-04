package spirv_test

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"flag"
	"os"
	"os/exec"
	"sort"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader/ir"
	"recursiveai.org/go/oneshader/spirv"
)

var update = flag.Bool("update", false, "rewrite testdata/golden.txt")

func tool(env string) string { return os.Getenv(env) }

// validate runs spirv-val (from $SPIRV_VAL) on the binary; it skips when the tool is not configured.
func validate(t *testing.T, bin []byte, version spirv.Version) {
	t.Helper()
	val := tool("SPIRV_VAL")
	if val == "" {
		t.Log("SPIRV_VAL not set: validation skipped")
		return
	}
	env := map[spirv.Version]string{spirv.V13: "vulkan1.1", spirv.V14: "vulkan1.1spv1.4", spirv.V15: "vulkan1.2", spirv.V16: "vulkan1.3"}[version]
	cmd := exec.Command(val, "--target-env", env, "-")
	cmd.Stdin = bytes.NewReader(bin)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("spirv-val: %v\n%s", err, out)
	}
}

func disassemble(t *testing.T, bin []byte) string {
	dis := tool("SPIRV_DIS")
	if dis == "" {
		return ""
	}
	cmd := exec.Command(dis, "-")
	cmd.Stdin = bytes.NewReader(bin)
	out, _ := cmd.CombinedOutput()
	return string(out)
}

func goldenPath() string { return "testdata/golden.txt" }

func readGolden(t *testing.T) map[string]string {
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
	golden := readGolden(t)
	got := map[string]string{}
	for _, c := range modCases {
		t.Run(c.name, func(t *testing.T) {
			m := c.build(newTB(t))
			if err := ir.Verify(m); err != nil {
				t.Fatalf("verify: %v\n%s", err, ir.Print(m))
			}
			// the text form round-trips
			text := ir.Print(m)
			m2, err := ir.Parse([]byte(text))
			if err != nil {
				t.Fatalf("parse: %v", err)
			}
			if err := ir.Verify(m2); err != nil {
				t.Fatalf("verify parsed: %v", err)
			}
			if text2 := ir.Print(m2); text2 != text {
				t.Fatalf("print/parse round trip differs")
			}
			for _, ver := range []spirv.Version{spirv.V13, spirv.V14, spirv.V15, spirv.V16} {
				bin, err := spirv.Emit(m, spirv.Options{Version: ver, DebugNames: true})
				if err != nil {
					t.Fatalf("emit: %v", err)
				}
				validate(t, bin, ver)
			}
			bin, err := spirv.Emit(m, spirv.Options{})
			if err != nil {
				t.Fatalf("emit: %v", err)
			}
			validate(t, bin, spirv.V15)
			again, err := spirv.Emit(m2, spirv.Options{})
			if err != nil || !bytes.Equal(bin, again) {
				t.Fatalf("emission is not deterministic across a print/parse round trip (err %v)", err)
			}
			sum := sha256.Sum256(bin)
			got[c.name] = hex.EncodeToString(sum[:])
			if os.Getenv("SPIRV_DUMP") != "" {
				_ = os.WriteFile(os.Getenv("SPIRV_DUMP")+"/"+c.name+".spv", bin, 0o644)
			}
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
