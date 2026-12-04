package oneshader_test

import (
	"bufio"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"recursiveai.org/go/oneshader"
)

// benchRow is one (file, stage, entry point) line of bench/entries.tsv.
type benchRow struct {
	file, stage, entry, flags string
}

func benchRows(tb testing.TB) []benchRow {
	f, err := os.Open(filepath.Join("bench", "entries.tsv"))
	if err != nil {
		tb.Skip("no bench corpus:", err)
	}
	defer f.Close()
	var rows []benchRow
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		p := strings.Split(sc.Text(), "\t")
		if len(p) == 4 {
			rows = append(rows, benchRow{p[0], p[1], p[2], p[3]})
		}
	}
	return rows
}

func (r benchRow) options() []oneshader.Option {
	stage := map[string]oneshader.Stage{"vs": oneshader.StageVertex, "ps": oneshader.StagePixel, "cs": oneshader.StageCompute}[r.stage]
	profile := r.stage + "_6_6"
	return []oneshader.Option{
		oneshader.WithEnable16BitTypes(r.flags == "-enable-16bit-types"),
		oneshader.WithTargets(oneshader.TargetSPIRV),
		oneshader.WithTargetProfile(profile),
		oneshader.WithEntryPoints(oneshader.EntryRequest{Name: r.entry, Stage: stage}),
	}
}

// BenchmarkCorpusSPIRV compiles every corpus entry point to SPIR-V in process, one sub-benchmark per row: the
// compiler's own time and allocations, without a process start. Rows the compiler refuses are skipped and
// named, so the table can say which they are.
func BenchmarkCorpusSPIRV(b *testing.B) {
	for _, r := range benchRows(b) {
		b.Run(strings.ReplaceAll(r.file, "/", "_")+"/"+r.entry, func(b *testing.B) {
			path := filepath.Join("bench", "corpus", r.file)
			opts := r.options()
			if res, _ := oneshader.CompileFile(path, opts...); res == nil || !res.Success() {
				b.Skip("does not compile: " + firstError(res))
			}
			b.ReportAllocs()
			for b.Loop() {
				oneshader.CompileFile(path, opts...)
			}
		})
	}
}

func firstError(res *oneshader.Result) string {
	if res == nil {
		return "no result"
	}
	if errs := res.Errors(); len(errs) > 0 {
		return errs[0].Message
	}
	return "no blobs"
}
