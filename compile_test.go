package oneshader

import (
	"errors"
	"os"
	"path/filepath"
	"recursiveai.org/go/oneshader/diag"
	"strings"
	"testing"
	"testing/fstest"
)

func TestDiagnosticString(t *testing.T) {
	d := Diagnostic{Severity: SeverityError, Code: diag.CodeSyntaxExpected, Message: "expected ';'\r\nadd it",
		Span: Span{File: "a.hlsl", Line: 3, Column: 7}}
	if got, want := d.String(), "a.hlsl(3,7): error OSH0200: expected ';' add it"; got != want {
		t.Fatalf("got %q want %q", got, want)
	}
	d = Diagnostic{Severity: SeverityWarning, Code: diag.CodeOptimizerFallback, Message: "m"}
	if got, want := d.String(), "OneShader: warning "+string(diag.CodeOptimizerFallback)+": m"; got != want {
		t.Fatalf("got %q want %q", got, want)
	}
}

func TestCompileSuccess(t *testing.T) {
	res, err := Compile([]byte("float4 main(float4 p : POSITION) : SV_Position { return p; }"))
	if err != nil || !res.Success() || len(res.Unit.Decls) != 1 || len(res.Files) != 1 || res.Files[0] != "main.hlsl" {
		t.Fatalf("err=%v res=%+v", err, res)
	}
}

func TestCompileErrorsAreValues(t *testing.T) {
	res, err := Compile([]byte("void f() { int x = ; }"), WithName("bad.hlsl"))
	var de *DiagnosticsError
	if !errors.As(err, &de) || res == nil || res.Success() || len(de.Diagnostics) == 0 {
		t.Fatalf("err=%v", err)
	}
	if !strings.HasPrefix(de.Diagnostics[0].String(), "bad.hlsl(1,") || errors.Is(err, ErrLimit) {
		t.Fatalf("diag %q", de.Diagnostics[0])
	}
	if !strings.Contains(err.Error(), string(de.Diagnostics[0].Code)) {
		t.Fatalf("Error() = %q", err.Error())
	}
}

func TestCompileDefinesAndIncludes(t *testing.T) {
	fsys := fstest.MapFS{"inc/k.h": {Data: []byte("#define K 3\n")}}
	src := []byte("#include \"k.h\"\n#if MODE == 2\nint a = K;\n#endif\n")
	res, err := Compile(src, WithIncludeFS(fsys, "inc"), WithDefine("MODE", "2"))
	if err != nil || len(res.Unit.Decls) != 1 || len(res.Files) != 2 {
		t.Fatalf("err=%v res=%+v", err, res)
	}
	res, _ = Compile(src, WithIncludeFS(fsys, "inc"), WithDefines(Define{Name: "MODE", Value: "1", HasValue: true}))
	if len(res.Unit.Decls) != 0 {
		t.Fatal("MODE==1 should drop the declaration")
	}
	// Without a resolver every include is an error that says so.
	_, err = Compile(src)
	if err == nil || !strings.Contains(err.Error(), string(diag.CodeIncludeNotFound)) {
		t.Fatalf("err=%v", err)
	}
	// A custom resolver wins.
	r := ResolverFunc(func(IncludeRequest) (IncludeFile, error) {
		return IncludeFile{Path: "z.h", Data: []byte("#define K 9\n")}, nil
	})
	res, err = Compile(src, WithIncludeResolver(r), WithDefine("MODE", "2"))
	if err != nil || len(res.Files) != 2 || res.Files[1] != "z.h" {
		t.Fatalf("err=%v files=%v", err, res.Files)
	}
}

func TestCompileFSAndFile(t *testing.T) {
	fsys := fstest.MapFS{
		"s/main.hlsl": {Data: []byte("#include \"h.h\"\nint a = H;\n")},
		"s/h.h":       {Data: []byte("#define H 1\n")},
	}
	if _, err := CompileFS(fsys, "s/main.hlsl"); err != nil {
		t.Fatal(err)
	}
	_, err := CompileFS(fsys, "s/missing.hlsl")
	var de *DiagnosticsError
	if !errors.As(err, &de) || de.Diagnostics[0].Code != diag.CodeFileNotReadable {
		t.Fatalf("err=%v", err)
	}
	dir := t.TempDir()
	if e := os.WriteFile(filepath.Join(dir, "m.hlsl"), []byte("#include \"h.h\"\nint a = H;\n"), 0o644); e != nil {
		t.Fatal(e)
	}
	if e := os.WriteFile(filepath.Join(dir, "h.h"), []byte("#define H 1\n"), 0o644); e != nil {
		t.Fatal(e)
	}
	res, err := CompileFile(filepath.Join(dir, "m.hlsl"))
	if err != nil || len(res.Files) != 2 {
		t.Fatalf("err=%v files=%v", err, res.Files)
	}
}

func TestCompileTargets(t *testing.T) {
	for _, tg := range []Target{TargetSPIRV, TargetMSL, TargetWGSL} {
		if _, err := Compile([]byte("int a;"), WithTargets(tg)); err != nil {
			t.Fatalf("%v: %v", tg, err)
		}
	}
	_, err := Compile([]byte("int a;"), WithTargets(Target(99)))
	if err == nil || !strings.Contains(err.Error(), string(diag.CodeTargetNotAvailable)) {
		t.Fatalf("err=%v", err)
	}
}

func TestErrLimit(t *testing.T) {
	deep := strings.Repeat("(", 500)
	_, err := Compile([]byte("int x = "+deep+"1;"), WithLimits(Limits{MaxNesting: 20}))
	if !errors.Is(err, ErrLimit) {
		t.Fatalf("err=%v", err)
	}
	_, err = Compile([]byte(strings.Repeat("#bogus\n", 50)), WithLimits(Limits{MaxErrors: 3}))
	if !errors.Is(err, ErrLimit) {
		t.Fatalf("error cap: err=%v", err)
	}
}

func TestLimitsDefaults(t *testing.T) {
	l := Limits{MaxIncludeCount: -1}.WithDefaults()
	if l.MaxIncludeCount != 0 || l.MaxIncludeDepth != 64 || l.MaxNesting != 256 || l.MaxErrors != 100 {
		t.Fatalf("%+v", l)
	}
}

func TestCorpusCompilesClean(t *testing.T) {
	files, _ := filepath.Glob("testdata/corpus/*.hlsl")
	if len(files) != 4 {
		t.Fatalf("found %d corpus files", len(files))
	}
	for _, f := range files {
		if _, err := CompileFile(f); err != nil {
			t.Errorf("%s: %v", f, err)
		}
	}
}

func BenchmarkCompile(b *testing.B) {
	src, err := os.ReadFile("testdata/corpus/loop_exits.hlsl")
	if err != nil {
		b.Fatal(err)
	}
	b.SetBytes(int64(len(src)))
	b.ReportAllocs()
	for b.Loop() {
		if _, err := Compile(src); err != nil {
			b.Fatal(err)
		}
	}
}
