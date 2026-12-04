# Compile-time rows

`run.py` times the `oneshader` command against DXC on the corpus in `corpus/`, one process per entry point;
`go test -bench CorpusSPIRV` times the compiler in process, with allocations. `entries.tsv` lists the rows: the
(file, stage, entry point, extra flags) of every entry point the corpus compiles. The shaders are ours, each
with its licence line (`MIT OR Apache-2.0`).

```
go build -o /tmp/oneshader ./cmd/oneshader
python3 bench/run.py --dxc /path/to/dxc --oneshader /tmp/oneshader --spirv-val /path/to/spirv-val --out result.json
go test -run '^$' -bench CorpusSPIRV -benchmem -count 5 .
```

`node.sh` does a whole publishable run (machine and load before, during and after; the process rows; the in-process rows) and expects `dxc`, its libraries and `spirv-val` under `.benchtools/`. `table.py` prints the README's summary table and `RESULTS.md`'s per-row table from its output. Method, machine and numbers are in the repository README's performance section; `RESULTS.md` is the per-row table of the published run.
