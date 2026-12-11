# oneshader: performance

## Performance

Compile time against DXC 1.9.2609, the reference compiler, run as a native process, on a corpus of 105 entry points: 29 from a 2D renderer, 26 from a 3D PBR set, 24 compute kernels, 26 language-feature and type probes. Both tools compile one entry point to SPIR-V for Vulkan 1.2 at their default optimization, one process per entry point, with the blob written to disk. Every output passes `spirv-val --target-env vulkan1.2`.

| Group | Entry points | Process: DXC median | Process: ours median | Time vs DXC (geometric mean) | Fastest | Slowest | Slower than DXC | In process: median time | Allocations (median) |
|---|--:|--:|--:|---|---|---|--:|--:|--:|
| 2D renderer | 29 | 6.14 ms | 1.99 ms | 3.02× faster | 3.50× faster | 2.42× faster | 0 | 0.40 ms | 2,798 |
| 3D (PBR set) | 26 | 6.72 ms | 2.22 ms | 2.94× faster | 3.50× faster | 2.51× faster | 0 | 0.53 ms | 4,029 |
| compute | 24 | 5.99 ms | 2.09 ms | 2.89× faster | 3.32× faster | 2.72× faster | 0 | 0.39 ms | 3,888 |
| language features and types | 26 | 7.00 ms | 2.31 ms | 2.81× faster | 3.50× faster | 2.14× faster | 0 | 0.65 ms | 5,738 |
| All | 105 | 6.49 ms | 2.17 ms | 2.92× faster | 3.50× faster | 2.14× faster | 0 | 0.47 ms | 3,774 |

"Process" is wall-clock time from starting the process to its exit, the median of 15 rounds per entry point; each round runs DXC and `oneshader` back to back for every row, so drift in machine speed affects both alike. The ratio is DXC's time over ours per entry point, summarised by the geometric mean; a time within 5% of DXC's counts as a tie, and no row is slower. "In process" is `Compile` called from Go (`go test -bench CorpusSPIRV -benchmem`, median of 5 runs of 100 iterations), the cost a build tool pays per shader without a process start: the median is 0.47 ms and 3,774 allocations. DXC's allocations are not measured. Per-row figures are in [`bench/RESULTS.md`](../bench/RESULTS.md).

Where we lose or do not compete:

- **Output size.** The SPIR-V is 8.5% larger than DXC's in total (78,048 words against 71,946; larger on 97 of 105 rows), because names are kept by default; `WithKeepNames(false)` or `--no-names` drops them.
- **One row was left out.** The corpus has 106 entry points; the table counts 105. `types/byte_address_wide.hlsl` (a struct through `ByteAddressBuffer.Load<T>`) was refused when this run was taken. It compiles now, on every target but WGSL (no 64-bit integers there); the table does not include it.
- Only SPIR-V is timed: MSL, WGSL and DXIL have no counterpart in DXC's SPIR-V path. DXIL against DXC's own `-T` output is not measured. There is no pure-Go shader compiler to compare with.

Method and machine. One publishable run on 2026-12-04, Go 1.26.8 on Linux 7, an AMD Ryzen 9 7950X3D (16 cores, 32 threads, frequency scaling on) with the machine to itself: the whole machine was reserved for the run and nothing else was started on it. Load average (1 minute) was 1.46 before the run, between 1.39 and 1.86 over the 10 samples taken every 5 seconds during it, and 1.81 afterwards; the 15-minute average was still falling from 7.4 as the machine had just been drained. The corpus is `bench/corpus` (our shaders, `MIT OR Apache-2.0`); the rows are `bench/entries.tsv`, the stage and entry point of each shader the corpus' execution cases compile. One run: treat the numbers as local measurements. To reproduce: `bench/node.sh` after putting `dxc`, its libraries and `spirv-val` under `.benchtools/` (see `bench/README.md`).
