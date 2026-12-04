#!/bin/bash
# One publishable run on a quiet machine: machine and load before, the process rows against DXC, the
# in-process rows, machine and load after. Writes into out/.
set -u
export GOTOOLCHAIN=local TMPDIR=$PWD/.cache/tmp GOCACHE=$PWD/.cache/gocache GOMODCACHE=$PWD/.cache/gomod CGO_ENABLED=0
mkdir -p "$TMPDIR" out
snap() { echo "--- $1 $(date -u +%FT%TZ)"; echo "load: $(cat /proc/loadavg)"; }
{
  lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket|MHz'; nproc; uname -sr; go version
  snap before
} > out/machine.txt
go build -o out/oneshader ./cmd/oneshader || exit 1
( while sleep 5; do echo "$(date -u +%T) $(cat /proc/loadavg)"; done > out/load.log ) &
LP=$!
python3 bench/run.py --dxc .benchtools/dxc/bin/dxc --oneshader out/oneshader --spirv-val .benchtools/spirv/spirv-val \
  --rounds "${ROUNDS:-15}" --out out/process.json > out/process.log 2>&1
snap "after process rows" >> out/machine.txt
go test -run '^$' -bench CorpusSPIRV -benchmem -benchtime "${BENCHTIME:-100x}" -count "${COUNT:-5}" . > out/inproc.txt 2>&1
kill $LP
snap after >> out/machine.txt
tail -3 out/process.log
