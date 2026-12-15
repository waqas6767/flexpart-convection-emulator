#!/usr/bin/env bash
# Phase 2: 24-hour emulator run with the batched convmix (same case as run_long_comparison.sh).
# Needs the case folders and GFS files from run_long_comparison.sh. Output: long_out_emu_batch
# Usage (FLEXPART environment):  bash run_batched_emu.sh <model.pt>
set -u
MODEL=${1:?usage: bash run_batched_emu.sh <model.pt>}
T=$HOME/phase2/flexpart/tests
MET=$HOME/phase2/gfs/long_20230115
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OMP_STACKSIZE=${OMP_STACKSIZE:-1G}
ulimit -s unlimited 2>/dev/null
cd "$T" || exit 1
[ -d long_case ] || { echo "long_case missing: run run_long_comparison.sh first"; exit 1; }
if ldd ../src/FLEXPART | grep -q "not found"; then
  echo "== libraries not found:"; ldd ../src/FLEXPART | grep "not found"; exit 1
fi
rm -rf long_out_emu_batch; mkdir -p long_out_emu_batch
printf "./long_case/\n./long_out_emu_batch/\n%s/\n%s/AVAILABLE\n" "$MET" "$MET" > pathnames_long_emu_batch
echo "== batched emulator run started $(date +%H:%M:%S)"
start=$(date +%s)
env FLEXPART_CONVEMU="$MODEL" ../src/FLEXPART pathnames_long_emu_batch > run_long_emu_batch.log 2>&1
echo "emu_batch: exit $?, $(( $(date +%s) - start )) s, $(grep -c CONGRAT run_long_emu_batch.log) x CONGRATULATIONS, $(grep -c CONVEMU run_long_emu_batch.log) x CONVEMU"
echo "(per-column emulator run before: about 2063 s; FLEXPART's own scheme: about 33 s)"
