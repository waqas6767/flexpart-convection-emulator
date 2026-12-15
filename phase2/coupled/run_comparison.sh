#!/usr/bin/env bash
# Phase 2, step E: same GFS case three times - FLEXPART's convection (ref), the emulator (emu),
# and no convection (noconv) - with an output grid over the release region and particle output.
# Usage (FLEXPART environment):  bash run_comparison.sh [model.pt]
set -u
MODEL=${1:-$HOME/phase2/model/convection_emulator.pt}
T=$HOME/phase2/flexpart/tests
cd "$T"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OMP_STACKSIZE=${OMP_STACKSIZE:-1G}
ulimit -s unlimited 2>/dev/null

rm -rf cmp_case cmp_noconv
cp -r gfs_case cmp_case
cat > cmp_case/OUTGRID <<'EOG'
&OUTGRID
 OUTLON0=     55.00,
 OUTLAT0=    -15.00,
 NUMXGRID=       50,
 NUMYGRID=       30,
 DXOUT=        1.00,
 DYOUT=        1.00,
 OUTHEIGHTS= 500.0, 1000.0, 1500.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0, 7000.0, 8000.0,
             9000.0, 10000.0, 11000.0, 12000.0, 13000.0, 14000.0, 15000.0, 16000.0, 17000.0,
             18000.0, 20000.0,
 /
EOG
sed -i -E 's/^( IPOUT *= *)[0-9]+/\11/' cmp_case/COMMAND
cp -r cmp_case cmp_noconv
sed -i -E 's/^( LCONVECTION *= *)[0-9]+/\10/' cmp_noconv/COMMAND
grep -E "^ (IPOUT|LCONVECTION)" cmp_case/COMMAND cmp_noconv/COMMAND

MET=$(sed -n 3p pathnames_gfs_hpa)
for r in ref ref2 emu noconv; do
  opt=./cmp_case/; [ $r = noconv ] && opt=./cmp_noconv/
  rm -rf out_$r; mkdir -p out_$r
  printf "%s\n./out_%s/\n%s\n%sAVAILABLE\n" "$opt" "$r" "$MET" "$MET" > pathnames_$r
done

run() {  # name, binary, extra environment
  local start=$(date +%s)
  env $3 "$2" pathnames_$1 > run_$1.log 2>&1
  local rc=$?
  echo "$1: exit $rc, $(( $(date +%s) - start )) s, $(grep -c CONGRAT run_$1.log) x CONGRATULATIONS, $(grep -c CONVEMU run_$1.log) x CONVEMU"
}
run ref ../src/FLEXPART_ref ""
run ref2 ../src/FLEXPART_ref ""     # identical repeat: run-to-run noise (4 threads)
run noconv ../src/FLEXPART_ref ""
run emu ../src/FLEXPART "FLEXPART_CONVEMU=$MODEL"
ls out_ref/partoutput* out_emu/partoutput* 2>/dev/null
