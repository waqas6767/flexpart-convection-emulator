#!/usr/bin/env bash
# Phase 2, step E2: 24-hour comparison, 100,000 particles, four runs (ref, ref2, emu, noconv).
# Usage (FLEXPART environment, conda base for python):  bash run_long_comparison.sh [model.pt]
set -u
MODEL=${1:-$HOME/phase2/model/convection_emulator.pt}
T=$HOME/phase2/flexpart/tests
MET=$HOME/phase2/gfs/long_20230115
URL=https://noaa-gfs-bdp-pds.s3.amazonaws.com
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OMP_STACKSIZE=${OMP_STACKSIZE:-1G}
ulimit -s unlimited 2>/dev/null

# ---- 1. GFS files: 15 Jan 2023 cycles 00/06/12/18 (+3 h, +6 h) and 16 Jan 00 UTC (+3 h, +6 h)
mkdir -p "$MET"
{
  printf "XXXXXX EMPTY LINES XXXXXXXXX\nXXXXXX EMPTY LINES XXXXXXXX\n"
  printf "YYYYMMDD HHMMSS   name of the file(up to 80 characters)\n"
} > "$MET/AVAILABLE"
for dc in 20230115_00 20230115_06 20230115_12 20230115_18 20230116_00; do
  d=${dc%_*}; c=${dc#*_}
  for f in 003 006; do
    name=gfs.t${c}z.pgrb2.1p00.f${f}; out="$MET/${d}_$name"
    if [ ! -s "$out" ]; then
      python3 "$HOME/phase2/gfs_subset_download.py" "$URL/gfs.$d/$c/atmos/$name" "$MET/raw_${d}_$name" || exit 1
      grib_copy -w typeOfLevel!=isobaricInPa "$MET/raw_${d}_$name" "$out" && rm -f "$MET/raw_${d}_$name"
    fi
    h=$((10#$c + 10#$f)); vd=$d
    if [ $h -ge 24 ]; then h=$((h - 24)); vd=$(date -d "$d + 1 day" +%Y%m%d); fi
    printf "%s %02d0000      %s    ON DISK\n" "$vd" "$h" "${d}_$name" >> "$MET/AVAILABLE"
  done
done
echo "== AVAILABLE"; tail -10 "$MET/AVAILABLE"

# ---- 2. case folders: 24 h from 15 Jan 03 UTC, 100,000 particles, hourly gridded output
cd "$T"
rm -rf long_case long_noconv
cp -r cmp_case long_case
sed -i -E "s/^( IBDATE *= *)[0-9]+/\120230115/; s/^( IBTIME *= *)[0-9]+/\1030000/; \
           s/^( IEDATE *= *)[0-9]+/\120230116/; s/^( IETIME *= *)[0-9]+/\1030000/; \
           s/^( IPOUT *= *)[0-9]+/\10/" long_case/COMMAND
sed -i -E "s/^( PARTS *= *)[0-9]+/\1100000/" long_case/RELEASES
cp -r long_case long_noconv
sed -i -E 's/^( LCONVECTION *= *)[0-9]+/\10/' long_noconv/COMMAND
echo "== settings"; grep -E "^ (IBDATE|IBTIME|IEDATE|IETIME|LCONVECTION)" long_case/COMMAND long_noconv/COMMAND | tr -s ' '
grep -E "^ (PARTS|LON1|LON2|LAT1|LAT2|IDATE1|ITIME1)" long_case/RELEASES | tr -s ' '

for r in ref ref2 emu noconv; do
  opt=./long_case/; [ $r = noconv ] && opt=./long_noconv/
  rm -rf long_out_$r; mkdir -p long_out_$r
  printf "%s\n./long_out_%s/\n%s/\n%s/AVAILABLE\n" "$opt" "$r" "$MET" "$MET" > pathnames_long_$r
done
run() {
  local start=$(date +%s)
  env $3 "$2" pathnames_long_$1 > run_long_$1.log 2>&1
  echo "$1: exit $?, $(( $(date +%s) - start )) s, $(grep -c CONGRAT run_long_$1.log) x CONGRATULATIONS, $(grep -c CONVEMU run_long_$1.log) x CONVEMU"
}
echo "== runs (the emulator run takes the longest)"
run ref ../src/FLEXPART_ref ""
run ref2 ../src/FLEXPART_ref ""
run noconv ../src/FLEXPART_ref ""
run emu ../src/FLEXPART "FLEXPART_CONVEMU=$MODEL"
