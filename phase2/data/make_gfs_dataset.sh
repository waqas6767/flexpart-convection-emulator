#!/usr/bin/env bash
# =============================================================================
# Phase 2: build the FLEXPART convection training set from GFS data.
#
# For each case (date + GFS cycle) it:
#   1. downloads the 3 h, 6 h and 9 h GFS forecasts (1 deg) from the AWS archive,
#      only the fields FLEXPART reads (gfs_subset_download.py, via the .idx index)
#   2. removes the levels above 1 hPa (typeOfLevel=isobaricInPa)
#   3. runs FLEXPART (patched, FLEXPART_CONVDUMP=1) for 3 h with particles
#      released over the region, so convection is computed in every cell
#   4. converts the dumped columns to one .npz file per case
#
# Resumable: a case whose .npz already exists is skipped; partial downloads
# continue where they stopped. Run it again after any interruption.
#
# Usage (from the conda base environment, which has numpy):
#   bash make_gfs_dataset.sh            # all cases
#   DRYRUN=1 bash make_gfs_dataset.sh   # only print the plan
#   ONLY=20250105_00 bash make_gfs_dataset.sh   # one case (for testing)
# =============================================================================
set -u

# ---------------------------------------------------------------- settings ---
FLEXPART_BIN="$HOME/phase2/flexpart/src/FLEXPART"
TEMPLATE="$HOME/phase2/flexpart/tests/gfs_case"      # COMMAND, RELEASES, OUTGRID, SPECIES ...
READER="$HOME/phase2/read_convdump.py"
DOWNLOADER="$HOME/phase2/gfs_subset_download.py"   # fetches only the fields FLEXPART reads
WORK="${WORK:-$HOME/phase2/dataset}"
URL="https://noaa-gfs-bdp-pds.s3.amazonaws.com"

YEARS="2022 2023 2024 2025"
MONTHS="01 04 07 10"
DAYS="05"
CYCLES="00 12"

split_of_year() {            # train / val / test by year
  case "$1" in
    2022|2023) echo train ;;
    2024)      echo val ;;
    2025)      echo test ;;
  esac
}

# region name, lon1 lon2 lat1 lat2
REGION_MAIN="indian 60 100 -10 10"
REGION_HELDOUT="atlantic -40 0 -10 10"   # run only for test-year cases
# extra tropical regions for the training and validation years: more weather variety from the
# same (global) GFS files, at no extra download. The Atlantic stays unseen.
REGIONS_EXTRA=(
  "wpacific 130 170 -10 10"     # western Pacific warm pool
  "epacific -130 -90 -10 10"    # eastern Pacific ITCZ
  "amazon -70 -45 -15 5"        # South American land convection
  "africa 10 40 -10 10"         # Congo basin land convection
  "southasia 70 100 10 25"      # South Asian monsoon (India, Bay of Bengal)
)

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OMP_STACKSIZE=${OMP_STACKSIZE:-1G}
ulimit -s unlimited 2>/dev/null

# ------------------------------------------------------------------ checks ---
DRYRUN=${DRYRUN:-0}
ONLY=${ONLY:-}
if [ "$DRYRUN" != 1 ]; then
  for f in "$FLEXPART_BIN" "$READER" "$DOWNLOADER"; do
    [ -e "$f" ] || { echo "Missing: $f"; exit 1; }
  done
  [ -d "$TEMPLATE" ] || { echo "Missing template folder: $TEMPLATE"; exit 1; }
  python3 -c "import numpy" 2>/dev/null || { echo "python3 has no numpy: run 'conda activate base' first"; exit 1; }
  command -v grib_copy >/dev/null || { echo "grib_copy not found (libeccodes-tools)"; exit 1; }
fi
mkdir -p "$WORK"/{met,runs,npz/train,npz/val,npz/test,logs}
LOG="$WORK/logs/progress.log"

hh() { printf "%02d" $((10#$1)); }

# ---------------------------------------------------------------- functions ---
download_case() {   # $1=date $2=cycle -> filtered files + AVAILABLE in met/<date>_<cycle>
  local d=$1 c=$2 dir="$WORK/met/${1}_${2}"
  mkdir -p "$dir"
  local f valid
  for f in 003 006 009; do
    local name="gfs.t${c}z.pgrb2.1p00.f${f}"
    [ -s "$dir/$name" ] && continue                      # filtered file already there
    python3 "$DOWNLOADER" "$URL/gfs.$d/$c/atmos/$name" "$dir/raw_$name" \
      || { echo "  download failed: $name"; return 1; }
    grib_copy -w typeOfLevel!=isobaricInPa "$dir/raw_$name" "$dir/$name" || return 1
    rm -f "$dir/raw_$name"
  done
  {
    printf "XXXXXX EMPTY LINES XXXXXXXXX\nXXXXXX EMPTY LINES XXXXXXXX\n"
    printf "YYYYMMDD HHMMSS   name of the file(up to 80 characters)\n"
    for f in 003 006 009; do
      valid=$(hh $((10#$c + 10#$f)))
      printf "%s %s0000      gfs.t%sz.pgrb2.1p00.f%s    ON DISK\n" "$d" "$valid" "$c" "$f"
    done
  } > "$dir/AVAILABLE"
}

run_case() {   # $1=date $2=cycle $3=split $4=region name $5-$8=lon1 lon2 lat1 lat2
  local d=$1 c=$2 split=$3 reg=$4 lon1=$5 lon2=$6 lat1=$7 lat2=$8
  local id="${d}_${c}_${reg}"
  local out="$WORK/npz/$split/$id.npz"
  [ -s "$out" ] && { echo "  $id: already done"; return 0; }
  local run="$WORK/runs/$id" met="$WORK/met/${d}_${c}"
  local t0=$(hh $((10#$c + 3))) t1=$(hh $((10#$c + 6)))
  rm -rf "$run"; mkdir -p "$run/output"
  cp -r "$TEMPLATE" "$run/options"
  sed -i -E "s/^( IBDATE *= *)[0-9]+/\1$d/; s/^( IEDATE *= *)[0-9]+/\1$d/; \
             s/^( IBTIME *= *)[0-9]+/\1${t0}0000/; s/^( IETIME *= *)[0-9]+/\1${t1}0000/" "$run/options/COMMAND"
  sed -i -E "s/^( IDATE[12] *= *)[0-9]+/\1$d/; s/^( ITIME1 *= *)[0-9]+/\1${t0}0000/; s/^( ITIME2 *= *)[0-9]+/\1${t0}3000/; \
             s/^( LON1 *= *)[-0-9.]+/\1$lon1.000/; s/^( LON2 *= *)[-0-9.]+/\1$lon2.000/; \
             s/^( LAT1 *= *)[-0-9.]+/\1$lat1.000/; s/^( LAT2 *= *)[-0-9.]+/\1$lat2.000/" "$run/options/RELEASES"
  printf "./options/\n./output/\n%s/\n%s/AVAILABLE\n" "$met" "$met" > "$run/pathnames"
  local start=$(date +%s)
  ( cd "$run" && FLEXPART_CONVDUMP=1 "$FLEXPART_BIN" pathnames > flexpart.log 2>&1 )
  local rc=$?
  if [ $rc -ne 0 ] || ! grep -q CONGRAT "$run/flexpart.log"; then
    echo "  $id: FLEXPART FAILED (exit $rc), see $run/flexpart.log"; return 1
  fi
  python3 "$READER" "$run" "$out" > "$run/reader.log" 2>&1 || { echo "  $id: reader failed, see $run/reader.log"; return 1; }
  rm -f "$run"/convdump_t*.bin
  local ncol=$(grep -m1 "^Columns:" "$run/reader.log" | awk '{print $2}')
  local acc=$(grep -m1 "^Accepted" "$run/reader.log" | sed -E 's/.*: ([0-9]+) .*/\1/')
  echo "  $id: $ncol columns, $acc convective, $(( $(date +%s) - start )) s"
}

# --------------------------------------------------------------- the cases ---
cases=()
for y in $YEARS; do for m in $MONTHS; do for dd in $DAYS; do for c in $CYCLES; do
  cases+=("$y$m$dd $c $(split_of_year $y)")
done; done; done; done

echo "Cases: ${#cases[@]}   (work folder: $WORK)"
n=0; nfail=0
for entry in "${cases[@]}"; do
  set -- $entry; d=$1; c=$2; split=$3
  [ -n "$ONLY" ] && [ "${d}_${c}" != "$ONLY" ] && continue
  n=$((n+1))
  regions=("$REGION_MAIN")
  if [ "$split" = test ]; then regions+=("$REGION_HELDOUT"); else regions+=("${REGIONS_EXTRA[@]}"); fi
  if [ "$DRYRUN" = 1 ]; then
    for r in "${regions[@]}"; do echo "  $d ${c}Z  $split  ${r%% *}"; done
    continue
  fi
  echo "[$n] $d ${c}Z ($split)  $(date '+%H:%M')"
  download_case "$d" "$c" || { nfail=$((nfail+1)); echo "$d $c download FAILED" >> "$LOG"; continue; }
  for r in "${regions[@]}"; do
    run_case "$d" "$c" "$split" $r | tee -a "$LOG" || nfail=$((nfail+1))
  done
done
echo "Finished: $n cases processed, $nfail failures. Summary in $LOG"
