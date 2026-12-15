#!/usr/bin/env bash
# Phase 2, step D1: build and run the Fortran FTorch smoke test on the laptop.
# Run from the 'ftorch' conda environment:   conda activate ftorch && bash run_ftorch_test.sh <model.pt>
set -e
MODEL=${1:?usage: bash run_ftorch_test.sh <model.pt> [case.npz]}
CASE=${2:-$HOME/phase2/dataset/npz/test/20250105_00_indian.npz}
FT=$HOME/phase2/ftorch-install
[ -n "$CONDA_PREFIX" ] && [ "$(basename "$CONDA_PREFIX")" = ftorch ] || { echo "Run 'conda activate ftorch' first"; exit 1; }
unset CPATH LIBRARY_PATH          # the FLEXPART settings must not leak into this build
TL=$(python -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')
cd "$(dirname "$0")"

echo "== compiling test_emulator.f90 with $(/usr/bin/gfortran --version | head -1)"
/usr/bin/gfortran -O2 test_emulator.f90 -I"$FT/include/ftorch" -L"$FT/lib" -lftorch \
  -Wl,--disable-new-dtags -Wl,-rpath,"$FT/lib" -Wl,-rpath,"$CONDA_PREFIX/lib" -Wl,-rpath,"$TL" \
  -o test_emulator
echo "== libraries the program will use"
ldd ./test_emulator | grep -E "ftorch|torch_cpu|c10|stdc\+\+|gfortran|not found" | sed 's/ (0x.*//'

echo "== Python: test columns and reference output"
python emulator_fortran_test.py prepare "$MODEL" "$CASE"
echo "== Fortran: run the emulator through FTorch"
./test_emulator "$MODEL"
echo "== compare"
python emulator_fortran_test.py compare
