# Phase 2 — the convection emulator coupled into FLEXPART

Phase 1 trained a neural-network emulator of FLEXPART's convection scheme offline. Phase 2 retrains it
on columns written by FLEXPART itself and **runs it inside FLEXPART**: with `FLEXPART_CONVEMU=<model.pt>`
the emulator replaces the Emanuel convection scheme in `calcmatrix`, called from Fortran through
[FTorch](https://github.com/Cambridge-ICCS/FTorch).

## Main result

24-hour FLEXPART runs over the tropical Indian Ocean (15–16 January 2023, GFS 1°, 100,000 particles),
turbulence off so that runs differ only through convection. `ref` and `ref2` are two identical runs with
FLEXPART's own scheme (their difference is run-to-run noise from the random numbers in the convective
redistribution and from 4 OpenMP threads); `noconv` has convection switched off.

| After 24 h | FLEXPART (ref / ref2, v5 run) | Emulator v5 | Emulator v2 |
|---|---|---|---|
| Convection's effect on the vertical profile reproduced | | **96 %** | 85 % |
| Vertical-profile difference from ref (relative L1) | 0.009 (ref2) | **0.042** | 0.125 |
| Mass above 5 km | 6.21 / 6.20 % | **6.24 %** | 7.24 % |
| Mass above 10 km | 1.44 / 1.41 % | **1.43 %** | 1.65 % |
| Mass in the lowest 500 m | 48.86 / 48.90 % | **48.69 %** | 43.31 % |
| Mass at 14–18 km | 0.51 / 0.50 % | 0.32 % | 0.39 % |
| Run time (4 threads, laptop) | 33 s | **53 s** (batched) | — |

Without convection 90 % of the mass stays below 500 m and nothing rises above 4 km. With v5 the share of
convection's effect that is reproduced stays at 94–97 % throughout the day (no drift). The remaining bias:
the deepest clouds detrain about one level too low (+22 % at 10–13 km, −37 % at 14–18 km, i.e. in the
tropical tropopause layer). Full hourly tables: `results/coupled_24h_v5.txt`, `results/coupled_24h_v2.txt`.

## What was done

1. **FLEXPART writes its own training data.** `flexpart_patches/patch_convdump.py` adds a dump to
   `calcmatrix` (switch `FLEXPART_CONVDUMP=1`): every convection call writes the column FLEXPART built
   (T, q, pressure on its own levels, surface pressure, previous cloud-base mass flux) and the result
   (redistribution matrix as fractions, new cloud-base mass flux). `patch_convdump_sub.py` also writes the
   compensating subsidence.
2. **Two bugs in FLEXPART 11's GFS input code fixed** (`verttransform_gfs`), found with floating-point
   traps; together they produced NaN winds and crashes over steep terrain, depending on threads and
   optimisation:
   - `patch_verttransform.py`: `dz` was not set when the target height lies above the top input level;
   - `patch_gfs_underground.py`: level heights below the ground (pressure levels under mountains) were
     never set but were read by neighbouring columns; they are now filled hypsometrically.
3. **Dataset** (`data/`): GFS 1° forecasts from the NOAA archive on AWS; `gfs_subset_download.py` fetches
   only the fields FLEXPART reads (about a third of each file, using the `.idx` index; verified to give
   bit-identical FLEXPART results). `make_gfs_dataset.sh` runs FLEXPART with the dump for 2022–2025,
   four seasons, 00 and 12 UTC, over six tropical regions (Indian Ocean, western and eastern Pacific,
   Amazon, Congo basin, South Asian monsoon): 1.5 million columns. Train 2022–2023, validation 2024,
   test 2025 (Indian Ocean); the tropical Atlantic 2025 is never used in training.
4. **Training** (`training/Phase2_Train_FLEXPART_Columns.ipynb`, Google Colab): gate → cautious cloud
   top → redistribution matrix (row-wise softmax, exact mass conservation) → new cloud-base mass flux.
   The exported TorchScript model takes FLEXPART's raw column and computes CAPE, CIN, the LCL and the
   parcel buoyancy profile internally.
5. **Coupling** (`flexpart_patches/patch_convemu.py`): the emulator sets everything `redist` needs —
   convection flag, cloud-base mass flux, cloud top, mass matrix (`frac × dpr/ga`) and subsidence. The
   subsidence is computed from the matrix: in FLEXPART's scheme it equals the net upward mass flux through
   each interface (checked on 87,351 interfaces, agreement to 1.4 × 10⁻⁷, `data/compare_sub.py`).
6. **Batching** (`flexpart_patches/patch_convemu_batch.py`): in `convmix` all grid columns of the
   mother domain are built first, the emulator runs once on all of them, and then the particles are
   moved column by column as before. Almost all of the cost of one emulator call is fixed overhead
   (about 14 ms per call, whether for 1 or 2,000 columns), so this made the 24-hour run 39 times
   faster (2,063 s → 53 s) with the same results (96 % of convection's effect, profile L1 0.045 vs 0.042
   per column, within the run-to-run noise; `results/coupled_24h_v5_batched.txt`). Batched and
   single-column calls agree to 1.4 × 10⁻⁵ on 3,000 columns, with no change of the convection decision
   or the cloud top.
7. **Evaluation** (`ftorch_test/`, `coupled/`): Fortran and Python agree to 10⁻¹⁰; then 3-hour and
   24-hour coupled runs against FLEXPART's own scheme, a repeat run (noise floor) and no convection.

## Model versions (offline test, Indian Ocean 2025 / Atlantic 2025)

| Version | Change | Mass flux, worst level ≥ 10 % of peak | Particle test W1 median (hPa) | Cloud-base flux R² |
|---|---|---|---|---|
| v1 | Indian Ocean only | 20.7 % / 111 % | 0.015 / 0.010 | 0.988 / 0.805 |
| v2 | six training regions | 16.9 % / 22.8 % | 0.020 / 0.009 | 0.985 / 0.946 |
| v3 | larger network (4 × 512) | 12.2 % / 18.0 % | 0.020 / 0.008 | 0.984 / 0.947 |
| v4 | parcel buoyancy profile as input | 12.9 % / 16.6 % | 0.019 / 0.007 | 0.989 / 0.954 |
| v5 | L1 term in the loss, stronger flux fine-tuning | 11.9 % / 21.2 % | **0.017 / 0.007** | **0.990 / 0.956** |

v1 overfitted (16 weather situations); v2–v5 do not. The median per-column off-diagonal matrix error
stays at 57–70 % for every version: the emulator places detrainment peaks about one level off, which
this metric counts heavily although the particles end up only a few hundred metres apart. The coupled
runs are the decisive test: v2 lifted too much air out of the boundary layer (its low-level flux was
overestimated); v5's flux fine-tuning removed that bias.

## Limitations

- **Speed.** With batching the emulator run takes 53 s against 33 s for FLEXPART's own scheme (one call per
  column took 34 min). Nested grids still call the emulator column by column.
- **Tropopause layer.** Too little air detrains at 14–18 km (see above).
- **One case.** The coupled evaluation so far covers one day over one region.
- **GFS quirk, not changed:** FLEXPART reads the GFS near-surface fields (10 m wind, 2 m temperature)
  without checking the height, so the last above-ground level in the file wins. The training data
  reproduce FLEXPART's behaviour as it is.

## Reproducing

Software: FLEXPART 11 (git `bb09a19`), gfortran 9.4, ecCodes, NetCDF-Fortran; FTorch built against
PyTorch 2.14.1 (CPU) with GCC 13 for its C++ part and the system gfortran for its Fortran part. The
scripts assume a working folder `~/phase2` containing them, the FLEXPART clone (`~/phase2/flexpart`)
and FTorch (`~/phase2/ftorch-install`).

1. Patch FLEXPART: `python3 patch_verttransform.py src/verttransform_mod.f90`,
   `python3 patch_gfs_underground.py src/verttransform_mod.f90`, `python3 patch_convdump.py src/conv_mod.f90`,
   `python3 patch_convdump_sub.py src/conv_mod.f90`, `python3 patch_convemu.py src/conv_mod.f90`,
   `python3 patch_convemu_batch.py src/conv_mod.f90`.
2. Normal build: `make eta=no`. Build with the emulator:
   `LIBRARY_PATH=<ftorch>/lib:<conda env>/lib:<torch>/lib:$LIBRARY_PATH make eta=no FUSER="-DUSE_FTORCH -I<ftorch>/include/ftorch" LIBS="-leccodes -leccodes_f90 -lm -lnetcdff -lftorch"`.
3. Dataset: `bash make_gfs_dataset.sh` (resumable), then upload `dataset/npz` to Google Drive.
4. Train: `training/Phase2_Train_FLEXPART_Columns.ipynb` on a Colab GPU.
5. Check the Fortran link: `bash ftorch_test/run_ftorch_test.sh <model.pt>`.
6. Coupled comparison: `bash coupled/run_long_comparison.sh <model.pt>`, then `python3 coupled/compare_long.py`;
   timed batched run: `bash coupled/run_batched_emu.sh <model.pt>`, then
   `python3 coupled/compare_long.py ~/phase2/flexpart/tests long_out_emu_batch`.
