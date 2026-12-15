#!/usr/bin/env python3
"""Hour-by-hour comparison of the 24-hour runs (ref, ref2 = identical repeat, emu, noconv).
Usage: python3 compare_long.py [tests folder] [emulator output folder name, default long_out_emu]"""
import glob, os, sys
import numpy as np
from netCDF4 import Dataset

T = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/phase2/flexpart/tests")
RUNS = ["ref", "ref2", "emu", "noconv"]
EMU_DIR = sys.argv[2] if len(sys.argv) > 2 else "long_out_emu"
C, H = {}, None
for r in RUNS:
    folder = EMU_DIR if r == "emu" else f"long_out_{r}"
    f = sorted(x for x in glob.glob(os.path.join(T, folder, "grid_conc*.nc")) if "_init" not in x)
    if not f:
        sys.exit(f"{r}: no grid_conc file in long_out_{r}")
    d = Dataset(f[-1])
    C[r] = np.ma.filled(d.variables["spec001_mr"][:], 0.0)[0, 0].astype(float)   # time, height, lat, lon
    H = np.array(d.variables["height"][:])
nt = min(c.shape[0] for c in C.values())
prof = {r: C[r][:nt].sum(axis=(2, 3)) for r in RUNS}                 # time, height
tot = {r: prof[r].sum(axis=1) for r in RUNS}
share = lambda r, z: 100 * prof[r][:, H > z].sum(axis=1) / tot[r]
l1 = lambda r: np.abs(prof[r] / tot[r][:, None] - prof["ref"] / tot["ref"][:, None]).sum(axis=1)

print(f"{nt} hourly outputs, top levels (m): {', '.join(f'{h:.0f}' for h in H[-4:])}")
print("\nMass above 5 km (% of total)            | above 10 km (% of total)")
print(f"{'hour':>4s} " + "".join(f"{r:>8s}" for r in RUNS) + "  |" + "".join(f"{r:>8s}" for r in RUNS))
for t in range(nt):
    print(f"{t + 1:4d} " + "".join(f"{share(r, 5000)[t]:8.3f}" for r in RUNS) + "  |"
          + "".join(f"{share(r, 10000)[t]:8.3f}" for r in RUNS))
print("\nVertical profile, relative L1 difference to ref (0 = identical)")
print(f"{'hour':>4s} {'repeat':>9s} {'emulator':>9s} {'no conv':>9s}   share of convection signal captured")
for t in range(nt):
    rep, emu, non = l1("ref2")[t], l1("emu")[t], l1("noconv")[t]
    cap = 100 * (non - emu) / max(non - rep, 1e-12) if non > rep else float("nan")
    print(f"{t + 1:4d} {rep:9.4f} {emu:9.4f} {non:9.4f}   {cap:6.0f} %")
last = nt - 1
print("\nFinal vertical profile (share of mass per height layer, %):")
print(f"{'layer top (m)':>13s} " + "".join(f"{r:>8s}" for r in RUNS))
for k, h in enumerate(H):
    print(f"{h:13.0f} " + "".join(f"{100 * prof[r][last, k] / tot[r][last]:8.3f}" for r in RUNS))
