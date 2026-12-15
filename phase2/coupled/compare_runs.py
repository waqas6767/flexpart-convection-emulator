#!/usr/bin/env python3
"""Compare the three FLEXPART runs (ref = FLEXPART convection, emu = emulator, noconv = none).
Usage: python3 compare_runs.py [tests folder]   (needs: pip install netCDF4)
"""
import glob, os, sys
import numpy as np
from netCDF4 import Dataset

T = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/phase2/flexpart/tests")
RUNS = ["ref", "ref2", "emu", "noconv"]   # ref2: identical repeat of ref (noise floor)

def first(pattern):
    f = sorted(x for x in glob.glob(pattern) if "_init" not in x)   # skip the release-time snapshot
    return f[-1] if f else None

def find_var(ds, names):
    for n in names:
        if n in ds.variables:
            return ds.variables[n]
    return None

# ---------- particles at the end of the run ----------
P = {}
for r in RUNS:
    f = first(os.path.join(T, f"out_{r}", "partoutput*.nc"))
    if f is None:
        print(f"{r}: no partoutput file"); continue
    ds = Dataset(f)
    if r == "ref":
        print("particle file variables:", ", ".join(ds.variables))
    z = find_var(ds, ["z", "height", "ztra", "ztra1"])
    lon, lat = find_var(ds, ["lon", "longitude", "xlon"]), find_var(ds, ["lat", "latitude", "ylat"])
    z = np.ma.filled(z[:], np.nan).astype(float)
    z = z[-1] if z.ndim == 2 else z            # last output time
    lo = np.ma.filled(lon[:], np.nan).astype(float); la = np.ma.filled(lat[:], np.nan).astype(float)
    lo = lo[-1] if lo.ndim == 2 else lo; la = la[-1] if la.ndim == 2 else la
    ok = np.isfinite(z) & (z > -1e5) & (z < 1e6)
    P[r] = {"z": z[ok], "lon": lo[ok], "lat": la[ok]}

def w1(a, b):
    """1-D Wasserstein distance between two samples (m)."""
    qs = np.linspace(0, 1, 2001)[1:-1]
    return float(np.mean(np.abs(np.quantile(a, qs) - np.quantile(b, qs))))

if len(P) == 4:
    print("\nParticles: " + ", ".join(f"{len(P[r]['z']):,} ({r})" for r in RUNS))
    edges = np.array([0, 1000, 2000, 3000, 5000, 7000, 9000, 11000, 13000, 15000, 17000, 1e9])
    print(f"{'height band (km)':18s}" + "".join(f"{r:>10s}" for r in RUNS))
    for a, b in zip(edges[:-1], edges[1:]):
        lab = f"{a / 1000:.0f}-{b / 1000:.0f}" if b < 1e8 else f">{a / 1000:.0f}"
        print(f"{lab:18s}" + "".join(f"{np.mean((P[r]['z'] >= a) & (P[r]['z'] < b)):10.1%}" for r in RUNS))
    for r in RUNS:
        print(f"mean height {r:7s}: {P[r]['z'].mean() / 1000:6.2f} km   median {np.median(P[r]['z']) / 1000:6.2f} km")
    d_emu, d_none = w1(P["emu"]["z"], P["ref"]["z"]), w1(P["noconv"]["z"], P["ref"]["z"])
    d_rep = w1(P["ref2"]["z"], P["ref"]["z"])
    print(f"\nVertical distance to FLEXPART (Wasserstein, m):  repeat {d_rep:7.1f}   emulator {d_emu:7.1f}   "
          f"no convection {d_none:7.1f}")
    print(f"=> the emulator removes {100 * (1 - d_emu / d_none):.0f} % of the error made by ignoring convection")

# ---------- gridded concentrations ----------
G = {}
for r in RUNS:
    f = first(os.path.join(T, f"out_{r}", "grid_conc*.nc"))
    if f is None:
        continue
    ds = Dataset(f)
    v = [n for n in ds.variables if n.startswith("spec") and ds.variables[n].ndim >= 4]
    if not v:
        continue
    c = np.ma.filled(ds.variables[v[0]][:], 0.0).astype(float)
    if r == "ref":
        print(f"\nconcentration variable {v[0]}, dims {ds.variables[v[0]].dimensions}, shape {c.shape}")
    G[r] = c
if len(G) == 4:
    dims = Dataset(first(os.path.join(T, "out_ref", "grid_conc*.nc"))).variables[
        [n for n in Dataset(first(os.path.join(T, "out_ref", "grid_conc*.nc"))).variables if n.startswith("spec")][0]].dimensions
    ih = [i for i, d in enumerate(dims) if "height" in d or d.startswith("z") or "level" in d]
    it = [i for i, d in enumerate(dims) if "time" in d]
    if ih and it:
        def profile(c):
            c = np.take(c, [-1], axis=it[0])                     # last output time
            other = tuple(i for i in range(c.ndim) if i != ih[0])
            return c.sum(axis=other)
        prof = {r: profile(G[r]) for r in RUNS}
        rel = lambda a, b: np.abs(a - b).sum() / max(np.abs(b).sum(), 1e-30)
        print("Vertical profile of mass (last output), relative L1 difference to FLEXPART:")
        print(f"  repeat {rel(prof['ref2'], prof['ref']):.3f}   emulator {rel(prof['emu'], prof['ref']):.3f}   "
              f"no convection {rel(prof['noconv'], prof['ref']):.3f}")
        c_last = {r: np.take(G[r], [-1], axis=it[0]).ravel() for r in RUNS}
        cc = lambda r: np.corrcoef(c_last[r], c_last["ref"])[0, 1]
        print(f"3-D pattern correlation with FLEXPART (last output):  repeat {cc('ref2'):.4f}   "
              f"emulator {cc('emu'):.4f}   no convection {cc('noconv'):.4f}")
        # horizontal pattern of the column total and of the mass above 5 km
        ilev = ih[0]
        def horiz(c, sl):
            c = np.take(np.take(c, [-1], axis=it[0]), sl, axis=ilev)
            return c.sum(axis=tuple(i for i in range(c.ndim) if i < c.ndim - 2)).ravel()
        Z = Dataset(first(os.path.join(T, "out_ref", "grid_conc*.nc")))
        zname = [d for d in dims if "height" in d][0]
        hts = np.array(Z.variables[zname][:]) if zname in Z.variables else np.arange(G["ref"].shape[ilev])
        up = np.where(hts > 5000)[0] if hts.max() > 100 else np.arange(len(hts) // 2, len(hts))
        for lab, sl in [("column total", np.arange(len(hts))), ("above 5 km", up)]:
            h = {r: horiz(G[r], sl) for r in RUNS}
            ccr = lambda r: np.corrcoef(h[r], h["ref"])[0, 1]
            print(f"horizontal pattern, {lab:12s}: repeat {ccr('ref2'):.4f}   emulator {ccr('emu'):.4f}   "
                  f"no convection {ccr('noconv'):.4f}   | mass vs FLEXPART: emulator {h['emu'].sum() / h['ref'].sum():.3f}"
                  f"   no convection {h['noconv'].sum() / max(h['ref'].sum(), 1e-30):.3f}")
