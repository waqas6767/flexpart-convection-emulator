#!/usr/bin/env python3
"""Is FLEXPART's compensating subsidence `sub` the net upward mass flux implied by the matrix?

Usage: python3 compare_sub.py <folder with convdump_t*.bin and convsub_t*.bin>
For each accepted column: fmass (kg m-2 s-1, off-diagonal) = frac * dpr/ga / delt, and across the
interface below level k:  net(k) = sum_{i<k, j>=k} fmass(i,j) - sum_{i>=k, j<k} fmass(i,j).
"""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from read_convdump import read_file

GA = 9.81
folder = sys.argv[1]
S, N = [], []
for fn in sorted(glob.glob(os.path.join(folder, "convdump_t*.bin"))):
    sfn = fn.replace("convdump_t", "convsub_t")
    recs = [r for r in read_file(fn) if r["accepted"] == 1 and r["nt"] > 0]
    raw = open(sfn, "rb").read(); pos = 0
    for r in recs:
        nt = int(np.frombuffer(raw, "<i4", 1, pos)[0]); pos += 4
        sub = np.frombuffer(raw, "<f4", nt + 1, pos).astype(float); pos += 4 * (nt + 1)
        assert nt == r["nt"], "convsub and convdump records out of step"
        dpr = (r["ph"][:nt] - r["ph"][1:nt + 1]).astype(float)
        fm = r["frac"].astype(float) * (dpr / GA)[:, None] / r["delt"]
        np.fill_diagonal(fm, 0.0)
        net = np.zeros(nt + 1)
        for k in range(1, nt):                      # 0-based k = interface below level k (Fortran k+1)
            net[k] = fm[:k, k:].sum() - fm[k:, :k].sum()
        S.append(sub[1:nt]); N.append(net[1:nt])
    assert pos == len(raw), f"{sfn}: leftover bytes"
S, N = np.concatenate(S), np.concatenate(N)
big = np.abs(S) > 0.05 * np.abs(S).max()
print(f"{len(S):,} interface values from accepted columns")
print(f"correlation sub vs matrix net flux: {np.corrcoef(S, N)[0, 1]:.6f}")
print(f"median ratio sub/net (where |sub| > 5 % of max): {np.median(S[big] / N[big]):.6f}")
print(f"max |sub - net| / max|sub|: {np.abs(S - N).max() / np.abs(S).max():.3e}")
