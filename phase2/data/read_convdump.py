#!/usr/bin/env python3
"""Read FLEXPART convection dumps (convdump_t*.bin) and save them as one .npz.

Usage:  python3 read_convdump.py <folder with convdump_t*.bin> [out.npz]
"""
import glob, os, sys
import numpy as np

MAGIC = 20261109

def read_file(fn):
    raw = open(fn, "rb").read()
    pos, recs = 0, []
    while pos < len(raw):
        if len(raw) - pos < 36:
            print(f"  {os.path.basename(fn)}: truncated last record skipped"); break
        start = pos
        magic, n, nt, iflag, acc = np.frombuffer(raw, "<i4", 5, pos); pos += 20
        if start + 36 + 4 * (4 * n + 1) + 4 * nt * nt > len(raw):
            print(f"  {os.path.basename(fn)}: truncated last record skipped"); break
        if magic != MAGIC:
            raise ValueError(f"{fn}: bad record at byte {pos-20}")
        delt, ps, cbold, cbnew = np.frombuffer(raw, "<f4", 4, pos); pos += 16
        cols = np.frombuffer(raw, "<f4", 4 * n + 1, pos); pos += 4 * (4 * n + 1)
        frac = np.frombuffer(raw, "<f4", nt * nt, pos).reshape(nt, nt); pos += 4 * nt * nt
        recs.append(dict(n=int(n), nt=int(nt), iflag=int(iflag), accepted=int(acc),
                         delt=float(delt), ps=float(ps), cbmf_old=float(cbold), cbmf_new=float(cbnew),
                         p=cols[:n], ph=cols[n:2*n+1], T=cols[2*n+1:3*n+1], q=cols[3*n+1:4*n+1],
                         frac=frac))
    return recs

def main():
    folder = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(folder, "convdump.npz")
    recs = []
    for fn in sorted(glob.glob(os.path.join(folder, "convdump_t*.bin"))):
        r = read_file(fn); recs += r
        print(f"{os.path.basename(fn)}: {len(r)} columns")
    if not recs:
        sys.exit("No records found.")
    N, L = len(recs), max(r["n"] for r in recs)
    pad = lambda k, m: np.array([np.pad(r[k], (0, m - len(r[k])), constant_values=np.nan) for r in recs], "f4")
    frac = np.zeros((N, L, L), "f4")
    for i, r in enumerate(recs):
        frac[i] = np.eye(L, dtype="f4")
        frac[i, :r["nt"], :r["nt"]] = r["frac"] if r["nt"] else frac[i, :0, :0]
    d = dict(nlev=np.array([r["n"] for r in recs]), nconvtop=np.array([r["nt"] for r in recs]),
             iflag=np.array([r["iflag"] for r in recs]), accepted=np.array([r["accepted"] for r in recs]),
             delt=np.array([r["delt"] for r in recs], "f4"), ps=np.array([r["ps"] for r in recs], "f4"),
             cbmf_old=np.array([r["cbmf_old"] for r in recs], "f4"),
             cbmf_new=np.array([r["cbmf_new"] for r in recs], "f4"),
             p=pad("p", L), ph=pad("ph", L + 1), T=pad("T", L), q=pad("q", L), frac=frac)
    np.savez_compressed(out, **d)

    acc = d["accepted"] == 1
    print(f"\nColumns: {N}   levels per column: {sorted(set(d['nlev'].tolist()))}")
    ic = {int(k): int(v) for k, v in zip(*np.unique(d["iflag"], return_counts=True))}
    print(f"iflag counts: {ic}")
    print(f"Accepted (convection, matrix updated): {acc.sum()} ({100*acc.mean():.1f} %)")
    if acc.any():
        rs = frac[acc].sum(axis=2)
        print(f"Row sums: min {rs.min():.6f}  max {rs.max():.6f}  (should be 1)")
        top = d["nconvtop"][acc]
        ptop = np.array([d["p"][i, t - 1] for i, t in zip(np.where(acc)[0], top)]) / 100
        print(f"Cloud top level: median {np.median(top):.0f}, range {top.min()}-{top.max()}; "
              f"pressure median {np.median(ptop):.0f} hPa, min {ptop.min():.0f} hPa")
        print(f"New cbmf: median {np.median(d['cbmf_new'][acc]):.4g}, max {d['cbmf_new'][acc].max():.4g}")
    print(f"Surface pressure: {d['ps'].min()/100:.1f}-{d['ps'].max()/100:.1f} hPa")
    print(f"Saved {out}")

if __name__ == "__main__":
    main()
