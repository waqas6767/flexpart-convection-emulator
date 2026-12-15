#!/usr/bin/env python3
"""Prepare input columns for the Fortran FTorch test and compare its output with Python.

  python3 emulator_fortran_test.py prepare <model.pt> <case.npz>   -> test_input.txt, reference.npz
  python3 emulator_fortran_test.py compare                        -> compares fortran_output.txt
"""
import sys
import warnings
import numpy as np
import torch
warnings.filterwarnings("ignore", category=FutureWarning)

def prepare(model_file, npz_file, n_conv=5, n_quiet=3):
    d = np.load(npz_file)
    acc = d["accepted"] == 1
    idx = np.concatenate([np.where(acc)[0][:n_conv], np.where(~acc)[0][:n_quiet]])
    T, q, p = d["T"][idx], d["q"][idx], d["p"][idx]
    ps, cb = d["ps"][idx], d["cbmf_old"][idx]
    nb, nlev = T.shape
    with open("test_input.txt", "w") as f:
        f.write(f"{nb} {nlev}\n")
        for b in range(nb):
            for arr in (T[b], q[b], p[b]):
                f.write(" ".join(f"{v:.9e}" for v in arr) + "\n")
            f.write(f"{ps[b]:.9e} {cb[b]:.9e}\n")
    # reference: same float32 values as Fortran reads them back
    ref_in = [torch.tensor(a, dtype=torch.float32) for a in (T, q, p, ps, cb)]
    model = torch.jit.load(model_file)
    with torch.no_grad():
        prob, top, M, cbn = model(*ref_in)
    np.savez("reference.npz", prob=prob.numpy(), top=top.numpy(), M=M.numpy(), cb=cbn.numpy(),
             conv=acc[idx], M_flexpart=d["frac"][idx])
    print(f"Wrote test_input.txt ({nb} columns x {nlev} levels: {acc[idx].sum()} convective, "
          f"{(~acc[idx]).sum()} quiet in FLEXPART) and reference.npz (PyTorch {torch.__version__})")

def compare():
    r = np.load("reference.npz")
    with open("fortran_output.txt") as f:
        nb, nlev = map(int, f.readline().split())
        prob, top, cb, M = np.zeros(nb), np.zeros(nb, int), np.zeros(nb), np.zeros((nb, nlev, nlev))
        for b in range(nb):
            a = f.readline().split(); prob[b], top[b], cb[b] = float(a[0]), int(a[1]), float(a[2])
            for k in range(nlev):
                M[b, k] = [float(v) for v in f.readline().split()]
    print("max |Fortran - Python|:")
    print(f"  P(convection) {np.abs(prob - r['prob']).max():.2e}   cloud top {np.abs(top - r['top']).max()}   "
          f"cbmf_new {np.abs(cb - r['cb']).max():.2e}   matrix {np.abs(M - r['M']).max():.2e}")
    ok = (np.abs(prob - r["prob"]).max() < 1e-5 and (top == r["top"]).all() and
          np.abs(M - r["M"]).max() < 1e-5 and np.abs(cb - r["cb"]).max() < 1e-8)
    print("Rows sum to 1:", bool(np.allclose(M.sum(axis=2), 1, atol=1e-5)))
    print("RESULT:", "Fortran and Python agree" if ok else "MISMATCH - check the output above")

if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2], sys.argv[3])
    else:
        compare()
