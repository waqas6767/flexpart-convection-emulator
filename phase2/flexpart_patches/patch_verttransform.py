#!/usr/bin/env python3
"""Fix an uninitialised dz in FLEXPART's verttransform_gfs (verttransform_mod.f90).

In the branch 'if (klp.eq.nz+1)' (target height above the top input level) the
code sets dz1 and dz2=0 but never dz, then divides by dz. dz is left over from
an earlier column or uninitialised -> divide by zero / NaN -> NaN particles.
The intended value is dz = dz1 (+ dz2, which is 0).

Usage: python3 patch_verttransform.py verttransform_mod.f90   (backup: .orig)
"""
import re, shutil, sys

path = sys.argv[1]
lines = open(path).read().split("\n")
start = next(i for i, l in enumerate(lines) if re.match(r"\s*subroutine verttransform_gfs\b", l))
end = next(i for i, l in enumerate(lines) if re.match(r"\s*end subroutine verttransform_gfs\b", l))

patched, i = [], start
while i < end:
    if re.match(r"\s*if\s*\(\s*klp\s*\.eq\.\s*nz\s*\+\s*1\s*\)\s*then", lines[i], re.I):
        j = i + 1
        while not re.match(r"\s*endif\b|\s*end if\b", lines[j], re.I):
            j += 1
        block = lines[i:j]
        sets_dz1 = any(re.match(r"\s*dz1\s*=", l) for l in block)
        sets_dz = any(re.match(r"\s*dz\s*=", l) for l in block)
        if sets_dz1 and not sets_dz:
            indent = re.match(r"(\s*)", lines[j - 1]).group(1) or "          "
            lines.insert(j, indent + "dz=dz1+dz2 ! fix: dz was not set in this branch")
            patched.append(i + 1)
            end += 1
            j += 1
        i = j
    i += 1

if not patched:
    sys.exit("Nothing patched (already fixed, or the code differs from what was expected).")
shutil.copy(path, path + ".orig")
open(path, "w").write("\n".join(lines))
print(f"Patched {len(patched)} block(s) in verttransform_gfs, starting at line(s) {patched}")
