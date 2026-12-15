#!/usr/bin/env python3
"""Second fix for FLEXPART's verttransform_gfs (verttransform_mod.f90).

GFS data are on pressure levels. In each column the level heights uvwzlev are
computed only from the first level above ground (llev) upward; levels 1..llev-1
(below the surface, e.g. 1000 hPa under mountains) are never set and keep
garbage memory. The terrain-slope correction for w then reads those levels in
NEIGHBOURING columns -> garbage (1.5e38 seen) -> NaN winds -> NaN particles.

Fix: fill the below-ground levels by hypsometric extrapolation downward from
the surface, using the virtual temperature of the lowest valid level:
    z(k) = z(k+1) - (R_air/g) * Tv * ln(p(k)/p(k+1))   (negative = below ground)

Usage: python3 patch_gfs_underground.py verttransform_mod.f90   (backup: .orig2)
"""
import re, shutil, sys

path = sys.argv[1]
src = open(path).read()
if "fix: fill below-ground levels" in src:
    sys.exit("Already patched - nothing to do.")
lines = src.split("\n")
start = next(i for i, l in enumerate(lines) if re.match(r"\s*subroutine verttransform_gfs\b", l))
end = next(i for i, l in enumerate(lines) if re.match(r"\s*end subroutine verttransform_gfs\b", l))
anchor = next((i for i in range(start, end)
               if re.match(r"\s*rhoh\(llev\)\s*=\s*pold/\(r_air\*tvold\)", lines[i])), None)
if anchor is None:
    sys.exit("Anchor 'rhoh(llev)=pold/(r_air*tvold)' not found in verttransform_gfs - not patched.")
if not re.match(r"\s*uvwzlev\(ix,jy,llev\)\s*=\s*0\.", lines[anchor - 1]):
    sys.exit("Unexpected code before the anchor - not patched.")

ind = re.match(r"(\s*)", lines[anchor]).group(1)
new = [
    f"{ind}! fix: fill below-ground levels 1..llev-1 (never set before; neighbours read them)",
    f"{ind}do kz=llev-1,1,-1",
    f"{ind}  uvwzlev(ix,jy,kz)=uvwzlev(ix,jy,kz+1)-(r_air/ga)*log(akz(kz)/akz(kz+1))* &",
    f"{ind}       tth(ix,jy,llev,n)*(1.+0.608*qvh(ix,jy,llev,n))",
    f"{ind}end do",
]
shutil.copy(path, path + ".orig2")
lines[anchor + 1:anchor + 1] = new
open(path, "w").write("\n".join(lines))
print(f"Patched verttransform_gfs: below-ground fill inserted after line {anchor + 1}")
