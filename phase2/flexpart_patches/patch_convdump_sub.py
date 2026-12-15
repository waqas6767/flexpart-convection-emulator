#!/usr/bin/env python3
"""Add the compensating subsidence `sub` to the convection dump (separate files convsub_tNNN.bin).

For every accepted column (the ones that have a matrix in convdump_tNNN.bin) one record:
    int nt, real sub(1:nt+1)
written right after that column's convdump record, so the two files line up record by record.
Usage: python3 patch_convdump_sub.py conv_mod.f90   (backup: conv_mod.f90.orig_sub)
"""
import shutil, sys
path = sys.argv[1]
src = open(path).read()
if "convsub_t" in src:
    sys.exit("Already patched - nothing to do.")
A1 = "  logical, save :: isopen(maxthreads) = .false.\n"
A2 = "end subroutine dump_convcolumn\n"
for a in (A1, A2):
    if src.count(a) != 1:
        sys.exit(f"Anchor not found exactly once (is the convection dump patch applied?):\n{a}")
src = src.replace(A1, A1 + "  integer, save :: usub(maxthreads) = 0\n  logical, save :: subopen(maxthreads) = .false.\n")
src = src.replace(A2, """  ! compensating subsidence (needed by redist), separate file, one record per accepted column
  if (nt .gt. 0) then
    if (.not. subopen(ithread)) then
      write(fname,'(a,i3.3,a)') 'convsub_t', ithread, '.bin'
      open(newunit=usub(ithread), file=trim(fname), access='stream', &
           form='unformatted', status='replace', action='write')
      subopen(ithread) = .true.
    endif
    write(usub(ithread)) nt, sub(1:nt+1,ithread)
  endif
""" + A2)
shutil.copy(path, path + ".orig_sub")
open(path, "w").write(src)
print("Patched", path, "(backup:", path + ".orig_sub)")
