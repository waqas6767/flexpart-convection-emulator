#!/usr/bin/env python3
"""Step B: add a column dump to FLEXPART's calcmatrix (conv_mod.f90).

Usage:  python3 patch_convdump.py ~/phase2/flexpart/src/conv_mod.f90
Keeps a backup as conv_mod.f90.orig. The dump is OFF unless the environment
variable FLEXPART_CONVDUMP=1 is set, so the patched FLEXPART behaves exactly
like the original otherwise.
"""
import shutil, sys

path = sys.argv[1]
src = open(path).read()
if "dump_convcolumn" in src:
    sys.exit("Already patched - nothing to do.")

CALL_ANCHOR = ("  call convect(nconvlevmax, nconvlev, delt, iflag, &\n"
               "       precip, wd, tprime, qprime, cbmf, ithread)\n")
END_ANCHOR = "end subroutine calcmatrix\n"
for a in (CALL_ANCHOR, END_ANCHOR):
    if src.count(a) != 1:
        sys.exit(f"Anchor not found exactly once:\n{a}")

CALL_LINE = ("\n  ! Phase 2 (ML emulator): dump inputs and outputs of this column\n"
             "  call dump_convcolumn(delt, iflag, cbmfold, cbmf, ithread)\n")

DUMP_SUB = r"""
subroutine dump_convcolumn(delt, iflag, cbmfold, cbmf, ithread)
  !*****************************************************************************
  ! Phase 2 of the FLEXPART convection emulator: writes one record per call of *
  ! convect to convdump_tNNN.bin (one file per OpenMP thread, stream access).  *
  ! Active only if the environment variable FLEXPART_CONVDUMP=1.               *
  !                                                                            *
  ! Record (4-byte ints/reals, little endian):                                 *
  !   int  magic(=20261109), n(=nconvlev), nt, iflag, accepted                 *
  !   real delt, psconv[Pa], cbmfold, cbmf(new)                                *
  !   real pconv(1:n)[Pa], phconv(1:n+1)[Pa], tconv(1:n)[K], qconv(1:n)[kg/kg] *
  !   real frac(1:nt,1:nt) row by row, only if accepted=1 (nt=nconvtop, else 0)*
  ! frac(k,kk) = fraction of the air of level k moved to level kk (rows sum 1),*
  ! i.e. calcmatrix's fmassfrac divided by dpr(k)/ga.                          *
  !*****************************************************************************
  use par_mod
  use com_mod
  implicit none
  real, intent(in) :: delt, cbmfold, cbmf
  integer, intent(in) :: iflag, ithread
  integer, parameter :: maxthreads = 512
  integer, save :: dumpmode = -1
  integer, save :: units(maxthreads) = 0
  logical, save :: isopen(maxthreads) = .false.
  integer :: k, kk, accepted, n, nt
  character(len=64) :: fname
  character(len=16) :: envval
  real :: frac(nconvlevmax), rlevmass, summe

  if (dumpmode .lt. 0) then
!$omp critical (convdump_init)
    if (dumpmode .lt. 0) then
      envval = ' '
      call get_environment_variable('FLEXPART_CONVDUMP', envval)
      if (trim(envval) .eq. '1') then
        dumpmode = 1
        write(*,*) 'CONVDUMP: writing convection columns to convdump_t*.bin'
      else
        dumpmode = 0
      endif
    endif
!$omp end critical (convdump_init)
  endif
  if (dumpmode .eq. 0) return
  if (ithread .lt. 1 .or. ithread .gt. maxthreads) return

  if (.not. isopen(ithread)) then
    write(fname,'(a,i3.3,a)') 'convdump_t', ithread, '.bin'
    open(newunit=units(ithread), file=trim(fname), access='stream', &
         form='unformatted', status='replace', action='write')
    isopen(ithread) = .true.
  endif

  ! same acceptance test as calcmatrix
  accepted = 0
  if ((iflag .eq. 1 .or. iflag .eq. 4) .and. &
      .not. (cbmf .le. 0. .and. cbmfold .le. 0.)) accepted = 1
  n = nconvlev
  nt = 0
  if (accepted .eq. 1) nt = nconvtop

  write(units(ithread)) 20261109, n, nt, iflag, accepted
  write(units(ithread)) delt, psconv, cbmfold, cbmf
  write(units(ithread)) pconv(1:n,ithread), phconv(1:n+1,ithread), &
       tconv(1:n,ithread), qconv(1:n,ithread)
  do k = 1, nt
    rlevmass = dpr(k,ithread)/ga
    summe = 0.
    do kk = 1, nt
      frac(kk) = delt*fmass(k,kk,ithread)/rlevmass
      summe = summe + frac(kk)
    end do
    frac(k) = frac(k) + 1. - summe
    write(units(ithread)) frac(1:nt)
  end do
end subroutine dump_convcolumn
"""

shutil.copy(path, path + ".orig")
src = src.replace(CALL_ANCHOR, CALL_ANCHOR + CALL_LINE)
src = src.replace(END_ANCHOR, END_ANCHOR + DUMP_SUB)
open(path, "w").write(src)
print("Patched", path, "(backup:", path + ".orig)")
