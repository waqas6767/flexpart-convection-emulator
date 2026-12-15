#!/usr/bin/env python3
"""Phase 2, step D2: let FLEXPART compute convection with the ML emulator (FTorch).

Adds to conv_mod.f90 (all inside #ifdef USE_FTORCH, so a normal build is unchanged):
  * module conv_emulator_mod: loads the TorchScript model once and runs it on one column;
  * subroutine convemu_calcmatrix: the emulator version of calcmatrix's convect step: sets
    lconv, cbmf, nconvtop, fmassfrac (= frac * dpr/ga) and sub (net upward mass flux through
    each interface, which is what FLEXPART's convect computes; verified to 1e-7);
  * a switch in calcmatrix: if FLEXPART_CONVEMU=<model.pt> is set, the emulator replaces convect.
Usage: python3 patch_convemu.py conv_mod.f90     (backup: conv_mod.f90.orig_emu)
"""
import re, shutil, sys

path = sys.argv[1]
src = open(path).read()
if "conv_emulator_mod" in src:
    sys.exit("Already patched - nothing to do.")
lines = src.split("\n")

EMU_MODULE = r"""#ifdef USE_FTORCH
module conv_emulator_mod
  !*****************************************************************************
  ! Phase 2 (ML emulator): FLEXPART's convection scheme emulated by a neural   *
  ! network (TorchScript), called through FTorch. Active only if the           *
  ! environment variable FLEXPART_CONVEMU holds the path of the model file.    *
  ! Model inputs (one column): T (K), q (kg/kg), p (Pa) on the convection      *
  ! levels, surface pressure (Pa), old cloud-base mass flux. Outputs:          *
  ! convection probability, cloud-top level (0-based), redistribution matrix   *
  ! as fractions (rows sum to 1, identity without convection), new cbmf.       *
  !*****************************************************************************
  use, intrinsic :: iso_fortran_env, only : sp => real32, int64
  use ftorch, only : torch_model, torch_tensor, torch_kCPU, torch_model_load, &
                     torch_model_forward, torch_tensor_from_array, torch_delete
  implicit none
  private
  public :: convemu_active, convemu_column
  logical, save :: checked = .false., active = .false.
  type(torch_model), save :: model
contains
  logical function convemu_active()
    character(len=1024) :: path
    integer :: st
!$omp critical (convemu_init)
    if (.not. checked) then
      path = ' '
      call get_environment_variable('FLEXPART_CONVEMU', path, status=st)
      if (st .eq. 0 .and. len_trim(path) .gt. 0) then
        call torch_model_load(model, trim(path), torch_kCPU)
        active = .true.
        write(*,*) 'CONVEMU: convection computed by the emulator ', trim(path)
      endif
      checked = .true.
    endif
    convemu_active = active
!$omp end critical (convemu_init)
  end function convemu_active

  subroutine convemu_column(n, t, q, p, ps, cbold, prob, top, frac, cbnew)
    integer, intent(in) :: n
    real, intent(in) :: t(n), q(n), p(n), ps, cbold
    real, intent(out) :: prob, frac(n,n), cbnew
    integer, intent(out) :: top
    real(sp), target :: ti(1,n), qi(1,n), pi(1,n), psi(1), cbi(1), po(1), mo(1,n,n), cbo(1)
    integer(int64), target :: tpo(1)
    type(torch_tensor) :: inp(5), out(4)
    ti(1,:) = t; qi(1,:) = q; pi(1,:) = p; psi(1) = ps; cbi(1) = cbold
    call torch_tensor_from_array(inp(1), ti, torch_kCPU)
    call torch_tensor_from_array(inp(2), qi, torch_kCPU)
    call torch_tensor_from_array(inp(3), pi, torch_kCPU)
    call torch_tensor_from_array(inp(4), psi, torch_kCPU)
    call torch_tensor_from_array(inp(5), cbi, torch_kCPU)
    call torch_tensor_from_array(out(1), po, torch_kCPU)
    call torch_tensor_from_array(out(2), tpo, torch_kCPU)
    call torch_tensor_from_array(out(3), mo, torch_kCPU)
    call torch_tensor_from_array(out(4), cbo, torch_kCPU)
    call torch_model_forward(model, inp, out)
    prob = po(1); top = int(tpo(1)); frac = mo(1,:,:); cbnew = cbo(1)
    call torch_delete(inp)
    call torch_delete(out)
  end subroutine convemu_column
end module conv_emulator_mod
#endif
"""

EMU_SUB = r"""
#ifdef USE_FTORCH
subroutine convemu_calcmatrix(lconv, delt, cbmf, ithread)
  !*****************************************************************************
  ! Phase 2: emulator version of the convect step of calcmatrix. Uses the     *
  ! column calcmatrix has prepared (tconv, qconv, pconv, psconv, dpr) and sets  *
  ! what redist needs: lconv, cbmf, nconvtop, fmassfrac and sub.               *
  !*****************************************************************************
  use par_mod
  use com_mod
  use conv_emulator_mod
  implicit none
  logical, intent(out) :: lconv
  real, intent(in) :: delt
  real, intent(inout) :: cbmf
  integer, intent(in) :: ithread
  integer :: n, k, top, nt
  real :: prob, cbnew, offd, rlevmass
  real :: frac(nconvlev,nconvlev), fm(nconvlev,nconvlev)

  n = nconvlev
  lconv = .false.
  call convemu_column(n, tconv(1:n,ithread), qconv(1:n,ithread), pconv(1:n,ithread), &
       psconv, cbmf, prob, top, frac, cbnew)
  offd = sum(frac)
  do k = 1, n
    offd = offd - frac(k,k)
  end do
  if (offd .le. 1.e-12) return          ! gate off: no convection, cbmf unchanged

  nt = min(top + 1, n - 1)              ! cloud top as a Fortran level (model counts from 0)
  nconvtop = nt
  lconv = .true.
  cbmf = cbnew
  do k = 1, nt                          ! fractions -> air mass per unit area, as calcmatrix does
    rlevmass = dpr(k,ithread)/ga
    fmassfrac(k,1:nt,ithread) = frac(k,1:nt) * rlevmass
    fmassfrac(k,k,ithread) = fmassfrac(k,k,ithread) + rlevmass - sum(fmassfrac(k,1:nt,ithread))
  end do
  ! compensating subsidence: net upward mass flux through the interface below each level
  fm(1:nt,1:nt) = fmassfrac(1:nt,1:nt,ithread) / delt
  do k = 1, nt
    fm(k,k) = 0.
  end do
  sub(:,ithread) = 0.
  do k = 2, nt
    sub(k,ithread) = sum(fm(1:k-1,k:nt)) - sum(fm(k:nt,1:k-1))
  end do
end subroutine convemu_calcmatrix
#endif
"""

# 1. emulator module before 'module conv_mod'
i_mod = next(i for i, l in enumerate(lines) if re.match(r"\s*module\s+conv_mod\b", l, re.I))
lines[i_mod:i_mod] = EMU_MODULE.rstrip("\n").split("\n")
# 2. switch in calcmatrix, before 'call convect('
s = next(i for i, l in enumerate(lines) if re.match(r"\s*subroutine\s+calcmatrix\b", l, re.I))
e = next(i for i in range(s, len(lines)) if re.match(r"\s*end\s+subroutine\s+calcmatrix\b", lines[i], re.I))
c = [i for i in range(s, e) if re.match(r"\s*call\s+convect\s*\(", lines[i], re.I)]
if len(c) != 1:
    sys.exit("calcmatrix: 'call convect(' not found exactly once - not patched")
lines[c[0]:c[0]] = ["#ifdef USE_FTORCH",
                    "  ! Phase 2: the emulator replaces convect if FLEXPART_CONVEMU is set",
                    "  if (convemu_active()) then",
                    "    call convemu_calcmatrix(lconv, delt, cbmf, ithread)",
                    "    return",
                    "  endif",
                    "#endif"]
u = next(i for i in range(s, c[0]) if re.match(r"\s*use\s+qvsat_mod\b", lines[i], re.I))
lines[u + 1:u + 1] = ["#ifdef USE_FTORCH", "  use conv_emulator_mod, only : convemu_active", "#endif"]
# 3. convemu_calcmatrix after calcmatrix
e = next(i for i in range(s, len(lines)) if re.match(r"\s*end\s+subroutine\s+calcmatrix\b", lines[i], re.I))
lines[e + 1:e + 1] = EMU_SUB.rstrip("\n").split("\n")

shutil.copy(path, path + ".orig_emu")
open(path, "w").write("\n".join(lines))
print("Patched", path, "(backup:", path + ".orig_emu)")
