#!/usr/bin/env python3
"""Phase 2: batched emulator calls in FLEXPART's convmix (mother domain).

Applies on top of patch_convemu.py. With FLEXPART_CONVEMU set, convmix no longer calls
the network once per grid column. For each block of up to 8192 columns it
  A) builds every column (same interpolation and same pressure set-up as calcmatrix),
  B) runs the emulator once on the whole block,
  C) goes back column by column: emulator result -> fmassfrac, sub, nconvtop, cbmf,
     then moves the particles with redist exactly as before.
FLEXPART's own scheme, the nested-grid path and the data dump are unchanged.

Usage: python3 patch_convemu_batch.py src/conv_mod.f90   (keeps src/conv_mod.f90.orig_batch)
"""
import sys, shutil

path = sys.argv[1]
s = open(path).read()
if 'convmix_emu_batched' in s:
    sys.exit('already patched')
shutil.copy(path, path + '.orig_batch')

def replace_once(old, new):
    global s
    n = s.count(old)
    if n != 1:
        sys.exit(f'expected 1 match, found {n}:\n{old[:200]}')
    s = s.replace(old, new)

# ---------------------------------------------------------------------------
# 1. emulator module: batched forward call
# ---------------------------------------------------------------------------
replace_once("  public :: convemu_active, convemu_column\n",
             "  public :: convemu_active, convemu_column, convemu_batch\n")

replace_once("""  end subroutine convemu_column
end module conv_emulator_mod""", """  end subroutine convemu_column

  subroutine convemu_batch(nb, n, t, q, p, ps, cbold, prob, top, frac, cbnew)
    ! One forward call for nb columns. Arrays may be larger than nb in the first dimension.
    integer, intent(in) :: nb, n
    real, intent(in) :: t(:,:), q(:,:), p(:,:), ps(:), cbold(:)
    real, intent(out) :: prob(:), frac(:,:,:), cbnew(:)
    integer, intent(out) :: top(:)
    real(sp), allocatable, target :: ti(:,:), qi(:,:), pi(:,:), psi(:), cbi(:), po(:), mo(:,:,:), cbo(:)
    integer(int64), allocatable, target :: tpo(:)
    type(torch_tensor) :: inp(5), out(4)
    allocate(ti(nb,n), qi(nb,n), pi(nb,n), psi(nb), cbi(nb), po(nb), mo(nb,n,n), cbo(nb), tpo(nb))
    ti = t(1:nb,1:n); qi = q(1:nb,1:n); pi = p(1:nb,1:n); psi = ps(1:nb); cbi = cbold(1:nb)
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
    prob(1:nb) = po; top(1:nb) = int(tpo); frac(1:nb,1:n,1:n) = mo; cbnew(1:nb) = cbo
    call torch_delete(inp)
    call torch_delete(out)
  end subroutine convemu_batch
end module conv_emulator_mod""")

# ---------------------------------------------------------------------------
# 2. convmix: use the batched path for the mother domain if the emulator is on
# ---------------------------------------------------------------------------
replace_once("""  integer :: alivepart
  real:: eps
  eps=nxmax/3.e5""", """  integer :: alivepart
  real:: eps
  logical :: emu_batched
  eps=nxmax/3.e5""")

replace_once("""    countconv=countconv+1
    kkcnt(countconv)=kk
  end do

!$OMP PARALLEL PRIVATE(kk,jy,ix,tmarray,j,kz,ktop,lconv,kpart,ipart,&""",
"""    countconv=countconv+1
    kkcnt(countconv)=kk
  end do

  ! Phase 2: with the emulator, all columns of the mother domain in one call (batched)
  emu_batched = .false.
#ifdef USE_FTORCH
  emu_batched = conv_emu_on()
  if (emu_batched) call convmix_emu_batched(itime, countconv, kkcnt, frst, igrid, ipoint, &
       delt, dt1, dt2, dtt, mind1, mind2)
#endif

  if (.not. emu_batched) then
!$OMP PARALLEL PRIVATE(kk,jy,ix,tmarray,j,kz,ktop,lconv,kpart,ipart,&""")

replace_once("""    endif   !(lconv .eqv. .true)
  end do
!$OMP END DO
!$OMP END PARALLEL

  deallocate(frst)""", """    endif   !(lconv .eqv. .true)
  end do
!$OMP END DO
!$OMP END PARALLEL
  endif   ! (.not. emu_batched)

  deallocate(frst)""")

# ---------------------------------------------------------------------------
# 3. emulator result -> what redist needs (shared by the single and the batched path)
# ---------------------------------------------------------------------------
replace_once("""  n = nconvlev
  lconv = .false.
  call convemu_column(n, tconv(1:n,ithread), qconv(1:n,ithread), pconv(1:n,ithread), &
       psconv, cbmf, prob, top, frac, cbnew)
  offd = sum(frac)""", """  n = nconvlev
  lconv = .false.
  call convemu_column(n, tconv(1:n,ithread), qconv(1:n,ithread), pconv(1:n,ithread), &
       psconv, cbmf, prob, top, frac, cbnew)
  call convemu_apply(lconv, delt, cbmf, ithread, top, frac, cbnew)
end subroutine convemu_calcmatrix

subroutine convemu_apply(lconv, delt, cbmf, ithread, top, frac, cbnew)
  !*****************************************************************************
  ! Phase 2: turns the emulator output of one column into what redist needs:  *
  ! lconv, cbmf, nconvtop, fmassfrac and sub. Expects the column set up as    *
  ! calcmatrix does (dpr, fmassfrac zeroed).                                   *
  !*****************************************************************************
  use par_mod
  use com_mod
  implicit none
  logical, intent(out) :: lconv
  real, intent(in) :: delt, cbnew
  real, intent(inout) :: cbmf
  integer, intent(in) :: ithread, top
  real, intent(in) :: frac(nconvlev,nconvlev)
  integer :: n, k, nt
  real :: offd, rlevmass
  real :: fm(nconvlev,nconvlev)

  n = nconvlev
  lconv = .false.
  offd = sum(frac)""")

replace_once("""  do k = 2, nt
    sub(k,ithread) = sum(fm(1:k-1,k:nt)) - sum(fm(k:nt,1:k-1))
  end do
end subroutine convemu_calcmatrix
#endif""", """  do k = 2, nt
    sub(k,ithread) = sum(fm(1:k-1,k:nt)) - sum(fm(k:nt,1:k-1))
  end do
end subroutine convemu_apply

logical function conv_emu_on()
  use conv_emulator_mod, only : convemu_active
  conv_emu_on = convemu_active()
end function conv_emu_on

subroutine conv_column_mother(ix, jy, ithread, mind1, mind2, dt1, dt2, dtt)
  ! Phase 2: the column set-up of convmix (mother domain) followed by the pressure
  ! set-up of calcmatrix, identical to the original code, for the batched path.
  use par_mod
  use com_mod
  use class_gribfile_mod
  use qvsat_mod
  implicit none
  integer, intent(in) :: ix, jy, ithread, mind1, mind2
  real, intent(in) :: dt1, dt2, dtt
  integer :: kz, k

  psconv=(ps(ix,jy,1,mind1)*dt2+ps(ix,jy,1,mind2)*dt1)*dtt
  tt2conv=(tt2(ix,jy,1,mind1)*dt2+tt2(ix,jy,1,mind2)*dt1)*dtt
  td2conv=(td2(ix,jy,1,mind1)*dt2+td2(ix,jy,1,mind2)*dt1)*dtt
  if (metdata_format.eq.GRIBFILE_CENTRE_ECMWF) then
    do kz=1,nuvz-1
      tconv(kz,ithread)=(tth(ix,jy,kz+1,mind1)*dt2+ &
           tth(ix,jy,kz+1,mind2)*dt1)*dtt
      qconv(kz,ithread)=(qvh(ix,jy,kz+1,mind1)*dt2+ &
           qvh(ix,jy,kz+1,mind2)*dt1)*dtt
    end do
  else
    do kz=1,nuvz-1
      pconv(kz,ithread)=(pplev(ix,jy,kz,mind1)*dt2+ &
          pplev(ix,jy,kz,mind2)*dt1)*dtt
      tconv(kz,ithread)=(tt(ix,jy,kz,mind1)*dt2+ &
          tt(ix,jy,kz,mind2)*dt1)*dtt
      qconv(kz,ithread)=(qv(ix,jy,kz,mind1)*dt2+ &
          qv(ix,jy,kz,mind2)*dt1)*dtt
    end do
  end if

  ! as in calcmatrix
  phconv(1,ithread) = psconv
  if (metdata_format.eq.GRIBFILE_CENTRE_ECMWF) then
    pconv(1:nuvz-1,ithread) = (akz(2:nuvz) + bkz(2:nuvz)*psconv)
    phconv(2:nuvz,ithread) = (akm(2:nuvz) + bkm(2:nuvz)*psconv)
  else
    phconv(2:nuvz,ithread) =  0.5*(pconv(2:nuvz,ithread)+pconv(1:nuvz-1,ithread))
  endif
  dpr(1:nuvz-1,ithread) = phconv(1:nuvz-1,ithread) - phconv(2:nuvz,ithread)
  do k = 1,nuvz-1
    qsconv(k,ithread) = f_qvsat( pconv(k,ithread), tconv(k,ithread) )
  end do
  fmassfrac(1:nuvz-1,1:nconvlev,ithread)=0.
  pconv_hpa(1:nconvlev+1,ithread)=pconv(1:nconvlev+1,ithread)/100.
  phconv_hpa(1:nconvlev+1,ithread)=phconv(1:nconvlev+1,ithread)/100.
end subroutine conv_column_mother

subroutine convmix_emu_batched(itime, countconv, kkcnt, frst, igrid, ipoint, &
     delt, dt1, dt2, dtt, mind1, mind2)
  !*****************************************************************************
  ! Phase 2: mother-domain part of convmix with one emulator call per block of *
  ! columns instead of one per column. Per column the result is the same as    *
  ! calcmatrix -> convemu_calcmatrix -> redist; the cloud-base mass flux is    *
  ! read from and written to the same thread slot as in the per-column loop.   *
  !*****************************************************************************
  use omp_lib
  use flux_mod
  use par_mod
  use com_mod
  use particle_mod
  use conv_emulator_mod, only : convemu_batch
  implicit none
  integer, intent(in) :: itime, countconv, mind1, mind2
  integer, intent(in) :: kkcnt(:), frst(:), igrid(:), ipoint(:)
  real, intent(in) :: delt, dt1, dt2, dtt
  integer, parameter :: nbmax = 8192
  real, allocatable :: bt(:,:), bq(:,:), bp(:,:), bps(:), bcb(:), bprob(:), bfrac(:,:,:), bcbn(:)
  integer, allocatable :: btop(:), bthr(:)
  integer :: n, i0, nb, ib, kk, ix, jy, ithread, ktop, kpart, ipart, ipconv
  integer :: nage, itage, inage
  real :: ztold, cbmf
  logical :: lconv, lcalcflux

  if (countconv .le. 0) return
  n = nconvlev
  allocate(bt(nbmax,n), bq(nbmax,n), bp(nbmax,n), bps(nbmax), bcb(nbmax), bprob(nbmax), &
       bfrac(nbmax,n,n), bcbn(nbmax), btop(nbmax), bthr(nbmax))

  do i0 = 1, countconv, nbmax
    nb = min(nbmax, countconv - i0 + 1)

    ! A) build all columns of this block
!$OMP PARALLEL PRIVATE(ib,kk,ix,jy,ithread)
#if (defined _OPENMP)
    ithread = OMP_GET_THREAD_NUM()+1
#else
    ithread = 1
#endif
!$OMP DO SCHEDULE(dynamic)
    do ib = 1, nb
      kk = kkcnt(i0+ib-1)
      ix = (igrid(frst(kk))-1)/ny
      jy = igrid(frst(kk)) - ix*ny - 1
      call conv_column_mother(ix, jy, ithread, mind1, mind2, dt1, dt2, dtt)
      bt(ib,1:n) = tconv(1:n,ithread)
      bq(ib,1:n) = qconv(1:n,ithread)
      bp(ib,1:n) = pconv(1:n,ithread)
      bps(ib) = psconv
      bcb(ib) = cbaseflux(ix,jy,ithread)
      bthr(ib) = ithread
    end do
!$OMP END DO
!$OMP END PARALLEL

    ! B) one emulator call for the whole block
    call convemu_batch(nb, n, bt, bq, bp, bps, bcb, bprob, btop, bfrac, bcbn)

    ! C) per column: emulator result -> matrix, then move the particles
!$OMP PARALLEL PRIVATE(ib,kk,ix,jy,ithread,lconv,cbmf,ktop,kpart,ipart,ztold,ipconv, &
!$OMP nage,itage,inage,lcalcflux)
#if (defined _OPENMP)
    ithread = OMP_GET_THREAD_NUM()+1
#else
    ithread = 1
#endif
!$OMP DO SCHEDULE(dynamic)
    do ib = 1, nb
      kk = kkcnt(i0+ib-1)
      ix = (igrid(frst(kk))-1)/ny
      jy = igrid(frst(kk)) - ix*ny - 1
      call conv_column_mother(ix, jy, ithread, mind1, mind2, dt1, dt2, dtt)
      cbmf = bcb(ib)
      call convemu_apply(lconv, delt, cbmf, ithread, btop(ib), bfrac(ib,1:n,1:n), bcbn(ib))
      cbaseflux(ix,jy,bthr(ib)) = cbmf

      if (lconv .eqv. .true.) then
        ktop = 0
        do kpart=frst(kk), frst(kk+1)-1
          ipart = ipoint(kpart)
          ztold=real(part(ipart)%z)
          call redist(itime,ipart,ktop,ipconv,ithread)
          if (iflux.eq.1) then
            lcalcflux=.true.
            if (lagespectra.eq.1) then
              nage=0
              itage=abs(itime-part(ipart)%tstart)
              do inage=1,nageclass
                if ((itage.lt.lage(inage)).and.(part(ipart)%alive)) exit
                nage=inage
              end do
              if (nage.eq.nageclass) lcalcflux=.false.
              nage=nage+1
            else
              nage=1
            endif
            if (lcalcflux) &
              call calcfluxes(itime,nage,ipart,real(part(ipart)%xlon), &
                 real(part(ipart)%ylat),ztold,ithread)
          endif
        enddo
      endif
    end do
!$OMP END DO
!$OMP END PARALLEL
  end do

  deallocate(bt, bq, bp, bps, bcb, bprob, bfrac, bcbn, btop, bthr)
end subroutine convmix_emu_batched
#endif""")

open(path, 'w').write(s)
print('patched', path)
