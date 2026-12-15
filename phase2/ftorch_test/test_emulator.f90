! Phase 2 smoke test: call the convection emulator (TorchScript) from Fortran via FTorch.
! Reads columns from test_input.txt, runs the model, writes fortran_output.txt.
! Usage: ./test_emulator <model.pt> [input file] [output file]
program test_emulator
  use, intrinsic :: iso_fortran_env, only : sp => real32, int64
  use ftorch, only : torch_model, torch_tensor, torch_kCPU, torch_model_load, &
                     torch_model_forward, torch_tensor_from_array, torch_delete
  implicit none

  character(len=512) :: model_file, in_file, out_file
  integer :: nb, nlev, b, k, u
  real(sp), allocatable, target :: t(:,:), q(:,:), p(:,:), ps(:), cbold(:)
  real(sp), allocatable, target :: prob(:), mfrac(:,:,:), cbnew(:)
  integer(int64), allocatable, target :: top(:)
  type(torch_model) :: model
  type(torch_tensor) :: inputs(5), outputs(4)

  call get_command_argument(1, model_file)
  in_file = "test_input.txt"; out_file = "fortran_output.txt"
  if (command_argument_count() >= 2) call get_command_argument(2, in_file)
  if (command_argument_count() >= 3) call get_command_argument(3, out_file)

  open(newunit=u, file=trim(in_file), status="old", action="read")
  read(u, *) nb, nlev
  allocate(t(nb, nlev), q(nb, nlev), p(nb, nlev), ps(nb), cbold(nb))
  allocate(prob(nb), top(nb), mfrac(nb, nlev, nlev), cbnew(nb))
  do b = 1, nb
    read(u, *) t(b, :)
    read(u, *) q(b, :)
    read(u, *) p(b, :)
    read(u, *) ps(b), cbold(b)
  end do
  close(u)

  ! Fortran array (b, k) is seen by Torch as tensor[b-1, k-1]: shapes (B, NLEV) as the model expects
  call torch_tensor_from_array(inputs(1), t, torch_kCPU)
  call torch_tensor_from_array(inputs(2), q, torch_kCPU)
  call torch_tensor_from_array(inputs(3), p, torch_kCPU)
  call torch_tensor_from_array(inputs(4), ps, torch_kCPU)
  call torch_tensor_from_array(inputs(5), cbold, torch_kCPU)
  call torch_tensor_from_array(outputs(1), prob, torch_kCPU)
  call torch_tensor_from_array(outputs(2), top, torch_kCPU)
  call torch_tensor_from_array(outputs(3), mfrac, torch_kCPU)
  call torch_tensor_from_array(outputs(4), cbnew, torch_kCPU)

  call torch_model_load(model, trim(model_file), torch_kCPU)
  call torch_model_forward(model, inputs, outputs)

  open(newunit=u, file=trim(out_file), status="replace", action="write")
  write(u, *) nb, nlev
  do b = 1, nb
    write(u, '(es16.8, i6, es16.8)') prob(b), top(b), cbnew(b)
    do k = 1, nlev
      write(u, '(*(es16.8))') mfrac(b, k, :)
    end do
  end do
  close(u)
  write(*, '(a, i0, a)') "Fortran: ran the emulator on ", nb, " columns"
  do b = 1, nb
    write(*, '(a, i2, a, f6.3, a, i3, a, es11.4, a, f9.6)') "  column ", b, ": P(convection) = ", prob(b), &
         ", cloud top = ", top(b), ", cbmf_new = ", cbnew(b), ", min row sum = ", minval(sum(mfrac(b, :, :), dim=2))
  end do

  call torch_delete(model)
  call torch_delete(inputs)
  call torch_delete(outputs)
end program test_emulator
