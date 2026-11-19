subroutine lecmuser01(iin, iout, uparam, maxuparam, nuparam, &
                      nuvar, ifunc, maxfunc, nfunc, stifint, userbuf)
  use law_user
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  integer, intent(in) :: iin, iout, maxuparam, maxfunc
  integer, intent(out) :: nuparam, nuvar, nfunc
  integer, intent(inout) :: ifunc(maxfunc)
  double precision, intent(out) :: uparam(maxuparam), stifint
  type(ulawbuf), intent(inout) :: userbuf
  integer :: unit, ios, iform
  character(len=512) :: mode, path, header, tag, model_hash
  double precision :: model_id1, model_id2
  double precision :: nu, sigcut, bulk, declared_gref, gref, w1, w2
  double precision :: i1min, i1max, i2min, i2max, rmse
  if (maxuparam < 80) then
    write(iout,*) 'SymPy USER01 needs at least 80 UPARAM entries'
    flush(iout)
    error stop 'Generated SymPy USER01: invalid input or model mismatch'
    return
  end if
  read(iin,'(A)',iostat=ios) mode
  if (ios /= 0 .or. trim(adjustl(mode)) /= 'PACKAGE') then
    write(iout,*) 'Generated SymPy USER01 requires PACKAGE mode'
    flush(iout)
    error stop 'Generated SymPy USER01: invalid input or model mismatch'
    return
  end if
  read(iin,'(A)') path
  read(iin,*) nu, sigcut
  read(iin,*) iform
  open(newunit=unit, file=trim(adjustl(path)), status='old', action='read', iostat=ios)
  if (ios /= 0) then
    write(iout,*) 'Cannot open generated SymPy metadata package'
    flush(iout)
    error stop 'Generated SymPy USER01: invalid input or model mismatch'
    return
  end if
  read(unit,'(A)') header
  read(unit,'(A)') tag
  read(unit,'(A)') model_hash
  if (trim(header) /= 'SR_SYMPY_MATERIAL_V1' .or. trim(tag) /= 'INVARIANT_GENERATED_SYMPY_V1' .or. &
      ( &
      trim(model_hash) /= '52c5cc1da14e6b3240cd6332acd1692f08117175157387c68daf16fd553db309' .and. &
      trim(model_hash) /= 'f5dbfaaacb8bbf4ab8f26faf0cf202792a802d18238e9425fcb5a14a39c05941')) then
    write(iout,*) 'Generated model/package mismatch: regenerate and rebuild together'
    flush(iout)
    error stop 'Generated SymPy USER01: invalid input or model mismatch'
    return
  end if
  read(unit,*) bulk
  read(unit,*) declared_gref
  read(unit,*) i1min, i1max
  read(unit,*) i2min, i2max
  read(unit,*) rmse
  close(unit)
  select case (trim(model_hash))
  case ('52c5cc1da14e6b3240cd6332acd1692f08117175157387c68daf16fd553db309')
    call sr_starter_gradient_1(3.0d0, 3.0d0, w1, w2)
    model_id1 = 1388694557.0d0
    model_id2 = 2706271026.0d0
  case ('f5dbfaaacb8bbf4ab8f26faf0cf202792a802d18238e9425fcb5a14a39c05941')
    call sr_starter_gradient_2(3.0d0, 3.0d0, w1, w2)
    model_id1 = 4124834474.0d0
    model_id2 = 3414933322.0d0
  case default
    error stop 'Unknown generated material'
  end select
  gref = 2.0d0*(w1+w2)
  if (.not. ieee_is_finite(gref) .or. .not. ieee_is_finite(declared_gref) .or. &
      gref <= 0.0d0 .or. abs(gref-declared_gref) > 1.0d-12*max(1.0d0,abs(gref))) then
    write(iout,*) 'Invalid generated initial modulus or metadata mismatch'
    flush(iout)
    error stop 'Generated SymPy USER01: invalid input or model mismatch'
    return
  end if
  if (.not. ieee_is_finite(bulk) .or. bulk <= 0.0d0 .or. .not. ieee_is_finite(nu) .or. &
      nu < 0.0d0 .or. nu >= 0.5d0 .or. (iform /= 1 .and. iform /= 2)) then
    write(iout,*) 'Require positive bulk modulus, 0 <= nu < 0.5 and IFORM 1 or 2'
    flush(iout)
    error stop 'Generated SymPy USER01: invalid input or model mismatch'
    return
  end if
  if (sigcut <= 0.0d0) sigcut=1.0d20
  uparam(:)=0.0d0
  uparam(1)=3.0d0
  uparam(2)=1.0d0
  uparam(6)=bulk
  uparam(7)=sigcut
  uparam(8)=dble(iform)
  uparam(9)=gref
  uparam(10)=nu
  uparam(11)=i1min
  uparam(12)=i1max
  uparam(13)=i2min
  uparam(14)=i2max
  uparam(15)=rmse
  uparam(78)=model_id1
  uparam(79)=model_id2
  nuparam=80
  nuvar=3
  nfunc=0
  if (maxfunc > 0) ifunc(1)=0
  stifint=bulk+4.0d0*gref/3.0d0
  write(iout,*) 'USER01: generated SymPy invariant energy'
  write(iout,*) 'Model SHA256: ', trim(model_hash)
  write(iout,*) 'Initial shear modulus:',gref
  write(iout,*) 'Bulk modulus:',bulk
end subroutine lecmuser01

subroutine sr_starter_gradient_1(i1, i2, w1, w2)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w1, w2
  w1 = 0.0024639455918414424d0*i1**2 + 7.485819903635214d0
  w2 = 0
end subroutine sr_starter_gradient_1

subroutine sr_starter_gradient_2(i1, i2, w1, w2)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w1, w2
  w1 = 0.008549912056111611d0*i1**2 + 25.97585841826074d0
  w2 = 0
end subroutine sr_starter_gradient_2
