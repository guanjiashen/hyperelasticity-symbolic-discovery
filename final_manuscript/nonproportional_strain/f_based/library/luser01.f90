subroutine luser01(nel, nuparam, nuvar, nfunc, ifunc, npf, &
                   tf, time, timestep, uparam, rho, volume, &
                   eint, ngl, soundsp, viscmax, uvar, off, &
                   sigy, pla, userbuf)
  use law_userso
  implicit none

  integer, intent(in) :: nel, nuparam, nuvar, nfunc
  integer, intent(in) :: ifunc(*), npf(*), ngl(nel)
  double precision, intent(in) :: tf(*), time, timestep
  double precision, intent(in) :: uparam(nuparam), rho(nel)
  double precision, intent(in) :: volume(nel), eint(nel)
  double precision, intent(out) :: soundsp(nel), viscmax(nel)
  double precision, intent(inout) :: uvar(nel,nuvar), off(nel)
  double precision, intent(inout) :: sigy(nel), pla(nel)
  type(ulawintbuf), intent(inout) :: userbuf

  double precision, parameter :: zero = 0.0d0
  double precision, parameter :: one = 1.0d0
  double precision, parameter :: two = 2.0d0
  double precision, parameter :: half = 0.5d0
  double precision, parameter :: third = 1.0d0 / 3.0d0
  double precision, parameter :: two_third = 2.0d0 / 3.0d0
  double precision, parameter :: em20 = 1.0d-20

  integer :: i, model_index, trace_unit
  double precision :: bulk_kappa, tensioncut, gref, iform_value
  double precision :: amat(3,3), eval(3), evec(3,3), stretch(3), l2(3)
  double precision :: sigpr(3), nominal(3)
  double precision :: jvol, rvd, i1bar, i2bar, w1, w2, pvol, trace_dev
  double precision :: f11, f12, f13, f21, f22, f23, f31, f32, f33, detf

  if (nuparam < 80) error stop 'Generated bundle: incompatible restart'
  if (nint(uparam(1)) /= 3) error stop 'Generated bundle: incompatible material type'
  model_index = 0
  if (uparam(78) == 1388694557.0d0 .and. uparam(79) == 2706271026.0d0) model_index = 1
  if (uparam(78) == 4124834474.0d0 .and. uparam(79) == 3414933322.0d0) model_index = 2
  if (model_index == 0) error stop 'Generated bundle: restart/model mismatch'
  bulk_kappa = uparam(6)
  tensioncut = uparam(7)
  iform_value = uparam(8)
  gref = max(uparam(9), em20)

  if (time == zero .and. nuvar > 0) uvar(1:nel,1:nuvar) = zero
  trace_unit = 987
  open(unit=trace_unit, file='user_eps_trace.txt', status='unknown', &
       position='append', action='write')

  do i = 1, nel
    ! Ismstr=10 supplies the total deformation gradient.
    f11 = userbuf%fpsxx(i)
    f12 = userbuf%fpsxy(i)
    f13 = userbuf%fpsxz(i)
    f21 = userbuf%fpsyx(i)
    f22 = userbuf%fpsyy(i)
    f23 = userbuf%fpsyz(i)
    f31 = userbuf%fpszx(i)
    f32 = userbuf%fpszy(i)
    f33 = userbuf%fpszz(i)
    detf = f11*(f22*f33 - f23*f32) - f12*(f21*f33 - f23*f31) + f13*(f21*f32 - f22*f31)
    amat(1,1) = f11*f11 + f12*f12 + f13*f13
    amat(2,2) = f21*f21 + f22*f22 + f23*f23
    amat(3,3) = f31*f31 + f32*f32 + f33*f33
    amat(1,2) = f11*f21 + f12*f22 + f13*f23
    amat(2,1) = amat(1,2)
    amat(2,3) = f21*f31 + f22*f32 + f23*f33
    amat(3,2) = amat(2,3)
    amat(1,3) = f11*f31 + f12*f32 + f13*f33
    amat(3,1) = amat(1,3)

    call law291_eigen_sym3(amat, eval, evec)
    stretch(1:3) = sqrt(max(eval(1:3), em20))
    jvol = detf

    sigpr(1:3) = zero
    if (jvol > em20) then
      rvd = exp(-third * log(jvol))
      l2(1:3) = (stretch(1:3) * rvd)**2
      i1bar = l2(1) + l2(2) + l2(3)
      i2bar = l2(1)*l2(2) + l2(2)*l2(3) + l2(3)*l2(1)

      select case (model_index)
      case (1)
        call sr_gradient_1(i1bar, i2bar, w1, w2)
      case (2)
        call sr_gradient_2(i1bar, i2bar, w1, w2)
      end select
      if (nint(iform_value) == 2) then
        pvol = bulk_kappa * (one - one / jvol)
      else
        pvol = bulk_kappa * (jvol - one)
      end if
      trace_dev = third * (i1bar*w1 + two*i2bar*w2)
      sigpr(1:3) = two * ((w1 + i1bar*w2)*l2(1:3) &
                   - w2*l2(1:3)**2 - trace_dev) / jvol + pvol

      nominal(1:3) = jvol * sigpr(1:3) / max(stretch(1:3), em20)
      if (off(i) == zero .or. maxval(nominal) > abs(tensioncut)) then
        sigpr(1:3) = zero
        off(i) = zero
      end if
    end if

    userbuf%signxx(i) = evec(1,1)**2*sigpr(1) + &
                         evec(1,2)**2*sigpr(2) + evec(1,3)**2*sigpr(3)
    userbuf%signyy(i) = evec(2,1)**2*sigpr(1) + &
                         evec(2,2)**2*sigpr(2) + evec(2,3)**2*sigpr(3)
    userbuf%signzz(i) = evec(3,1)**2*sigpr(1) + &
                         evec(3,2)**2*sigpr(2) + evec(3,3)**2*sigpr(3)
    userbuf%signxy(i) = evec(1,1)*evec(2,1)*sigpr(1) + &
                         evec(1,2)*evec(2,2)*sigpr(2) + &
                         evec(1,3)*evec(2,3)*sigpr(3)
    userbuf%signyz(i) = evec(2,1)*evec(3,1)*sigpr(1) + &
                         evec(2,2)*evec(3,2)*sigpr(2) + &
                         evec(2,3)*evec(3,3)*sigpr(3)
    userbuf%signzx(i) = evec(3,1)*evec(1,1)*sigpr(1) + &
                         evec(3,2)*evec(1,2)*sigpr(2) + &
                         evec(3,3)*evec(1,3)*sigpr(3)

    userbuf%sigvxx(i) = zero
    userbuf%sigvyy(i) = zero
    userbuf%sigvzz(i) = zero
    userbuf%sigvxy(i) = zero
    userbuf%sigvyz(i) = zero
    userbuf%sigvzx(i) = zero
    userbuf%dpla(i) = zero
    viscmax(i) = zero
    soundsp(i) = sqrt((bulk_kappa + two_third*gref) / max(rho(i), em20))

    if (nuvar >= 1) uvar(i,1) = maxval(sigpr)
    if (nuvar >= 2) uvar(i,2) = minval(sigpr)
    if (nuvar >= 3) uvar(i,3) = off(i)
    write(trace_unit,'(i4,1x,i3,30(1x,es24.16))') i, model_index, &
      time, timestep, &
      userbuf%epsxx(i), userbuf%epsyy(i), userbuf%epszz(i), &
      userbuf%epsxy(i), userbuf%epsyz(i), userbuf%epszx(i), &
      userbuf%fpsxx(i), userbuf%fpsyy(i), userbuf%fpszz(i), &
      userbuf%fpsxy(i), userbuf%fpsyz(i), userbuf%fpszx(i), &
      userbuf%fpsyx(i), userbuf%fpszy(i), userbuf%fpsxz(i), &
      userbuf%upsxx(i), userbuf%upsyy(i), userbuf%upszz(i), &
      userbuf%upsxy(i), userbuf%upsyz(i), userbuf%upsxz(i), &
      userbuf%signxx(i), userbuf%signyy(i), userbuf%signzz(i), &
      userbuf%signxy(i), userbuf%signyz(i), userbuf%signzx(i), jvol
  end do
  close(trace_unit)

end subroutine luser01


subroutine law291_eigen_sym3(ain, eval, evec)
  implicit none
  double precision, intent(in) :: ain(3,3)
  double precision, intent(out) :: eval(3), evec(3,3)
  double precision, parameter :: one = 1.0d0
  double precision, parameter :: zero = 0.0d0
  double precision :: a(3,3), scale, tol, app, aqq, apq
  double precision :: tau, t, c, s, akp, akq, vkp, vkq
  integer :: iter, p, q, k

  a = ain
  evec = zero
  evec(1,1) = one
  evec(2,2) = one
  evec(3,3) = one
  scale = max(one, maxval(abs(a)))
  tol = 1.0d-14 * scale

  do iter = 1, 50
    p = 1
    q = 2
    if (abs(a(1,3)) > abs(a(p,q))) then
      p = 1
      q = 3
    end if
    if (abs(a(2,3)) > abs(a(p,q))) then
      p = 2
      q = 3
    end if
    if (abs(a(p,q)) <= tol) exit

    app = a(p,p)
    aqq = a(q,q)
    apq = a(p,q)
    tau = (aqq - app) / (2.0d0 * apq)
    if (tau >= zero) then
      t = one / (tau + sqrt(one + tau*tau))
    else
      t = -one / (-tau + sqrt(one + tau*tau))
    end if
    c = one / sqrt(one + t*t)
    s = t * c

    do k = 1, 3
      if (k /= p .and. k /= q) then
        akp = a(k,p)
        akq = a(k,q)
        a(k,p) = c*akp - s*akq
        a(p,k) = a(k,p)
        a(k,q) = s*akp + c*akq
        a(q,k) = a(k,q)
      end if
    end do
    a(p,p) = c*c*app - 2.0d0*s*c*apq + s*s*aqq
    a(q,q) = s*s*app + 2.0d0*s*c*apq + c*c*aqq
    a(p,q) = zero
    a(q,p) = zero

    do k = 1, 3
      vkp = evec(k,p)
      vkq = evec(k,q)
      evec(k,p) = c*vkp - s*vkq
      evec(k,q) = s*vkp + c*vkq
    end do
  end do

  eval(1) = a(1,1)
  eval(2) = a(2,2)
  eval(3) = a(3,3)
end subroutine law291_eigen_sym3

subroutine sr_gradient_1(i1, i2, w1, w2)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w1, w2
  w1 = 0.0024639455918414424d0*i1**2 + 7.485819903635214d0
  w2 = 0
end subroutine sr_gradient_1

subroutine sr_gradient_2(i1, i2, w1, w2)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w1, w2
  w1 = 0.008549912056111611d0*i1**2 + 25.97585841826074d0
  w2 = 0
end subroutine sr_gradient_2
