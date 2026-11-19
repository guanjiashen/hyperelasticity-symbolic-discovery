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

  integer :: i, model_index
  double precision :: bulk_kappa, tensioncut, gref, iform_value
  double precision :: amat(3,3), eval(3), evec(3,3), stretch(3), l2(3)
  double precision :: sigpr(3), nominal(3)
  double precision :: jvol, rvd, i1bar, i2bar, w1, w2, pvol, trace_dev

  if (nuparam < 80) error stop 'SymPy USER01: incompatible restart parameter count'
  if (nint(uparam(1)) /= 3 .or. uparam(78) /= 2847886767.0d0 .or. &
      uparam(79) /= 2083145951.0d0) error stop 'SymPy USER01: incompatible restart/model'
  bulk_kappa = uparam(6)
  tensioncut = uparam(7)
  iform_value = uparam(8)
  gref = max(uparam(9), em20)

  if (time == zero .and. nuvar > 0) uvar(1:nel,1:nuvar) = zero

  do i = 1, nel
    ! The supported solid formulation uses Ismstr=0: EPS is the total logarithmic strain tensor.
    ! Radioss stores tensor shear components in engineering convention.
    amat(1,1) = userbuf%epsxx(i)
    amat(2,2) = userbuf%epsyy(i)
    amat(3,3) = userbuf%epszz(i)
    amat(1,2) = half * userbuf%epsxy(i)
    amat(2,1) = amat(1,2)
    amat(2,3) = half * userbuf%epsyz(i)
    amat(3,2) = amat(2,3)
    amat(3,1) = half * userbuf%epszx(i)
    amat(1,3) = amat(3,1)

    call law291_eigen_sym3(amat, eval, evec)
    stretch(1:3) = exp(eval(1:3))
    jvol = stretch(1) * stretch(2) * stretch(3)

    sigpr(1:3) = zero
    if (jvol > em20) then
      rvd = exp(-third * log(jvol))
      l2(1:3) = (stretch(1:3) * rvd)**2
      i1bar = l2(1) + l2(2) + l2(3)
      i2bar = l2(1)*l2(2) + l2(2)*l2(3) + l2(3)*l2(1)

      call eval_cann_derivatives(i1bar, i2bar, w1, w2)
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
  end do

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


recursive subroutine eval_cann_derivatives(i1, i2, dwd_i1, dwd_i2)
  ! Parameters and scratch extents are generated; all evaluation uses the
  ! same arbitrary-depth/width nn_mlp_gradient routine below.
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: dwd_i1, dwd_i2
  integer, parameter :: nh = 2, mw = 4, nw = 24, nb = 8
  integer, parameter :: widths(0:2) = (/ &
      2, &
      4, &
      4 /)
  integer, parameter :: woffset(2) = (/ &
      1, &
      9 /)
  integer, parameter :: boffset(2) = (/ &
      1, &
      5 /)
  double precision, parameter :: weights(24) = (/ &
      1.79558908939361572d+00, &
      8.16461920738220215d-01, &
      -1.40167641639709473d+00, &
      2.51489567756652832d+00, &
      1.60645079612731934d+00, &
      -1.26410663127899170d+00, &
      1.05344641208648682d+00, &
      1.32504868507385254d+00, &
      -8.18717181682586670d-01, &
      -1.01166355609893799d+00, &
      -2.34270286560058594d+00, &
      1.44641566276550293d+00, &
      1.38992428779602051d+00, &
      -2.51237368583679199d+00, &
      -3.58429741859436035d+00, &
      4.17949169874191284d-01, &
      -1.22248625755310059d+00, &
      -4.57745432853698730d-01, &
      -1.86134487390518188d-01, &
      1.64945602416992188d+00, &
      4.30627316236495972d-02, &
      -3.36210429668426514d-01, &
      -1.64025813341140747d-01, &
      1.20130605995655060d-01 /)
  double precision, parameter :: biases(8) = (/ &
      -7.50978708267211914d-01, &
      -5.96746325492858887d-01, &
      1.11589860916137695d+00, &
      1.20234203338623047d+00, &
      -2.49357581138610840d+00, &
      -3.14000201225280762d+00, &
      5.77445089817047119d-01, &
      -2.91696190834045410d-01 /)
  double precision, parameter :: output_weights(4) = (/ &
      -1.11011169850826263d-01, &
      2.58293962478637695d+00, &
      8.67825150489807129d-01, &
      9.40596699714660645d-01 /)
  ! Recursive gives per-invocation, thread-local fixed-size scratch. No heap
  ! allocation per material point; no fixed upper limit in the evaluator.
  double precision :: activations(mw,0:nh-1), slopes(mw,nh), adjoints(mw,0:nh)
  call nn_mlp_gradient(nh, widths, mw, nw, nb, weights, biases, &
                       output_weights, woffset, boffset, i1, i2, &
                       activations, slopes, adjoints, dwd_i1, dwd_i2)
end subroutine eval_cann_derivatives

! Arbitrary-depth/width Softplus MLP gradient for two invariant inputs.
! All topology, parameters and scratch arrays are explicit arguments. No SAVE
! variables, allocation, Python, or differentiation framework in this routine.
recursive subroutine nn_mlp_gradient(nh, widths, mw, nw, nb, weights, biases, &
                                   output_weights, woffset, boffset, i1, i2, &
                                   activations, slopes, adjoints, dwd_i1, dwd_i2)
  use iso_c_binding, only: c_double
  implicit none
  integer, intent(in) :: nh, mw, nw, nb
  integer, intent(in) :: widths(0:nh), woffset(nh), boffset(nh)
  double precision, intent(in) :: weights(nw), biases(nb)
  double precision, intent(in) :: output_weights(widths(nh)), i1, i2
  double precision, intent(out) :: dwd_i1, dwd_i2
  double precision, intent(inout) :: activations(mw,0:nh-1)
  double precision, intent(inout) :: slopes(mw,nh), adjoints(mw,0:nh)
  integer :: layer, j, k, row, ni, no
  double precision :: z, ez, delta
  interface
    function nn_log1p(x) bind(c, name="log1p") result(value)
      import c_double
      real(c_double), value :: x
      real(c_double) :: value
    end function nn_log1p
  end interface

  activations(1,0) = i1
  activations(2,0) = i2
  do layer = 1, nh
    ni = widths(layer-1)
    no = widths(layer)
    do j = 1, no
      z = biases(boffset(layer)+j-1)
      row = woffset(layer)+(j-1)*ni-1
      do k = 1, ni
        z = z + weights(row+k)*activations(k,layer-1)
      end do
      ! Match PyTorch Softplus(beta=1, threshold=20), including its derivative.
      if (z > 20.0d0) then
        slopes(j,layer) = 1.0d0
        if (layer < nh) activations(j,layer) = z
      else
        ez = exp(z)
        slopes(j,layer) = ez/(1.0d0+ez)
        if (layer < nh) activations(j,layer) = nn_log1p(ez)
      end if
    end do
  end do

  ! Reverse chain rule; final hidden activations and output bias are unnecessary
  ! for the energy gradient. Work is restricted to active neuron ranges.
  adjoints(1:widths(nh),nh) = output_weights
  do layer = nh, 1, -1
    ni = widths(layer-1)
    no = widths(layer)
    adjoints(1:ni,layer-1) = 0.0d0
    do j = 1, no
      delta = adjoints(j,layer)*slopes(j,layer)
      row = woffset(layer)+(j-1)*ni-1
      do k = 1, ni
        adjoints(k,layer-1) = adjoints(k,layer-1)+delta*weights(row+k)
      end do
    end do
  end do
  dwd_i1 = adjoints(1,0)
  dwd_i2 = adjoints(2,0)
end subroutine nn_mlp_gradient
