pure subroutine sr_energy(i1, i2, w)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w
  w = 0.002588358d0*i1**3 - 0.020052730801374596d0*i1**2 - 0.0067918804d0* &
        i1*i2 + 0.20516601d0*i1 + 0.05261859035586748d0*i2 - &
        0.60163796625523108d0
end subroutine sr_energy

pure subroutine sr_gradient(i1, i2, w1, w2)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w1, w2
  w1 = 0.007765074d0*i1**2 - 0.040105461602749192d0*i1 - 0.0067918804d0*i2 &
        + 0.20516601d0
  w2 = 0.05261859035586748d0 - 0.0067918804d0*i1
end subroutine sr_gradient

pure subroutine sr_hessian(i1, i2, w11, w12, w22)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w11, w12, w22
  w11 = 0.015530148d0*i1 - 0.040105461602749192d0
  w12 = -0.0067918804d0
  w22 = 0
end subroutine sr_hessian
