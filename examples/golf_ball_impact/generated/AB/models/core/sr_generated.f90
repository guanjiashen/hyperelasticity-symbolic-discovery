pure subroutine sr_energy(i1, i2, w)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w
  w = 2.772348142486033d-8*i1**5 + 2.4421636154004487d-6*i1**4 + &
        0.00023564736639828892d0*i1**3 + 0.02811701530888675d0*i1**2 + &
        7.029253827221687d0*i1 - 21.347381650396629d0
end subroutine sr_energy

pure subroutine sr_gradient(i1, i2, w1, w2)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w1, w2
  w1 = 1.3861740712430165d-7*i1**4 + 9.7686544616017948d-6*i1**3 + &
        0.00070694209919486676d0*i1**2 + 0.0562340306177735d0*i1 + &
        7.029253827221687d0
  w2 = 0
end subroutine sr_gradient
