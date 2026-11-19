pure subroutine sr_energy(i1, i2, w)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w
  w = 0.01679225654297866d0*i1**2 - 1.1407400035997406d0*i1/i2**3 - &
        0.024381419597947873d0
end subroutine sr_energy

pure subroutine sr_gradient(i1, i2, w1, w2)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w1, w2
  double precision :: sr_inv0
  sr_inv0 = 1d0/i2
  w1 = 0.03358451308595732d0*i1 - 1.1407400035997406d0*sr_inv0**3
  w2 = 3.4222200107992218d0*i1*sr_inv0**4
end subroutine sr_gradient

pure subroutine sr_hessian(i1, i2, w11, w12, w22)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w11, w12, w22
  double precision :: sr_inv0
  sr_inv0 = 1d0/i2
  w11 = 0.03358451308595732d0
  w12 = 3.4222200107992218d0*sr_inv0**4
  w22 = -13.688880043196887d0*i1*sr_inv0**5
end subroutine sr_hessian
