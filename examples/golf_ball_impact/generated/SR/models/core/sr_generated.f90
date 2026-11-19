pure subroutine sr_energy(i1, i2, w)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w
  w = 0.0008213151972804808d0*i1**3 + 7.485819903635214d0*i1 - &
        22.479635221232215d0
end subroutine sr_energy

pure subroutine sr_gradient(i1, i2, w1, w2)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w1, w2
  w1 = 0.0024639455918414424d0*i1**2 + 7.485819903635214d0
  w2 = 0
end subroutine sr_gradient
