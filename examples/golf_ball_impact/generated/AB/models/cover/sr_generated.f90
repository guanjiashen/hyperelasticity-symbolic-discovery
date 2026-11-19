pure subroutine sr_energy(i1, i2, w)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w
  w = 9.620071516865416d-8*i1**5 + 8.474328413520053d-6*i1**4 + &
        0.0008176983556905313d0*i1**3 + 0.09756628107671114d0*i1**2 + &
        24.391570269177784d0*i1 - 74.075594990202678d0
end subroutine sr_energy

pure subroutine sr_gradient(i1, i2, w1, w2)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w1, w2
  w1 = 4.810035758432708d-7*i1**4 + 3.3897313654080212d-5*i1**3 + &
        0.0024530950670715939d0*i1**2 + 0.19513256215342228d0*i1 + &
        24.391570269177784d0
  w2 = 0
end subroutine sr_gradient
