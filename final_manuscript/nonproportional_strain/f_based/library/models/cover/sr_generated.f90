pure subroutine sr_energy(i1, i2, w)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w
  w = 0.002849970685370537d0*i1**3 + 25.97585841826074d0*i1 - &
        78.004524463287224d0
end subroutine sr_energy

pure subroutine sr_gradient(i1, i2, w1, w2)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w1, w2
  w1 = 0.008549912056111611d0*i1**2 + 25.97585841826074d0
  w2 = 0
end subroutine sr_gradient
