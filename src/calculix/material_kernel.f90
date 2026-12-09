! Shared total-Lagrangian geometry and energy chain rule for all three models.
! E6=(E11,E22,E33,E12,E13,E23), with physical tensor shear components.
! S6 is second Piola-Kirchhoff stress. D6 contains actual fourth-order
! components (no engineering-shear factors): dS_i=sum_j D6(i,j)*m(j)*dE6_j,
! m=(1,1,1,2,2,2). Production evaluation is analytic and allocation-free.
module material_kernel
  use invariant_models, only: eval_invariants
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use iso_c_binding, only: c_int,c_double
  implicit none
  private
  public :: hyperelastic_pk2, pack_calculix, material_eval_c, invariant_eval_c
contains
pure recursive subroutine hyperelastic_pk2(model,e,kbulk,w,s,d,ierr,compute_tangent)
  integer, intent(in) :: model
  double precision, intent(in) :: e(6),kbulk
  double precision, intent(out) :: w,s(6),d(6,6)
  integer, intent(out) :: ierr
  logical, intent(in), optional :: compute_tangent
  logical :: tangent
  integer, parameter :: aa(6)=(/1,2,3,1,1,2/),bb(6)=(/1,2,3,2,3,3/)
  double precision, parameter :: mult(6)=(/1d0,1d0,1d0,2d0,2d0,2d0/)
  double precision, parameter :: p=-2d0/3d0,q=-4d0/3d0
  double precision :: c(3,3),v(3,3),detc,jac,logj,f1,f2,i1,i2,x,y
  double precision :: wi,g(2),h(2,2),tx(6),ty(6),gx(6),gy(6),vi(6),trb(6)
  double precision :: lij,lprod,hx,hy,h2,term
  integer :: i,j,a,b,cc,dd
  w=0d0; s=0d0; d=0d0; ierr=0
  tangent=.true.
  if(present(compute_tangent)) tangent=compute_tangent
  if(.not.all(ieee_is_finite(e)).or..not.ieee_is_finite(kbulk).or.kbulk<=0d0) then
    ierr=2; return
  end if
  c=0d0
  do i=1,6
    c(aa(i),bb(i))=2d0*e(i)
    c(bb(i),aa(i))=c(aa(i),bb(i))
  end do
  do i=1,3
    c(i,i)=c(i,i)+1d0
  end do
  v(1,1)=c(2,2)*c(3,3)-c(2,3)**2
  v(2,2)=c(1,1)*c(3,3)-c(1,3)**2
  v(3,3)=c(1,1)*c(2,2)-c(1,2)**2
  v(1,2)=c(1,3)*c(2,3)-c(1,2)*c(3,3); v(2,1)=v(1,2)
  v(1,3)=c(1,2)*c(2,3)-c(1,3)*c(2,2); v(3,1)=v(1,3)
  v(2,3)=c(1,2)*c(1,3)-c(1,1)*c(2,3); v(3,2)=v(2,3)
  detc=c(1,1)*v(1,1)+c(1,2)*v(1,2)+c(1,3)*v(1,3)
  ! Sylvester criterion rejects unphysical C even if det(C)>0.
  if(.not.ieee_is_finite(detc).or.c(1,1)<=0d0.or.v(3,3)<=0d0.or.detc<=0d0) then
    ierr=3; return
  end if
  v=v/detc; jac=sqrt(detc); logj=log(jac)
  i1=c(1,1)+c(2,2)+c(3,3)
  i2=c(1,1)*c(2,2)+c(1,1)*c(3,3)+c(2,2)*c(3,3)-c(1,2)**2-c(1,3)**2-c(2,3)**2
  f1=exp(p*logj); f2=exp(q*logj); x=i1*f1; y=i2*f2
  call eval_invariants(model,x,y,wi,g,h,ierr,tangent)
  if(ierr/=0) return
  w=wi+kbulk*(jac-1d0-logj)
  do i=1,6
    a=aa(i); b=bb(i)
    vi(i)=v(a,b)
    trb(i)=0d0
    if(i<=3) trb(i)=2d0
    tx(i)=trb(i)
    ty(i)=i1*trb(i)-2d0*c(a,b)
    gx(i)=f1*(tx(i)+p*i1*vi(i))
    gy(i)=f2*(ty(i)+q*i2*vi(i))
    s(i)=g(1)*gx(i)+g(2)*gy(i)+kbulk*(jac-1d0)*vi(i)
  end do
  if(tangent) then
  do j=1,6
    cc=aa(j); dd=bb(j)
    do i=1,j
      a=aa(i); b=bb(i)
      lij=-(v(a,cc)*v(b,dd)+v(a,dd)*v(b,cc))
      lprod=vi(i)*vi(j)
      h2=trb(i)*trb(j)
      if(i==j) h2=h2-4d0/mult(i)
      hx=f1*(p*(tx(i)*vi(j)+tx(j)*vi(i))+i1*(p*lij+p*p*lprod))
      hy=f2*(h2+q*(ty(i)*vi(j)+ty(j)*vi(i))+i2*(q*lij+q*q*lprod))
      term=h(1,1)*gx(i)*gx(j)+h(1,2)*(gx(i)*gy(j)+gy(i)*gx(j))+h(2,2)*gy(i)*gy(j)
      d(i,j)=term+g(1)*hx+g(2)*hy+kbulk*(jac*lprod+(jac-1d0)*lij)
      d(j,i)=d(i,j)
    end do
  end do
  end if
  if(.not.ieee_is_finite(w).or..not.all(ieee_is_finite(s)).or..not.all(ieee_is_finite(d))) ierr=4
end subroutine hyperelastic_pk2

pure subroutine pack_calculix(d,stiff)
  double precision, intent(in) :: d(6,6)
  double precision, intent(out) :: stiff(21)
  integer :: i,j,k
  k=0
  do j=1,6
    do i=1,j
      k=k+1; stiff(k)=d(i,j)
    end do
  end do
end subroutine pack_calculix

subroutine material_eval_c(model,e,kbulk,w,s,d,ierr) bind(c,name="material_eval")
  integer(c_int), value :: model
  real(c_double), intent(in) :: e(6)
  real(c_double), value :: kbulk
  real(c_double), intent(out) :: w,s(6),d(6,6)
  integer(c_int), intent(out) :: ierr
  call hyperelastic_pk2(model,e,kbulk,w,s,d,ierr)
end subroutine material_eval_c

subroutine invariant_eval_c(model,x,y,w,g,h,ierr) bind(c,name="invariant_eval")
  integer(c_int), value :: model
  real(c_double), value :: x,y
  real(c_double), intent(out) :: w,g(2),h(2,2)
  integer(c_int), intent(out) :: ierr
  call eval_invariants(model,x,y,w,g,h,ierr)
end subroutine invariant_eval_c
end module material_kernel
