! Generated offline by generate_material.py; do not edit coefficients.
module invariant_models
  implicit none
  private
  public :: eval_invariants
contains
pure recursive subroutine eval_invariants(model,i1,i2,w,g,h,ierr,need_hessian)
  implicit none
  integer, intent(in) :: model
  double precision, intent(in) :: i1,i2
  double precision, intent(out) :: w,g(2),h(2,2)
  integer, intent(out) :: ierr
  logical, intent(in), optional :: need_hessian
  logical :: tangent
  ierr=0
  tangent=.true.
  if(present(need_hessian)) tangent=need_hessian
  select case(model)
  case(1)
    if(tangent) then
      call sr_combined(i1,i2,w,g(1),g(2),h(1,1),h(1,2),h(2,2))
      h(2,1)=h(1,2)
    else
      call sr_first(i1,i2,w,g(1),g(2)); h=0.0d0
    end if
  case(2)
    call nn8_invariants(i1,i2,w,g,h,tangent)
    w=w-(1.31564405295633113d+00)
  case(3)
    call nn4x2_invariants(i1,i2,w,g,h,tangent)
    w=w-(4.07421307874189864d+00)
  case default
    ierr=1; w=0.0d0; g=0.0d0; h=0.0d0
  end select
end subroutine eval_invariants
pure subroutine sr_combined(i1, i2, w, w1, w2, w11, w12, w22)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w, w1, w2, w11, w12, w22
  double precision :: sr_inv0
  double precision :: sr_t0
  double precision :: sr_t1
  double precision :: sr_t2
  double precision :: sr_t3
  sr_inv0 = 1d0/i2
  sr_t0 = i1**2
  sr_t1 = sr_inv0**4
  sr_t2 = 1.0762817d0*sr_t1 - 0.017142607d0
  sr_t3 = sr_inv0**5
  w = -sr_t0*sr_t2 - 0.034696607444444444d0
  w1 = -2.0d0*i1*sr_t2
  w2 = 4.3051268d0*sr_t0*sr_t3
  w11 = 0.034285214d0 - 2.1525634d0*sr_t1
  w12 = 8.6102536d0*i1*sr_t3
  w22 = -21.525634d0*sr_inv0**6*sr_t0
end subroutine sr_combined
pure subroutine sr_first(i1, i2, w, w1, w2)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w, w1, w2
  double precision :: sr_inv0
  double precision :: sr_t0
  double precision :: sr_t1
  sr_inv0 = 1d0/i2
  sr_t0 = i1**2
  sr_t1 = 1.0762817d0*sr_inv0**4 - 0.017142607d0
  w = -sr_t0*sr_t1 - 0.034696607444444444d0
  w1 = -2.0d0*i1*sr_t1
  w2 = 4.3051268d0*sr_inv0**5*sr_t0
end subroutine sr_first
pure recursive subroutine nn8_invariants(i1, i2, w, g, h, need_hessian)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w, g(2), h(2,2)
  logical, intent(in) :: need_hessian
  integer, parameter :: nh=1, mw=8, nw=16, nb=8
  integer, parameter :: widths(0:1) = (/ &
    2, &
    8 /)
  integer, parameter :: woffset(1) = (/ &
    1 /)
  integer, parameter :: boffset(1) = (/ &
    1 /)
  double precision, parameter :: weights(16) = (/ &
    1.78054630756378174d+00, &
    2.39927268028259277d+00, &
    7.24427402019500732d-01, &
    1.29288721084594727d+00, &
    -5.18709003925323486d-01, &
    -4.85734283924102783d-01, &
    -2.08247351646423340d+00, &
    3.28152537345886230d+00, &
    3.64024251699447632d-01, &
    -1.57575085759162903d-01, &
    2.30192875862121582d+00, &
    -7.47711122035980225d-01, &
    1.19378902018070221d-01, &
    1.59701323509216309d+00, &
    2.28682613372802734d+00, &
    2.06341123580932617d+00 /)
  double precision, parameter :: biases(8) = (/ &
    7.89051890373229980d-01, &
    3.96014481782913208d-01, &
    -3.45537751913070679d-01, &
    2.15368762612342834d-01, &
    -2.51588797569274902d+00, &
    -8.36831688880920410d-01, &
    -1.24941051006317139d+00, &
    7.94054865837097168d-01 /)
  double precision, parameter :: output_weights(8) = (/ &
    2.55010247230529785d+00, &
    -3.51833611726760864d-01, &
    1.30504250526428223d+00, &
    -2.29928112030029297d+00, &
    4.19377851486206055d+00, &
    -2.72339391708374023d+00, &
    1.73839795589447021d+00, &
    -1.35995054244995117d+00 /)
  call nn_forward_second(nh,widths,mw,nw,nb,weights,biases, &
      output_weights,woffset,boffset,2.72952884435653687d-01,i1,i2,w,g,h,need_hessian)
end subroutine nn8_invariants
pure recursive subroutine nn4x2_invariants(i1, i2, w, g, h, need_hessian)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w, g(2), h(2,2)
  logical, intent(in) :: need_hessian
  integer, parameter :: nh=2, mw=4, nw=24, nb=8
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
  call nn_forward_second(nh,widths,mw,nw,nb,weights,biases, &
      output_weights,woffset,boffset,7.79253840446472168d-02,i1,i2,w,g,h,need_hessian)
end subroutine nn4x2_invariants

pure recursive subroutine nn_forward_second(nh,widths,mw,nw,nb,weights,biases, &
    output_weights,woffset,boffset,output_bias,i1,i2,w,g,h,need_hessian)
  implicit none
  integer, intent(in) :: nh,mw,nw,nb,widths(0:nh),woffset(nh),boffset(nh)
  double precision, intent(in) :: weights(nw),biases(nb),output_weights(widths(nh))
  double precision, intent(in) :: output_bias,i1,i2
  double precision, intent(out) :: w,g(2),h(2,2)
  logical, intent(in) :: need_hessian
  double precision :: v(mw,0:nh),dv(2,mw,0:nh),ddv(2,2,mw,0:nh)
  double precision :: z,dz(2),ddz(2,2),p,pp,ez,spv
  integer :: layer,j,k,a,b,row,ni,no
  v=0.0d0; dv=0.0d0; ddv=0.0d0
  v(1,0)=i1; v(2,0)=i2
  dv(1,1,0)=1.0d0; dv(2,2,0)=1.0d0
  do layer=1,nh
    ni=widths(layer-1); no=widths(layer)
    do j=1,no
      z=biases(boffset(layer)+j-1); dz=0.0d0; ddz=0.0d0
      row=woffset(layer)+(j-1)*ni-1
      do k=1,ni
        z=z+weights(row+k)*v(k,layer-1)
        dz=dz+weights(row+k)*dv(:,k,layer-1)
        if(need_hessian) ddz=ddz+weights(row+k)*ddv(:,:,k,layer-1)
      end do
      ! Frozen PyTorch Softplus(beta=1, threshold=20) semantics, including
      ! the linear branch's exactly zero second derivative.
      if(z>20.0d0) then
        spv=z; p=1.0d0; pp=0.0d0
      else if(z>=0.0d0) then
        ez=exp(-z); spv=z+log(1.0d0+ez)
        p=1.0d0/(1.0d0+ez); pp=ez/(1.0d0+ez)**2
      else
        ez=exp(z); spv=log(1.0d0+ez)
        p=ez/(1.0d0+ez); pp=ez/(1.0d0+ez)**2
      end if
      v(j,layer)=spv; dv(:,j,layer)=p*dz
      if(need_hessian) then
        do a=1,2
          do b=1,2
            ddv(a,b,j,layer)=p*ddz(a,b)+pp*dz(a)*dz(b)
          end do
        end do
      end if
    end do
  end do
  w=output_bias; g=0.0d0; h=0.0d0
  do j=1,widths(nh)
    w=w+output_weights(j)*v(j,nh)
    g=g+output_weights(j)*dv(:,j,nh)
    if(need_hessian) h=h+output_weights(j)*ddv(:,:,j,nh)
  end do
end subroutine nn_forward_second
end module invariant_models
