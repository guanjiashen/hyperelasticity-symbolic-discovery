! Native CalculiX 2.23 USER MATERIAL interface, not the Abaqus adapter.
! elconloc=(model_id,K); model_id 1=SR, 2=NN8, 3=NN4x2.
! Based on the official signature and tensor conventions documented in
! ccx_2.23/src/umat_user.f and its umat_ciarlet_el.f conversion helper.
subroutine umat_user(amat,iel,iint,kode,elconloc,emec,emec0, &
    beta,xokl,voj,xkl,vj,ithermal,t1l,dtime,time,ttime, &
    icmd,ielas,mi,nstate_,xstateini,xstate,stre,stiff, &
    iorien,pgauss,orab,pnewdt,ipkon)
  use material_kernel, only: hyperelastic_pk2,pack_calculix
  implicit none
  character(len=80) :: amat
  integer :: ithermal(*),icmd,kode,ielas,iel,iint,nstate_,mi(*),iorien,ipkon(*)
  double precision :: elconloc(*),stiff(21),emec(6),emec0(6),beta(6),stre(6)
  double precision :: vj,t1l,dtime,xkl(3,3),xokl(3,3),voj,pgauss(3),orab(7,*)
  double precision :: time,ttime,pnewdt,xstate(nstate_,mi(1),*),xstateini(nstate_,mi(1),*)
  double precision :: w,s(6),d(6,6)
  integer :: model,ierr
  if(-kode-100/=2) then
    write(*,*) '*ERROR: native SR/NN requires two constants: model_id,K'
    error stop 1
  end if
  model=nint(elconloc(1))
  if(abs(elconloc(1)-dble(model))>1d-12.or.model<1.or.model>3.or.elconloc(2)<=0d0) then
    write(*,*) '*ERROR: invalid native SR/NN material constants'
    error stop 1
  end if
  call hyperelastic_pk2(model,emec,elconloc(2),w,s,d,ierr,icmd/=3)
  if(ierr/=0) then
    ! A trial state with non-positive C requests a normal Newton cutback.
    ! Preserve the entering stress and never return a non-finite tangent.
    pnewdt=0.25d0
    if(icmd/=3) stiff=0d0
    return
  end if
  pnewdt=-1d0
  ! CalculiX's native linear example subtracts residual stress beta.
  ! This study uses beta=0 and no thermal initial conditions.
  stre=s-beta
  if(icmd/=3) call pack_calculix(d,stiff)
end subroutine umat_user
