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
