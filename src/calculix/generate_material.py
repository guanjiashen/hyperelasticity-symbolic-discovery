#!/usr/bin/env python3
"""Freeze the public SR/NN energies into compiled, second-order Fortran kernels.

This is an offline code-generation step.  Production evaluation neither imports
Python nor evaluates numerical differences.  SR expressions use the public
SymPy parser, differentiation and deterministic CSE/printer.  The two frozen
Softplus networks use the same analytic forward second-order chain rule.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import sympy as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_codegen():
    path = ROOT / "src/openradioss/sympy_codegen.py"
    spec = importlib.util.spec_from_file_location("public_sympy_codegen", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


def fnum(value):
    return f"{float(value):.17e}".replace("e", "d")


def array(name, values, integer=False, dims=None):
    vals = [str(v) if integer else fnum(v) for v in values]
    kind = "integer" if integer else "double precision"
    return (f"  {kind}, parameter :: {name}({dims or len(vals)}) = (/ &\n    "
            + ", &\n    ".join(vals) + " /)\n")


def nn_routine(name, model):
    layers = model["layers"]
    widths = [2] + [len(layer["bias"]) for layer in layers[:-1]]
    weights, biases, wo, bo = [], [], [], []
    for layer in layers[:-1]:
        wo.append(len(weights)+1)
        bo.append(len(biases)+1)
        weights.extend(x for row in layer["weight"] for x in row)
        biases.extend(layer["bias"])
    nh, mw = len(widths)-1, max(widths)
    declarations = "".join((array("widths", widths, True, f"0:{nh}"),
                            array("woffset", wo, True), array("boffset", bo, True),
                            array("weights", weights), array("biases", biases),
                            array("output_weights", layers[-1]["weight"][0])))
    return f"""pure recursive subroutine {name}(i1, i2, w, g, h, need_hessian)
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: w, g(2), h(2,2)
  logical, intent(in) :: need_hessian
  integer, parameter :: nh={nh}, mw={mw}, nw={len(weights)}, nb={len(biases)}
{declarations}  call nn_forward_second(nh,widths,mw,nw,nb,weights,biases, &
      output_weights,woffset,boffset,{fnum(layers[-1]['bias'][0])},i1,i2,w,g,h,need_hessian)
end subroutine {name}
"""


NN_RUNTIME = """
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
"""


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quadratic_kernel(source):
    """Change the volumetric energy and its two derivatives together."""
    replacements = {
        "w=wi+kbulk*(jac-1d0-logj)": "w=wi+0.5d0*kbulk*(jac-1d0)**2",
        "+kbulk*(jac-1d0)*vi(i)": "+kbulk*(jac*(jac-1d0))*vi(i)",
        "+kbulk*(jac*lprod+(jac-1d0)*lij)":
            "+kbulk*((jac*(2d0*jac-1d0))*lprod+(jac*(jac-1d0))*lij)",
    }
    for original, replacement in replacements.items():
        if source.count(original) != 1:
            raise ValueError(f"Expected one occurrence of {original!r} in the material kernel")
        source = source.replace(original, replacement)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Directory for the generated Fortran and checksum manifest.")
    parser.add_argument("--energy", choices=("laurent", "pysr"), default="laurent",
                        help="Use pysr for the current manuscript and laurent for the earlier examples.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cg, source = load_codegen()
    kernel_template = HERE / "material_kernel.f90"
    template = kernel_template.read_text(encoding="utf-8")
    inputs = [source, kernel_template]
    if args.energy == "pysr":
        parameters = HERE / "pysr_primary.json"
        model = json.loads(parameters.read_text(encoding="utf-8"))
        expression = cg.parse_expression(
            "I1**2*(a+b/I2**4)",
            {"a": model["coefficient_I1_squared_MPa"],
             "b": model["coefficient_I1_squared_over_I2_fourth_MPa"]})
        template = quadratic_kernel(template)
        bulk_energy = "K*(J-1)**2/2"
        inputs.append(parameters)
    else:
        expression = cg.parse_expression(
            "a*(I1**2-9)-b*(I1/I2**3-1/9)",
            {"a": "0.01679225654297866", "b": "1.1407400035997406"})
        bulk_energy = "K*(J-1-log(J))"
    x, y = cg.I1, cg.I2
    energy = expression-expression.subs({x: 3, y: 3})
    exprs = [energy, sp.diff(energy,x), sp.diff(energy,y),
             sp.diff(energy,x,2), sp.diff(energy,x,y), sp.diff(energy,y,2)]
    sr, counts = cg._fortran_routine("sr_combined", ["w","w1","w2","w11","w12","w22"], exprs)
    sr_first, _ = cg._fortran_routine("sr_first", ["w","w1","w2"], exprs[:3])
    models = {name: json.loads((ROOT/f"examples/neural_timing/{name}.json").read_text())
              for name in ("NN8", "NN4x2")}
    code = """! Generated offline by generate_material.py; do not edit coefficients.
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
  double precision :: wr,gr(2),hr(2,2)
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
    call nn8_invariants(3.0d0,3.0d0,wr,gr,hr)
    w=w-wr
  case(3)
    call nn4x2_invariants(i1,i2,w,g,h,tangent)
    call nn4x2_invariants(3.0d0,3.0d0,wr,gr,hr)
    w=w-wr
  case default
    ierr=1; w=0.0d0; g=0.0d0; h=0.0d0
  end select
end subroutine eval_invariants
"""
    # Reference energy is a compile-time literal: never reevaluate an NN at
    # reference state inside a production material call.
    import math
    for index, (name, model) in enumerate(models.items(), 2):
        v=[3.0,3.0]
        for n,layer in enumerate(model["layers"]):
            v=[bias+sum(a*b for a,b in zip(row,v))
               for row,bias in zip(layer["weight"],layer["bias"])]
            if n<len(model["layers"])-1:
                v=[z if z>20 else (z+math.log1p(math.exp(-z)) if z>=0
                    else math.log1p(math.exp(z))) for z in v]
        routine = name.lower()+"_invariants"
        code=code.replace(f"    call {routine}(3.0d0,3.0d0,wr,gr,hr)\n    w=w-wr",
                          f"    w=w-({fnum(v[0])})")
    code=code.replace("  double precision :: wr,gr(2),hr(2,2)\n", "")
    code += sr+sr_first+nn_routine("nn8_invariants", models["NN8"])+nn_routine("nn4x2_invariants", models["NN4x2"])
    code += NN_RUNTIME+"end module invariant_models\n"
    target=args.output/"invariant_models.f90"
    target.write_text(code, encoding="utf-8", newline="\n")
    kernel = args.output / kernel_template.name
    kernel.write_text(template, encoding="utf-8", newline="\n")
    metadata={"schema":"calculix_native_material_generation_v1",
              "model_ids":{"SR":1,"NN8":2,"NN4x2":3},
              "isochoric_energy":str(energy), "bulk_energy":bulk_energy,
              "K_MPa":33.209451430092209, "sr_combined_cse":counts,
              "runtime_derivatives":"analytic/SymPy generated; no Python or finite differences",
              "inputs":{str(p.relative_to(ROOT)):sha(p) for p in [*inputs,
                  ROOT/"examples/neural_timing/NN8.json",ROOT/"examples/neural_timing/NN4x2.json"]},
              "outputs":{p.name:sha(p) for p in (target, kernel)}}
    (args.output/"generation.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metadata,indent=2))


if __name__=="__main__":
    main()
