"""Topology-independent Softplus MLP exporter (stdlib; checkpoint CLI uses torch).

Arbitrary positive hidden widths, two invariant inputs, scalar affine energy
output. Export a new JSON/checkpoint and recompile to deploy another topology.
"""
from pathlib import Path
import argparse
import json
import math
import re

RUNTIME = Path(__file__).with_name("mlp_gradient.f90")


def from_state_dict(state):
    additional = sorted({int(m[1]) for key in state
                         if (m := re.fullmatch(r"additional_hidden\.(\d+)\.weight", key))})
    if additional != list(range(len(additional))):
        raise ValueError("Additional hidden layer indices must be contiguous")
    prefixes = ["hidden"] + [f"additional_hidden.{i}" for i in additional] + ["output"]
    expected = {f"{p}.{s}" for p in prefixes for s in ("weight", "bias")}
    if set(state) != expected:
        raise ValueError(f"Unsupported checkpoint keys: {set(state) ^ expected}")
    model = {"format": "SOFTPLUS_INVARIANT_MLP_V1", "activation": "softplus",
             "beta": 1.0, "threshold": 20.0,
             "layers": [{"weight": state[p+".weight"].detach().cpu().double().tolist(),
                         "bias": state[p+".bias"].detach().cpu().double().tolist()} for p in prefixes]}
    validate(model)
    return model


def validate(model):
    if (model.get("format"), model.get("activation"), model.get("beta"), model.get("threshold")) != (
            "SOFTPLUS_INVARIANT_MLP_V1", "softplus", 1.0, 20.0):
        raise ValueError("Expected Softplus(beta=1, threshold=20) MLP")
    if len(model["layers"]) < 2:
        raise ValueError("At least one hidden layer and one output layer required")
    widths = [2]
    for layer in model["layers"]:
        w, b = layer["weight"], layer["bias"]
        if not b or len(w) != len(b) or any(len(row) != widths[-1] for row in w):
            raise ValueError("Inconsistent layer dimensions")
        if not all(math.isfinite(float(v)) for row in w for v in row) or not all(math.isfinite(float(v)) for v in b):
            raise ValueError("Nonfinite model parameters")
        widths.append(len(b))
    if widths[-1] != 1:
        raise ValueError("Expected scalar energy output")
    return widths


def array(name, values, dtype="double precision", dimension=None):
    tokens = [f"{float(v):.17e}".replace("e", "d") if dtype == "double precision" else str(v) for v in values]
    return f"  {dtype}, parameter :: {name}({dimension or len(tokens)}) = (/ &\n      " + ", &\n      ".join(tokens) + " /)"


def fortran(model):
    widths = validate(model)
    hidden = model["layers"][:-1]
    weights, biases, woffset, boffset = [], [], [], []
    for layer in hidden:
        woffset.append(len(weights)+1)
        boffset.append(len(biases)+1)
        weights.extend(v for row in layer["weight"] for v in row)
        biases.extend(layer["bias"])
    nh, mw = len(hidden), max(widths[:-1])
    declarations = "\n".join((array("widths", widths[:-1], "integer", f"0:{nh}"),
                              array("woffset", woffset, "integer"), array("boffset", boffset, "integer"),
                              array("weights", weights), array("biases", biases),
                              array("output_weights", model["layers"][-1]["weight"][0])))
    return f"""
recursive subroutine eval_cann_derivatives(i1, i2, dwd_i1, dwd_i2)
  ! Parameters and scratch extents are generated; all evaluation uses the
  ! same arbitrary-depth/width nn_mlp_gradient routine below.
  implicit none
  double precision, intent(in) :: i1, i2
  double precision, intent(out) :: dwd_i1, dwd_i2
  integer, parameter :: nh = {nh}, mw = {mw}, nw = {len(weights)}, nb = {len(biases)}
{declarations}
  ! Recursive gives per-invocation, thread-local fixed-size scratch. No heap
  ! allocation per material point; no fixed upper limit in the evaluator.
  double precision :: activations(mw,0:nh-1), slopes(mw,nh), adjoints(mw,0:nh)
  call nn_mlp_gradient(nh, widths, mw, nw, nb, weights, biases, &
                       output_weights, woffset, boffset, i1, i2, &
                       activations, slopes, adjoints, dwd_i1, dwd_i2)
end subroutine eval_cann_derivatives
""" + "\n" + RUNTIME.read_text()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True, help="Checkpoint architecture/activation JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    metadata = json.loads(args.metadata.read_text())
    if metadata.get("activation") != "softplus":
        raise ValueError("Only Softplus activation is supported")
    model = from_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    widths = validate(model)
    if metadata["hidden_layers"] != widths[1:-1]:
        raise ValueError("Metadata and checkpoint topology differ")
    model["architecture"] = widths
    model["parameters"] = sum(v.numel() for v in torch.load(args.checkpoint, map_location="cpu", weights_only=True).values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, indent=2)+"\n")
    print(f"Exported architecture {widths}, {model['parameters']} parameters to {args.output}")


if __name__ == "__main__":
    main()
