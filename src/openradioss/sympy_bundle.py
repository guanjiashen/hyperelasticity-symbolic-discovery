"""Build one generated USER01 library containing several fixed material laws.

Each material retains its own immutable energy, metadata and restart identity.
No coefficient table is read by either solver callback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from sympy_codegen import generate_model, _replace_once, _starter


def generate_bundle(config: dict, output: Path) -> dict:
    """Validate in isolation, then replace the bundle's managed artifacts.

    ``models`` is owned by this generator. Unrelated top-level files survive.
    A rejected configuration leaves the previous usable bundle intact.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary)
        manifest = _generate_bundle(config, staged)
        output.mkdir(parents=True, exist_ok=True)
        for name in ("models", "lecmuser01.f90", "luser01.f90", "build.sh", "bundle.json", "libraduser_sympy.so"):
            target = output / name
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink(missing_ok=True)
        for source in staged.iterdir():
            shutil.move(str(source), output / source.name)
    return manifest


def _generate_bundle(config: dict, output: Path) -> dict:
    materials = config.get("materials", {})
    if not materials or not all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", k) for k in materials):
        raise ValueError("Provide named material configurations using ASCII identifiers")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    for index, (name, model) in enumerate(materials.items(), 1):
        directory = output / "models" / name
        metadata = generate_model(model, directory, hessian=False, openradioss=True)
        source = (directory / "luser01.f90").read_text()
        gradient = source[source.index("subroutine sr_gradient("):]
        entries.append((index, name, metadata, gradient))
    hashes = [entry[2]["model_sha256"] for entry in entries]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Bundle material energies must have distinct model identities")

    first = entries[0]
    starter = _starter(first[2]["model_sha256"], first[3])
    starter = starter[:starter.index("end subroutine lecmuser01") + len("end subroutine lecmuser01")]
    starter = starter.replace("double precision :: nu, sigcut", "double precision :: model_id1, model_id2\n  double precision :: nu, sigcut")
    allowed = "( &\n" + " .and. &\n".join(f"      trim(model_hash) /= '{h}'" for h in hashes) + ")"
    starter = _replace_once(starter, f"trim(model_hash) /= '{hashes[0]}'", allowed)
    dispatch = ["select case (trim(model_hash))"]
    for index, name, metadata, gradient in entries:
        a, b = metadata["restart_model_id_words"]
        dispatch += [f"  case ('{metadata['model_sha256']}')",
                     f"    call sr_starter_gradient_{index}(3.0d0, 3.0d0, w1, w2)",
                     f"    model_id1 = {a}.0d0", f"    model_id2 = {b}.0d0"]
    dispatch += ["  case default", "    error stop 'Unknown generated material'", "  end select"]
    starter = _replace_once(starter, "call sr_starter_gradient(3.0d0, 3.0d0, w1, w2)", "\n".join(dispatch))
    for field, word in ((78, first[2]["restart_model_id_words"][0]), (79, first[2]["restart_model_id_words"][1])):
        starter = _replace_once(starter, f"uparam({field})={word}.0d0", f"uparam({field})=model_id{field-77}")
    starter = starter.replace(f"write(iout,*) 'Model SHA256: {hashes[0]}'", "write(iout,*) 'Model SHA256: ', trim(model_hash)")
    starter += "\n\n" + "\n".join(g.replace("sr_gradient", f"sr_starter_gradient_{i}") for i, _, _, g in entries)
    (output / "lecmuser01.f90").write_text(starter, newline="\n")

    source = (Path(__file__).parent / "templates/luser01.f90.in").read_text()
    guard = ["if (nuparam < 80) error stop 'Generated bundle: incompatible restart'",
             "  if (nint(uparam(1)) /= 3) error stop 'Generated bundle: incompatible material type'",
             "  model_index = 0"]
    for index, _, metadata, _ in entries:
        a, b = metadata["restart_model_id_words"]
        guard += [f"  if (uparam(78) == {a}.0d0 .and. uparam(79) == {b}.0d0) model_index = {index}"]
    guard += ["  if (model_index == 0) error stop 'Generated bundle: restart/model mismatch'"]
    calls = ["select case (model_index)"]
    for index, _, _, _ in entries:
        calls += [f"      case ({index})", f"        call sr_gradient_{index}(i1bar, i2bar, w1, w2)"]
    calls += ["      end select"]
    source = _replace_once(source, "@MODEL_GUARD@", "\n".join(guard))
    source = _replace_once(source, "@GRADIENT_CALL@", "\n".join(calls))
    source += "\n" + "\n".join(g.replace("sr_gradient", f"sr_gradient_{i}") for i, _, _, g in entries)
    (output / "luser01.f90").write_text(source, newline="\n")
    (output / "build.sh").write_text((output / "models" / first[1] / "build.sh").read_text(), newline="\n")
    # An earlier compiled bundle must never survive regeneration.
    (output / "libraduser_sympy.so").unlink(missing_ok=True)
    manifest = {"schema": "sr_sympy_bundle_v1", "materials": {
        name: {"index": index, "model_sha256": m["model_sha256"],
               "initial_shear_modulus": m["initial_shear_modulus"], "bulk_kappa": m["bulk_kappa"],
               "metadata_package": f"models/{name}/material.flat"}
        for index, name, m, _ in entries}, "source_sha256": {
            name: hashlib.sha256((output / name).read_bytes()).hexdigest()
            for name in ("lecmuser01.f90", "luser01.f90", "build.sh")}}
    (output / "bundle.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--openradioss-root", type=Path)
    args = parser.parse_args()
    result = generate_bundle(json.loads(args.config.read_text()), args.output)
    if args.build:
        env = dict(os.environ)
        if args.openradioss_root:
            env["OPENRADIOSS_ROOT"] = str(args.openradioss_root.resolve())
        subprocess.run(["bash", "build.sh"], cwd=args.output.resolve(), env=env, check=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
