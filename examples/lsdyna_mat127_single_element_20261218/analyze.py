import argparse
from pathlib import Path
import json, math, re
import numpy as np

out = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description="Analyze the six archived LS-DYNA MAT_127 elements.")
parser.add_argument("--output", type=Path, default=out.parents[1] / "build/mat127.json")
parser.add_argument("--run-dir", type=Path, default=out, help="Folder with newly solved elout and matsum")
args = parser.parse_args()
elout = (args.run_dir/"elout").read_text(errors="replace").splitlines()
matsum_lines = (args.run_dir/"matsum").read_text(errors="replace").splitlines()

# parse final element stresses
final_time = None
block = None
last = {}
for i, line in enumerate(elout):
    m = re.search(r"at time\s+([0-9.Ee+-]+)", line)
    if m:
        final_time = float(m.group(1)); block = None
    m = re.fullmatch(r"\s*(\d+)-\s+(\d+)\s*", line)
    if m:
        block = (int(m.group(1)), int(m.group(2)))
        continue
    if block is not None:
        toks = line.split()
        if len(toks) >= 8 and toks[0].isdigit():
            vals = []
            for t in toks[1:]:
                try: vals.append(float(t))
                except ValueError: break
            if len(vals) >= 6:
                last[block[0]] = dict(elem=block[0], mat=block[1], state=int(toks[0]),
                                       sx=vals[0], sy=vals[1], sz=vals[2], sxy=vals[3], syz=vals[4], szx=vals[5])
                block = None
# parse final material internal energies
energies = {}
for line in matsum_lines:
    m = re.search(r"mat\.#=\s*(\d+)\s+inten=\s*([0-9.Ee+-]+)", line)
    if m:
        energies[int(m.group(1))] = float(m.group(2))

# analytic Arruda-Boyce 5-term isochoric energy and derivative
def W1_ab(G, N, I1):
    return G*(0.5 + (2*I1)/(20*N) + (33*I1**2)/(1050*N**2)
              + (76*I1**3)/(7000*N**3) + (2595*I1**4)/(673750*N**4))
def W_ab(G, N, I1):
    return G*(0.5*(I1-3) + (I1**2-9)/(20*N) + 11*(I1**3-27)/(1050*N**2)
              + 19*(I1**4-81)/(7000*N**3) + 519*(I1**5-243)/(673750*N**4))

manifest = json.loads((out/"deck_manifest.json").read_text())
records = []
for mm in manifest["materials"]:
    cid = mm["id"]; kind = mm["kind"]; K=mm["K"]; G=mm["G"]
    if kind == "shear":
        gamma = manifest["gamma"]
        obs = last[cid]
        I1 = 3.0 + gamma*gamma
        pred_cauchy_shear = 2.0 * W1_ab(G, manifest["N"], I1) * gamma
        pred_eff_modulus = 2.0 * W1_ab(G, manifest["N"], 3.0)
        rec = dict(material_id=cid, kind=kind, G_card=G, gamma=gamma,
                   observed_sxy=obs["sxy"], predicted_sxy=pred_cauchy_shear,
                   relative_error=abs(obs["sxy"]-pred_cauchy_shear)/pred_cauchy_shear,
                   predicted_small_shear_modulus=pred_eff_modulus,
                   ratio_to_G=pred_eff_modulus/G,
                   observed_energy=energies.get(cid),
                   predicted_energy=0.5*pred_eff_modulus*gamma*gamma)
    else:
        lam = 0.9 if kind == "compress" else 1.1
        J = lam**3
        obs = last[cid]
        obs_s = obs["sx"]
        log_stress = K*(1.0 - 1.0/J)
        quad_stress = K*(J - 1.0)
        log_energy = K*(J - 1.0 - math.log(J))
        quad_energy = 0.5*K*(J - 1.0)**2
        rec = dict(material_id=cid, kind=kind, K_card=K, J=J,
                   observed_sx=obs_s, log_sx=log_stress, quadratic_sx=quad_stress,
                   error_log=abs(obs_s-log_stress)/abs(log_stress),
                   error_quadratic=abs(obs_s-quad_stress)/abs(quad_stress),
                   observed_energy=energies.get(cid),
                   log_energy=log_energy, quadratic_energy=quad_energy,
                   energy_error_log=abs(energies[cid]-log_energy)/log_energy,
                   energy_error_quadratic=abs(energies[cid]-quad_energy)/quad_energy)
    records.append(rec)

summary = dict(solver="LS-DYNA SMP double precision R11.2.0 (R11.2-66-g4cdf4c9c50)",
               final_time_s=final_time, units="mm-s-tonne (stress MPa; energy N*mm = mJ)",
               records=records)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(summary, indent=2)+"\n")
print(json.dumps(summary, indent=2))
