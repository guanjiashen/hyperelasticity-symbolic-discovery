"""R11.2 logarithmic-volume acoustic and Newton-mode checks at accepted and failed states."""
import argparse
import csv
import json
import sys

import mpmath as mp
import numpy as np
from common import BIN, EXAMPLE, HERE, OLD_DIAG, WORK, module

OUT = HERE / "diagnostics"
sys.path.insert(0, str(OLD_DIAG / "material_scan"))
sys.path.insert(0, str(OLD_DIAG / "tangent"))
import scan_material as core
import analyze_system as system
import track_mode

core.K = 36.3943223324938
core.LIBRARY = BIN.parent / "timing_evaluation/build/libcomparison.so"
old_energy = core.mp_energy
def current_mp(f, model):
    if model != 1:
        return old_energy(f, model)
    c = f.T * f
    jac = mp.det(f)
    i1 = sum(c[a, a] for a in range(3))
    i2 = (i1*i1 - sum(c[a,b]*c[b,a] for a in range(3) for b in range(3)))/2
    x, y = i1 / jac**(mp.mpf(2)/3), i2 / jac**(mp.mpf(4)/3)
    iso = (mp.mpf('0.017142607')*(x*x-9)
           - mp.mpf('1.0762817')*(x*x/y**4 - mp.mpf(1)/9))
    return iso + mp.mpf(core.K)*(jac-1-mp.log(jac))
core.mp_energy = current_mp

def scan(states, ids, ips, label, directions):
    lib = core.Library(core.LIBRARY)
    saved = []
    jac = np.linalg.det(states)
    c = states.swapaxes(1,2) @ states
    i1 = np.trace(c,axis1=1,axis2=2)
    i2 = (i1**2 - np.einsum("pij,pji->p",c,c))/2
    x,y = i1/jac**(2/3), i2/jac**(4/3)
    record = {"label": label, "points": len(states), "directions": directions+6,
              "J_range": [jac.min(),jac.max()], "I1bar_range":[x.min(),x.max()],
              "I2bar_range":[y.min(),y.max()], "models": {}}
    for model in ([1,2] if label == "accepted" else [2]):
        name = core.MODELS[model]
        material = [lib.material(model,f) for f in states]
        w = np.asarray([r[0] for r in material])
        s = core.stress_matrix(np.asarray([r[1] for r in material]))
        c4 = core.tensor4(np.asarray([r[2] for r in material]))
        minima,n,trans,tn,num = core.scan(states,s,c4,direction_count=directions)
        # Densify the 70-direction trial screen before recording negative counts.
        candidates = np.flatnonzero(minima < .25) if label != "accepted" else []
        for idx in candidates:
            small = slice(idx,idx+1)
            m,nn,t,tt,_ = core.scan(states[small],s[small],c4[small],direction_count=1024)
            for finite,val,norm,normal,sampled,restricted in (
                    (m[0], minima,n,nn[0],n[idx],False), (t[0],trans,tn,tt[0],tn[idx],True)):
                start = normal if finite < val[idx] else sampled
                direction,_ = core.refine(states[idx],s[idx],c4[idx],start,restricted)
                verified = core.validate_direction(states[idx],model,s[idx],c4[idx],direction,restricted)
                val[idx] = verified["curvature_MPa"]
                norm[idx] = direction
        nn = {"energy_MPa":[w.min(),w.max()], "sampled_min_MPa":minima.min(),
              "negative_points":int((minima < -core.NEGATIVE_TOLERANCE).sum()),
              "negative_constant_volume_points":int((trans < -core.NEGATIVE_TOLERANCE).sum())}
        for key,values,normal,restricted in (("all",minima,n,False),("constant_volume",trans,tn,True)):
            idx = int(np.argmin(values))
            direction,optimization = core.refine(states[idx],s[idx],c4[idx],normal[idx],restricted)
            witness = core.validate_direction(states[idx],model,s[idx],c4[idx],direction,restricted)
            witness.update({"element":int(ids[idx]),"ip":int(ips[idx]),"I1bar":x[idx],"I2bar":y[idx]})
            nn[key] = witness
        record["models"][name] = nn
        if name=="NN8":
            # Retain all accepted rows and all negative trial rows for plotting.
            for j in (np.arange(len(states)) if label=="accepted" else np.flatnonzero(minima< -core.NEGATIVE_TOLERANCE)):
                saved.append({"element_id":int(ids[j]),"integration_point":int(ips[j]),
                    "I1bar":x[j],"I2bar":y[j],"J":jac[j],"NN8_sampled_minimum_MPa":minima[j],
                    "NN8_constant_volume_minimum_MPa":trans[j]})
    if saved:
        with (OUT / (label+"_points.csv")).open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(saved[0]))
            writer.writeheader()
            writer.writerows(saved)
    (OUT / (label+".json")).write_text(json.dumps(record,indent=2)+"\n")
    print(label, {k:(v["negative_points"],v["all"]["curvature_MPa"]) for k,v in record["models"].items()}, flush=True)

def accepted():
    post = module("wedge_post",EXAMPLE / "postprocess.py")
    mesh = post.load_mesh(EXAMPLE / "inputs/coarse")
    geo = post.gauss_geometry(mesh,rule="native2")
    states = post.DYNAMIC.load_states(WORK / "NN8/accepted_states.bin",mesh)
    u = states["U"][-1]
    f = (np.eye(3)+np.einsum("eai,egaj->egij",u[mesh["indices"]],geo["gradients"])).reshape(-1,3,3)
    scan(f, np.repeat(mesh["element_ids"],2), np.tile([1,2],len(mesh["element_ids"])), "accepted",256)

def trial():
    import batch_e6
    material = np.loadtxt(WORK / "diagnostic_replay/umat_trials.txt")
    assert np.allclose(material[:,7],core.K) and (material[:,3]==0).all()
    starts = np.flatnonzero(np.all(material[:,:2]==material[0,:2],axis=1))
    for idx,data in enumerate(np.split(material,starts[1:]),1):
        assert len(data)==5924
        f,valid,_ = batch_e6.f_from_e6(data[:,8:])
        assert valid.all()
        scan(f,data[:,0],data[:,1],f"trial_{idx:02d}",64)

def matrix():
    records = []
    nodes = track_mode.element_nodes(5868)
    for inc,cut,update,t,effective,stiffness,equation,dofs,r,dx in system.records(WORK / "diagnostic_replay/newton_system.bin"):
        eig,_ = system.spectrum(effective)
        assert np.linalg.norm(effective @ dx - r)/np.linalg.norm(r) < 1e-9
        count = eig["negative_ldl_pivots"]
        if count:
            value,vec = track_mode.lowest_negative(effective,dx @ (effective@dx)/(dx@dx))
            node = equation//dofs+1
            fraction = np.sum(vec[np.isin(node,nodes)]**2)
            resid = np.linalg.norm(effective@vec-value*vec)
            assert resid < 1e-6
        else:
            value = eig["eigenvalues_closest_to_zero_N_per_mm"][0]
            fraction = None
        row = {"increment":inc, "update": update, "negative_eigenvalues":count,
               "minimum_N_per_mm":value, "element_5868_mode_squared_norm_fraction":fraction}
        records.append(row)
        print(row, flush=True)
    (OUT / "tracked_mode.json").write_text(json.dumps(records,indent=2)+"\n")

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("mode",choices=("accepted","matrix","trial"))
    mode = args.parse_args().mode
    {"accepted":accepted,"matrix":matrix,"trial":trial}[mode]()
