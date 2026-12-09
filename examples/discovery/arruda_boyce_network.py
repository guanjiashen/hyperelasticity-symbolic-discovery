"""Recorded three-unit Arruda–Boyce neural energy and stress evaluator."""
import csv

import numpy as np

from paths import FIGURE2 as SRC

LAM2 = {"UT": lambda l: l ** -0.5, "PS": lambda l: np.ones_like(l), "ET": lambda l: l}


def kin(mode, l1):
    l2 = LAM2[mode](l1)
    l3 = 1.0 / (l1 * l2)
    I1 = l1 ** 2 + l2 ** 2 + l3 ** 2
    I2 = (l1 * l2) ** 2 + (l2 * l3) ** 2 + (l3 * l1) ** 2
    return l2, l3, I1, I2


def P11(mode, l1, W1, W2):
    """Nominal stress of an incompressible solid from dW/dI1 and dW/dI2."""
    l2 = LAM2[mode](l1)
    return 2.0 * (l1 - l1 ** -3 * l2 ** -2) * (W1 + l2 ** 2 * W2)


def network():
    lines=(SRC/'ffbp_weights.txt').read_text().splitlines()
    def read(key,n):
        i=lines.index(key)+1
        return np.array([list(map(float,x.split())) for x in lines[i:i+n]])
    w=read('hidden_weights',3); b=read('hidden_bias',3).ravel(); v=read('output_weights',3).ravel()
    bo=read('output_bias',1)[0,0]
    def energy(i1,i2):
        return np.logaddexp(0,np.stack([i1,i2],axis=-1)@w.T+b)@v+bo
    def stress(mode,lam):
        l2,l3,i1,i2=kin(mode,lam)
        z=np.stack([i1,i2],axis=-1)@w.T+b
        grad=(1/(1+np.exp(-z))*v)@w
        return P11(mode,lam,grad[:,0],grad[:,1])
    with (SRC / 'predictions.csv').open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    i1=np.array([float(r['I1']) for r in rows]); i2=np.array([float(r['I2']) for r in rows])
    delta=np.max(abs(energy(i1,i2)-energy(3.,3.)-np.array([float(r['energy_target']) for r in rows])))
    assert delta<2e-4,delta
    print('Original NN energy check:',delta)
    return stress
