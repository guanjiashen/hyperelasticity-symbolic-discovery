"""Extract ball diameters using explicit animation node identifiers."""
import subprocess,tempfile
import numpy as np
from analyze import HERE,CONVERTER

def diameter(name,k,ball_nodes):
    # Only read coordinates; avoid retaining many large fine-grid VTK files.
    with tempfile.TemporaryFile(mode='w+') as out:
        subprocess.run([CONVERTER,str(HERE/f'{name}A{k:03d}')],stdout=out,check=True)
        out.seek(0)
        for line in out:
            if line.startswith('POINTS '):
                n=int(line.split()[1]);break
        values=[]
        while len(values)<3*n:values.extend(out.readline().split())
        points=np.asarray(values[:3*n],float).reshape(n,3)
        for line in out:
            if line.startswith('SCALARS NODE_ID '):break
        else:raise ValueError('Animation has no node identifiers')
        next(out)  # LOOKUP_TABLE
        values=[]
        while len(values)<n:values.extend(out.readline().split())
        ids=np.asarray(values[:n],int)
        keep=(ids>=1)&(ids<=ball_nodes)
        if keep.sum()!=ball_nodes:raise ValueError('Incomplete ball-node set')
    return float(np.ptp(points[keep,2]))

