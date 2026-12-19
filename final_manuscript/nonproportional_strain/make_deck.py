from pathlib import Path
import json
import argparse


HERE = Path(__file__).resolve().parent
L = 10.0
T = 1.0e-3
N = 1001
parser = argparse.ArgumentParser()
parser.add_argument("--name", default="nonprop")
parser.add_argument("--stretch", type=float, default=0.1)
parser.add_argument("--shear", type=float, default=0.2)
parser.add_argument("--ismstr", type=int, default=0)
parser.add_argument("--output", type=Path, default=HERE)
args = parser.parse_args()
STRETCH_AMP = args.stretch
SHEAR_AMP = args.shear
args.output.mkdir(parents=True, exist_ok=True)
NAME = args.name


def lambda_(t):
    return 1.0 + STRETCH_AMP * (t / T)


def gamma_(t):
    return SHEAR_AMP * (t / T) ** 2


def alpha_(t):
    return lambda_(t) ** -0.5


def stretch_shape(t):
    return lambda_(t) - 1.0


def transverse_shape(t):
    return alpha_(t) - 1.0


def table(function):
    rows = []
    for i in range(N):
        t = T * i / (N - 1)
        rows.append(f"{t:20.12e}{function(t):20.12e}")
    return "\n".join(rows)


def bcs(tra, rot, group):
    return f"   {tra} {rot}         0{group:10d}"


def impdisp(function_id, direction, group):
    first = f"{function_id:10d}{direction:>10}{0:10d}{0:10d}{group:10d}{0:10d}"
    second = f"{1:20.12g}{10:20.12g}{0:20.12g}{0:20.12g}"
    return first + "\n" + second


starter = f"""#RADIOSS STARTER
/BEGIN
{NAME}
      2026         0
                  Mg                  mm                   s
                  Mg                  mm                   s
/TITLE
Single TETRA4 nonproportional homogeneous deformation
/DEF_SOLID
         0         0         0                1000         0         0         0         1
/MAT/USER01/1
Generated_core
  1.133880495935e-09
PACKAGE
core.meta
  4.950000000000e-01  1.000000000000e+30
                     2
/NODE
         1                   0                   0                   0
         2                  10                   0                   0
         3                   0                  10                   0
         4                   0                   0                  10
/PART/1
single_tetra
         1         1         0
/TETRA4/1
         1         1         2         3         4
/PROP/TYPE14/1
Nearly_incompressible_tetrahedra
{24:10d}{args.ismstr:10d}{0:10d}{0:10d}{0:10d}{0:10d}{1000:10d}{0:10d}{0:10d}
                   0                   0                   0                   0                   0
                   0                   0                   0                   0                   0
         0         0         1
/GRNOD/NODE/1
node_1
         1
/GRNOD/NODE/2
node_2
         2
/GRNOD/NODE/3
node_3
         3
/GRNOD/NODE/4
node_4
         4
/BCS/1
fix_origin
{bcs('111', '000', 1)}
/BCS/2
fix_node2_yz
{bcs('011', '000', 2)}
/BCS/3
fix_node3_z
{bcs('001', '000', 3)}
/BCS/4
fix_node4_xy
{bcs('110', '000', 4)}
/FUNCT/1
stretch_shape
{table(stretch_shape)}
/FUNCT/2
shear_shape
{table(gamma_)}
/FUNCT/3
transverse_shape
{table(transverse_shape)}
/IMPDISP/1
node2_x
{impdisp(1, 'X', 2)}
/IMPDISP/2
node3_x
{impdisp(2, 'X', 3)}
/IMPDISP/3
node3_y
{impdisp(3, 'Y', 3)}
/IMPDISP/4
node4_z
{impdisp(3, 'Z', 4)}
/END
"""

engine = """#RADIOSS ENGINE
/TITLE
Single TETRA4 nonproportional homogeneous deformation
/VERS/2026
/TFILE
1.000000e-006
/RFILE
1000000 0 0
/PRINT/100
/RUN/CASE/1
  1.000000000000e-03
/DT/NODA/STOP
0.25 1e-10
/DTIX
1.0000000000000000e-06 1.0000000000000000e-06
/MON/ON
"""

(args.output / f"{NAME}_0000.rad").write_text(starter, encoding="utf-8", newline="\n")
(args.output / f"{NAME}_0001.rad").write_text(engine, encoding="utf-8", newline="\n")
(args.output / "reference.json").write_text(
    json.dumps({"L": L, "T": T, "samples": N,
                "path": "F=[[lambda,gamma,0],[0,lambda^-1/2,0],[0,0,lambda^-1/2]]",
                "stretch_amp": STRETCH_AMP, "shear_amp": SHEAR_AMP,
                "lambda": f"1+{STRETCH_AMP}*t/T",
                "gamma": f"{SHEAR_AMP}*(t/T)^2"}, indent=2) + "\n",
    encoding="utf-8",
)
print(args.output / f"{NAME}_0000.rad")
