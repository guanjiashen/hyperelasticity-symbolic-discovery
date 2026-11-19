# Dimpled golf-ball impact against a grooved plate

The reconstructed two-layer ball has outer/core diameters 42.72/38.5 mm,
mass 45.93 g and initial speed 67.056 m/s at 83 degrees to the plate.
Core and cover are bonded, and contact is frictionless. Missing geometric
dimensions are reconstruction assumptions. This is an elastic controlled
comparison, rather than a fitted rate-dependent reproduction of the source.

`models/AB.json` and `models/SR.json` contain fixed core/cover energies for
the five-term Arruda–Boyce law and its two-term symbolic approximation.
`sympy_bundle.py` generates one two-material library per model. Both meshes
use the same respective bulk moduli, geometry, loading and contact settings.

The coarse/fine meshes contain 49,739/104,296 tetrahedra. Each run covers
1 ms with a 25 ns ceiling and the original nodal stability check, without
mass scaling. Three serial paired rounds (AB/SR, SR/AB, AB/SR) per mesh
measure native Engine and element-force phase wall/CPU times using four
bound threads. CPU user seconds accumulate across threads.

From the repository root, run `scripts/run_sympy_fe.py --case
golf_ball_impact --model SR --mesh fine --threads 4 --cpus 0-3
--work /tmp/golf-sr-fine`. Use a separate empty work directory per run.

`results/` holds native logs, histories, trial statistics and response metrics.
Force is the unfiltered derivative of contact impulse. Contact duration uses
the first/last samples above max(0.01 N, 0.1% peak force). Compression uses
every saved nodal field at 25 microsecond spacing. Figures use trial 1;
repeat histories and equal cycle counts are checked separately. Large raw
animations are omitted and can be regenerated from the decks.
The trial-1 result directories retain the exact Starter and Engine input
cards used in the measurements. Later trials use identical cards for the
same mesh/model; their input hashes are recorded in `execution.json`.
