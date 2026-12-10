# Even-mode crossing across ρ (M_N, 32/40, a = 1, s = 1/2), and ρ = 0.8

Float continuation (`rho08/brho.py`, counts frozen at the centre, symmetrised; residuals ≤ 1e-14).

## Where the odd branch loses stability (even eigenvalue of DT_N crosses 1)
| ρ | f₀ | q at f₀ | q* |
|---|---|---|---|
| 0.50 | 0.549 (certified in (0.545, 0.55)) | 0.541 | 0.633 |
| 0.55 | 0.755 | 0.489 | 0.536 |
| 0.60 | 0.917 | 0.438 | 0.452 |
| ≈0.611 | 0.95 | 0.427 | |
| 0.625 to 0.70 | none for f ≤ 0.95 (even 0.989 → 0.930 at f = 0.95) | | |

So the crossing exists only for ρ below about 0.62, and it moves toward q* as ρ rises.

## ρ = 0.8 (not one of the paper's computed ρ; reached by continuation in ρ from 0.7)
Even eigenvalue on the odd branch: 0.751 (f = 0.1), 0.778 (0.4), 0.814 (0.7), 0.848 (0.95), 0.854 (1.0),
0.867 (1.1), 0.878 (1.2), 0.888 (1.3, q = 0.233 vs q* = 0.200). No crossing and no solver stall up to f = 1.3.
Certified (`rho08/pcert_rho.py`, odd-subspace Krawczyk, symmetry checks pass, counts canonical on the box):
| f | box r | odd block ≤ | even block ≤ |
|---|---|---|---|
| 0.10 | 3e-12 | 0.647 | 0.752 |
| 0.95 | 3e-12 | 0.786 | 0.848 |
| 1.30 | 3e-12 | 0.820 | 0.889 |
At these points ρ(DT_N) < 1: the odd equilibrium is locally stable and no non-odd branch bifurcates from it.
