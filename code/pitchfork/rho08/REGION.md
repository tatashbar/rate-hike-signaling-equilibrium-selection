# The multiplicity region in ρ (M_N, 32/40, a = 1, s = 1/2)

All points: odd fixed point certified by the odd-subspace Krawczyk test (`pcert_rho.py`), counts frozen at the
centre and checked canonical on the box, all symmetry checks pass, implementation test ≤ 6.7e-16. Data:
`region_certs.json`; logs `pc_*.log`.

## Crossing brackets (rigorous at the ends)
| ρ | f below | even block ≤ | f above | real even eigenvalue > | f₀ (float) |
|---|---|---|---|---|---|
| 0.50 | 0.545 | 0.99928 | 0.55 | 1.00016 | 0.549 |
| 0.55 | 0.75 | 0.99879 | 0.76 | 1.00106 | 0.755 |
| 0.60 | 0.91 | 0.99866 | 0.92 | 1.00055 | 0.916 |

## No crossing at ρ ≥ 0.65: even block of [DT_N] over the certified box (upper bounds)
| ρ \ f | 0.1 | 0.4 | 0.7 | 0.95 | 0.99 |
|---|---|---|---|---|---|
| 0.65 | 0.8028 | 0.8481 | 0.9086 | 0.9702 | 0.9808 |
| 0.70 | 0.7835 | 0.8227 | 0.8757 | 0.9304 | 0.9397 |
| 0.75 | 0.7668 | 0.7998 | 0.8445 | 0.8894 | 0.8969 |
| 0.80 | 0.7519 | 0.7787 | 0.8141 | 0.8477 | 0.8531 |
| 0.85 | 0.7382 | 0.7588 | 0.7847 | 0.8074 | 0.8106 |
| 0.90 | 0.7253 | 0.7396 | 0.7564 | 0.7693 | 0.7708 |

Odd block ≤ 0.799 at all 30 points, so ρ(DT_N) < 1 there: the odd equilibrium is locally stable and isolated.

## What is and is not rigorous
- Rigorous for M_N: the six bracket ends above, and the 30 grid points (even block < 1, max 0.9808 at ρ = 0.65, f = 0.99).
- Not rigorous: the branch between certified points (parametric Krawczyk in f is infeasible: Jacobian widths grow
  like 3e7·r, so boxes must stay below about 1e-10). In floating point the even eigenvalue rises monotonically in f
  and falls in ρ at every step computed, which is what makes the grid representative.
- Edge of the region (floating point, f = 0.99): even eigenvalue 1.0199 (ρ 0.60), 1.0119 (0.61), 1.0039 (0.62),
  0.99999 (0.625), 0.9960 (0.63), 0.9881 (0.64). So within the gap the crossing exists for ρ below about 0.625.

## Sentence for the paper (replaces the last sentence of the RHO08 paragraph)
```latex
The crossing moves up in $f$ as persistence rises: we certify it in $(0.545,0.55)$ at $\rho=0.5$, in $(0.75,0.76)$
at $\rho=0.55$ and in $(0.91,0.92)$ at $\rho=0.6$, and it leaves the gap near $\rho\approx0.625$ (numerical). For
$\rho\in\{0.65,0.7,0.75,0.8,0.85,0.9\}$ and $f\in\{0.1,0.4,0.7,0.95,0.99\}$ we certify the odd equilibrium of $M_N$
with every even mode below $0.981$, so at these 30 points it is locally stable and no biased pair branches from it;
between grid points the statement is numerical.
```
