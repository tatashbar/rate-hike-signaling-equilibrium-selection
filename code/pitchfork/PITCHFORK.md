# Symmetry-breaking pitchfork of M_N at ρ = 1/2 (32/40, a = 1)

All fixed points below are fixed points of the canonical map M_N: integer step counts frozen at the centre and
checked rigorously to equal the canonical counts ⌈K|m0|/2⌉ on the whole certified box (`counts_not_canonical = []`).
Code: `branch.py` (float continuation), `pcert.py` (odd-branch certificates), `asym.py` (non-odd pair).

## 1. Odd branch, rigorous (pcert.py)
Krawczyk is run **inside the odd subspace**: x = Q_o y, F_o(y) = L_o F(Q_o y). The full-space test fails near the
crossing because ‖(DF)^{-1}‖ ∝ 1/|1 − λ_even| (ratio 6.5 at f = 0.54); in Fix(R) the Jacobian is the odd block
(ρ ≈ 0.6), ‖I − A J‖ ≤ 0.018. Validity: EQUIV.md gives T_N R = R T_N, so F(Q_o y) is odd and L_o is injective on
odd vectors; a unique zero of F_o in Y is the unique odd fixed point in X = hull(Q_o Y). Symmetry checks (nodes,
W̄, kinds, counts) pass at every point; implementation test |T(Rx) − RT(x)| ≤ 3.3e-16.

| f | box r | odd block ≤ | even block (float) | even block, certified |
|---|---|---|---|---|
| 0.540 | 3e-12 | 0.5952 | 0.99784 | ρ ≤ 0.99804 |
| 0.545 | 3e-12 | 0.5960 | 0.99908 | ρ ≤ 0.99928 |
| 0.550 | 3e-12 | 0.5968 | 1.00033 | real eigenvalue > 1.00016 |
| 0.555 | 3e-12 | 0.5976 | 1.00157 | real eigenvalue > 1.00140 |
| 0.600 | 6e-12 | 0.6048 | 1.01280 | real eigenvalue > 1.01243 |
| 0.650 | 3e-12 | 0.6126 | 1.02542 | real eigenvalue > 1.02523 |
| 0.700 | 6e-12 | 0.6204 | 1.03815 | real eigenvalue > 1.03770 |

Upper bounds: ρ ≤ ‖[A]^k‖^{1/k} (k = 4096). Lower bounds: sign change of det(λI − A) on (λ_a, λ_a + 1/2) for every
A in [A_e] (detcert.py). **Certified:** at f = 0.545 every even mode is below 0.9993, at f = 0.55 an even real
eigenvalue exceeds 1.0001. The branch between the two points is traced in floating point (step 0.005, residual
≤ 1e-15), so the crossing f₀ ∈ (0.545, 0.55) is rigorous at the two ends and numerical in between; linear
interpolation gives f₀ ≈ 0.5487 (q = qof(0.5, f₀)). The odd block stays ≤ 0.621, so the odd branch has no
bifurcation inside Fix(R) on [0.54, 0.70].

## 2. Non-odd mirror pair, rigorous (asym.py)
Newton from x_odd + c·v_even, then the paper's full-space Krawczyk test on x_a and on R x_a.

| f | |Π(0)| | X(0) | box r (x_a / Rx_a) | asymmetry ‖x_a − Rx_a‖∞ | ρ(DT) at x_a (float) |
|---|---|---|---|---|---|
| 0.555 | 0.0284 | 0.0032 | not certified (too close to f₀) | 0.057 | 0.9968 |
| 0.560 | 0.0376 | 0.0043 | 1e-10 / 1e-10 | 0.075 | 0.9942 |
| 0.580 | 0.0609 | 0.0071 | 1e-11 / 1e-11 | 0.122 | 0.9841 |
| 0.600 | 0.0770 | 0.0089 | 3e-12 / 1e-11 | 0.154 | 0.9747 |
| 0.650 | 0.1087 | 0.0121 | 3e-12 / 3e-12 | 0.217 | 0.9546 |
| 0.700 | 0.1363 | 0.0148 | 3e-12 / 3e-12 | 0.273 | 0.9384 |

Asymmetry ≫ 2r, so neither box meets Fix(R): x_a, R x_a and the odd point are three distinct fixed points of M_N
at f = 0.56, 0.58, 0.60, 0.65, 0.70. Sign of Π(0) is ± by the pair. Below the crossing, at f = 0.54, the same
Newton start (c = 0.05) returns to the odd point (asymmetry 2e-14): no non-odd pair there (numerical).

## 3. Shape (numerical)
Fit Π(0)² = a(f − f₀) on f ≤ 0.58: f₀ = 0.5479, √a = 0.340 (quadratic fit on all six: f₀ = 0.5466); |Π(0)|/√(f − 0.5487)
= 0.34–0.36 over the range. The fitted f₀ agrees with the eigenvalue crossing to 0.001. The pair is stable (ρ(DT) < 1)
and the odd branch is unstable past f₀: a **supercritical symmetry-breaking pitchfork**.
Comparison with the float solver of `asym/` (31/201): crossing 0.547 vs 0.5487 here; amplitude 0.376 vs 0.34–0.36;
Π(0) = 0.086 / 0.148 at f = 0.6 / 0.7 vs 0.077 / 0.136 here.
