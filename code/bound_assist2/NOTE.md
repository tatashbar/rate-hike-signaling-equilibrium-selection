# Continuum inverse bound (Z₁) for the true model: what we can certify and what is left

Setting: ρ = 0.5, f = 0.1 (q = qof(0.5, 0.1)), Lemma Q:
‖(I−A)⁻¹‖ ≤ (1 + K_B α)/(1 − θ), θ = ε(1 + K_B α) < 1, ε = ‖(I−P)A‖, K_B ≤ K_N/(1 − K_N η).
Rows numbered from 0; all ε, Lip and η figures below are float estimates unless marked *rigorous*.

## 1. Change the norm weight: the margin roughly doubles

We work in max(‖Π‖∞, w‖X‖∞) instead of w = κ = 0.1. Lemma Q holds in any such norm, and the
final constants convert by the factor 1/w. w = 1/4 is exact in binary, which also removes the
outward-rounding factor for κ = 0.1.

| w | K_N (float) | α = ‖I+J_N‖ | ε needed (float K_N) |
|---|---|---|---|
| 0.10 | 19.42 | 1.394 | 0.036 |
| 0.25 | 14.18 | 1.124 | 0.059 |
| 0.30 | 13.60 | 1.094 | 0.063 |

*Rigorous* (bb6_kn_w.py, same method as code/r15_kn.py, on the certified box r = 1e-9, grid 32/40):
K_N ≤ 29.08 at w = 0.1 (reproduces the earlier bound) and **K_N ≤ 21.23 at w = 1/4**.
With α = 1.124 the condition becomes **ε < 0.040** instead of ε < 0.024.
The widening ‖I − A J(X)‖ = 0.332 is what costs the factor 1.5; the smaller boxes of r16_shrink.py would
bring K_N down to 14.19 at w = 1/4 (we checked this at r = 1e-12, which is not yet certified).
On the certified 64/80 box (r = 1e-10) the rigorous bound is K_N ≤ 37.38 at w = 0.1 and **K_N ≤ 27.29 at w = 1/4** (bb6_64.log); there the widening is 0.480.

## 2. ε from the discrete Jacobians: aliasing in m, not the switch cell

At K = 40 the Jacobian of M_N carries period-3 noise of about ±5e-4 per entry over about 65
columns. This comes from the m-quadrature and inflates the "stage" part of ε. Raising K to 160
removes most of it (stage ε at 64 nodes: 0.0119 → 0.0072). Graded steps (ga = 3) do not help.

ε = ‖(I − P_c)A_f‖ at w = 1/4, K = 160:

| coarse → fine | ε | θ with float K_N |
|---|---|---|
| 32 → 64 | 0.0154 | 0.26 |
| 32 → 128 | 0.0265 | 0.45 |
| 64 → 128 | 0.0106 | 0.18 |

So 32 coarse nodes are not quite enough once the fine grid is refined, and 64 are comfortable.

## 3. The reduction to one slope constant (rigorous)

With piecewise-linear P on a grid of step h, for any f with Lipschitz constant L in p,
‖f − Pf‖∞ ≤ L h/2. Hence

  **ε ≤ Lip_p(A) · h/2**, where Lip_p(A) = sup over ‖u‖ ≤ 1 of the p-Lipschitz constant of Au.

- Linear part, *rigorous*: d/dp Π̄ = (u(ρ(p+1)) − u(ρ(p−1)))/2, so the Π row has slope ≤ q(β + κσ + κ/w)
  and the X row ≤ q(wσ + 1). At w = 1/4 these are 0.670 and 0.562.
- Stage part (Π_u = −κE[λΔ], X_u = E[Δ] − E[λΔ]), float from J64 and J128 at K = 160:
  slope ≤ 0.71 (Π rows) and ≤ 1.20 (X rows).
- Total, float: 1.38 / 1.65 at 64 nodes, 1.40 / 1.75 at 128 nodes. The worst cells are the end cells next to
  p = ±1 (rows 1, 3, 123, 125 at 128), **not** the switch cell. The slope does not blow up across the
  switch between anchored and through-zero paths.

With the rigorous K_N ≤ 21.23 at w = 1/4, we need:

| coarse nodes | h/2 | Lip_p(A) must be below |
|---|---|---|
| 64, K_N ≤ 27.29 (certified box now) | 0.0159 | 2.0 |
| 64, K_N ≈ 14.2 (the boxes computed at 64 nodes, if they certify) | 0.0159 | 3.7 |
| 128, K_N ≈ 27 | 0.0079 | 4.0 |

The float value is about 1.75. So the margin on the one constant that still needs a certificate is thin on 64 nodes with
today's boxes (2.0 against 1.75), and a factor of about 2 on 128 nodes or with the smaller boxes of r16_shrink.py.

## 4. η (continuum versus M_N on V_N)

Float: ‖R A_f P − A_c‖ ≈ 0.003–0.007 (32/64/128, w = 1/4), so K_N η ≈ 0.05–0.1 and
K_B ≤ K_N/(1 − K_N η) costs at most about 10%.

## 5. What remains (the obstruction)

Both remaining inputs, a rigorous Lip_p(A) ≤ 2 (or about 4 on 128 nodes or smaller boxes) and a rigorous η ≤ 0.01,
need an **enclosure of the derivative of the continuum stage map** with respect to the input u, and,
for the slope, its p-modulus. In other words, the mixed derivative ∂_p D_u(Π_u, X_u), cell by cell,
including the switch cell. That gives a rigorous C₂ on every cell.

code/r14_enc.py encloses values only (zero gradient), so neither constant can be certified with
the present tools. The numbers are not the obstruction any more: with w = 1/4 and 64 coarse nodes,
the float θ is 0.18 and the slope-based bound has a factor of about 2 to spare on 128 nodes.

The concrete next step for the author: carry the interval Duals of r13_disc through r14_enc (Lemma P),
so that the enclosure returns D_u of (Π_u, X_u) at each p. Then:

1. Bound its p-differences on each cell by the same Lemma P remainder.
2. Treat the switch cell by enclosing both path kinds on it and taking the hull.
3. Check that the end cells (p near ±1) stay under the slope bound. They are the binding ones.

## Files (bound_assist2/)

- bb1_j256.py: Newton at 256/40. Stopped, because the K = 40 Jacobians are aliased.
- bb2_split.py: splits ε into the linear and stage parts.
- bb3_jk.py / bb4_jg.py: Newton plus float Jacobian at Np/K (uniform and graded steps).
- bb5_wscan.py: weight scan for K_N, α, ε and θ.
- bb6_kn_w.py: rigorous K_N in weighted norms, same method as r15_kn.py.
- bb7_lip.py: p-slopes of the rows of A.
- Data: J64_160, J128_160, J32_160_g3, J64_160_g3 (.npy) and x_* centres.
