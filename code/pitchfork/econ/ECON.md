# Economics of the non-odd mirror pair (M_N, 32/40, ρ = 1/2, a = 1)

Code: `econ/econ.py` (D3 read-off on each certified box, rigorous; summaries under the stationary law of the
prior p' = ρ(p + e), e ~ U[−1,1], floating point, 2e5 draws); certificates from `asym.py` and `pcert.py`.
The member of the pair with Π(0) > 0 is reported; the other is its mirror (Π, X ↦ −Π(−p), −X(−p)).

## 1. Backfire: none on either branch (rigorous for M_N, same footing as Corollary batch)
Condition D3 (i)–(iii) holds on the certified box of every equilibrium below. sup Π'/ψ* is the margin to backfire:

| f | odd: sup Π'/ψ* | pair: sup Π'/ψ* | odd: D3(iii) | pair: D3(iii) |
|---|---|---|---|---|
| 0.56 | 0.738 | 0.737 | 0.087 | 0.086 |
| 0.60 | 0.758 | 0.752 | 0.089 | 0.086 |
| 0.70 | 0.811 | 0.783 | 0.095 | 0.089 |
| 0.80 | 0.867 | 0.812 | 0.101 | 0.093 |
| 0.95 | 0.957 | 0.861 | 0.110 | 0.100 |

So hikes lower inflation at every prior in both equilibria. The pair sits further from backfire than the odd
branch: at f = 0.95 the odd branch uses 96% of the D3(i) bound, the pair 86%.
(The paper's q̂_D, where D3 first fails at f ∈ (1.01, 1.02), is computed on the odd branch.)

## 2. Inflation and output (floating point)
The pair is, to first order, the odd profile shifted by a constant: a self-fulfilling inflation bias.

| f | Π(0) | mean Π | mean X | sd Π (odd / pair) | sd X (odd / pair) | Pr(Π > 0) |
|---|---|---|---|---|---|---|
| 0.56 | ±0.038 | ±0.038 | ±0.004 | 0.050 / 0.049 | 0.251 / 0.249 | 0.75 |
| 0.60 | ±0.077 | ±0.077 | ±0.008 | 0.051 / 0.050 | 0.257 / 0.252 | 0.94 |
| 0.70 | ±0.136 | ±0.136 | ±0.014 | 0.055 / 0.052 | 0.275 / 0.261 | 1.00 |
| 0.80 | ±0.190 | ±0.190 | ±0.020 | 0.058 / 0.054 | 0.294 / 0.271 | 1.00 |
| 0.95 | ±0.283 | ±0.283 | ±0.029 | 0.064 / 0.057 | 0.324 / 0.289 | 1.00 |

The output shift is about 0.1 of the inflation shift, as the Phillips identity Π = βΠ̄ + κX requires for a
constant shift ((1−β)/κ). Past f ≈ 0.7 expected inflation has the same sign at every prior: the + member is an
inflationary regime, the − member a deflationary one. Spread across priors is 5–12% lower than on the odd branch.
Stage play: from f = 0.65 on, every prior plays the branch anchored at one end (kinds all l, or all h for the
mirror); no prior has an interior zero of Δ.
Reading (inferred, not proved): the even mode is close to a uniform shift of expected inflation; the floor block
passes such a shift into current inflation through the real-rate term σΠ̄, and once the floor probability is high
enough the pass-through exceeds one and the shift sustains itself.

## 3. Distribution
The model has a representative household and no distributional block, so there is no distributional effect to
compare between the branches.

## 4. Selection
- **D1** does not select: it is a refinement of the stage game, applied prior by prior, and both branches use the
  D1 stage play (Theorem N) at every prior.
- **Stability of T_N** (the expectations-update map whose fixed points are the equilibria) selects the pair:
  certified ρ(DT_N) ≤ 0.9968, 0.9842, 0.9747, 0.9547, 0.9385, 0.9125, 0.8816 at f = 0.56, 0.58, 0.60, 0.65, 0.70,
  0.80, 0.95 (‖[DT]^k‖^{1/k}, k ≤ 4096, on the certified box); the odd branch has a certified real eigenvalue
  above 1.0014 (f = 0.555), 1.0124 (0.6), 1.0252 (0.65), 1.0377 (0.7), 1.0974 (0.95).
  This is a learning-style stability notion, not a game-theoretic refinement.
- **Symmetry** selects the odd branch: it is the only equilibrium with no inflation bias at the neutral prior, and
  the paper's numerics compute on odd functions, so they find it.

## 5. Consequence for the paper
At ρ = 1/2 three equilibria of M_N coexist from f ≈ 0.549, inside the gap; the paper's certified points (0.5, 0.7)
and (0.5, 0.95) are the unstable odd member. The no-backfire conclusion holds on all three (for M_N, f ≤ 0.95).
Sentences that call the equilibrium unique, or say the equilibria lie in the odd class, need scoping. At ρ = 0.7 and
0.9 the even block is below 1 at every certified point, so no crossing was found there.
