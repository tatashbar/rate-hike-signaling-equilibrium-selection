# D > 1 with bounded shocks: node play in M_N and its certificates

This folder backs the paragraph "Bounded shocks above $\hat q_D$" in the numerics section of the companion (`sec:numerics`), Theorem N′ (`thm:Nprime`) in the supplement, and the node paths in Supplement, Section "The discretized model and the certificates" (`app:MN`). Run every script from this folder. The scripts import `../project/` (`r6_dyn`, `r13_ia`, `r13_disc`, `r13_solve`, `r13_krawczyk`) and need nothing else.

## Scripts

| Script | What it does |
|---|---|
| `check_nprime.py` | Theorem N′: exact symbolic identities, and a non-linear example with D_ℓ ∈ [0.96, 1.08] (output `check_nprime.out`) |
| `dgt1_dyn.py` | float model (`ModelD`, extends `r6_dyn.Model`) with node-aware stage play; gives the starting points `x_{ρ}_1_{f}.npy` |
| `node_disc.py` | M_N with node paths (`NodeDisc`, extends `r13_disc.Disc`): enclosure of the zero m₀ of Δ, the fixed grid m_i = −2 + ih, h = 4/N_a, the two branches from ±2, and the implicit-Euler enclosure for D > 1 |
| `node_cert.py` | Newton solve of M_N, then the Krawczyk test of `r13_krawczyk` on the ball of radius r, and the read-off of the slope constants |
| `hyp_cert.py` | Theorem N′'s hypotheses for every continuation value in the certified ball, at every grid prior |
| `hyp_cert_p.py` | the Δ-zero hypothesis at every prior in [−P̄, P̄], on p-cells with bisection |

## Commands (as run)

```
python3 node_cert.py f Np K r rho        # e.g. python3 node_cert.py 1.05 31 41 1e-10 0.5
python3 hyp_cert.py rho f Np K r          # defaults: 4 p-subcells, 400 m-cells per side
python3 hyp_cert_p.py rho f Np K r 160 14 1500
```

`node_cert.py` reads `x_{ρ}_1_{f}.npy` and writes `nodeN_x_*.npy` and `nodeN_kraw_*.json`; the two hypothesis checks read `nodeN_x_*.npy`. Np/K is the grid: Np nodes for Π and X, and N_s = K, N_a = 2K + 1 for the λ paths.

## Results (a = 1, ball radius 1e-10)

| ρ, f | grid | Krawczyk (`nodeN_kraw`) | hypotheses at grid priors (`hyp_cert`) | every prior (`hyp_cert_p`, 31/41) |
|---|---|---|---|---|
| ½, 1.03 | 31/41 | passes, ratio 0.0041 | pass, D_ℓ ∈ [0.992, 1.005] | fails on \|p\| ∈ [0.005966, 0.005976] (measure 2.0e-5) |
| ½, 1.05 | 31/41, 61/81 | passes, ratio 0.0041, 0.0079 | pass | passes |
| ½, 1.08 | 31/41, 61/81 | passes, ratio 0.0042, 0.0082 | pass | passes |
| 0.7, 1.17 | 31/41, 61/81 | passes, ratio 0.031, 0.073 | pass, D_ℓ ∈ [0.914, 1.031] | fails on \|p\| ∈ [0.026226, 0.027050] (measure 1.6e-3) |

The fifth point (ρ = 0.9, f = 2.3) and the bands on which `hyp_cert_p.py` fails are treated in `semidisc/` (main README).

"Ratio" is the largest componentwise ratio of the Krawczyk image radius to r; below 1 means a unique fixed point of M_N in the ball. The `node_info` field of each `nodeN_kraw` file gives m₀, the width of its enclosure and D_ℓ(m₀) > 1 at the node prior; `node_lam` gives the λ range on each branch, which exceeds 1 (backfire). At f = 1.03 there is no 61/81 certificate. In the two failing bands Δ also has a saddle-type zero near the grid edge; this is real, not overestimation, and the play there is not covered by Theorem N or Theorem N′.

## Not included

`kraw_cont.py` (a continuous-model enclosure that gave no certificate) is not included.

## Timing

`node_cert.py` takes about 5 s on 31/41 and 40 s on 61/81; `hyp_cert.py` about 1 s; `hyp_cert_p.py` 40 s to 4 min.
