# Later forecasts in the gap range [q_M, q*) — result

**Claim (`prop:G`).** Let (Π, X) be a D1 equilibrium in the gap with Π and X increasing on the
reachable priors |p| ≤ ρ/(1−ρ). Then for every h ≥ 1, per unit of the signal m,

  (ρ^h/2) inf Π' ≤ dE_t π_{t+h}/dm ≤ (ρ^h/2) sup Π',   dE_t x_{t+h}/dm ≥ (ρ^h/2) inf X' > 0.

So a hike raises every later inflation and output forecast in the gap too, as on the linear branch
(where the same formula gives sρ^hψ and sρ^hχ with s = 1/2).

**Proof.** E_t π_{t+1} = E[Π(ρ(p_t+e)) | y], with uniform components. Lemma U of the supplement (`lem:U`) with
F(e) = Π(ρ(p+e)) gives d/dm ∈ [(ρ/2) inf Π', (ρ/2) sup Π']. For h ≥ 2, E_t π_{t+h} = E[(A^{h−1}Π)(ρ(p+e)) | y],
and (AF)'(p) = ρE[F'(ρ(p+e))] ∈ ρ[inf F', sup F'], so A preserves monotonicity and multiplies slope bounds
by ρ. Same for X. ∎ The only input is the sign of Π' and X'.

**Where the hypothesis is verified.**
- *Certified (interval arithmetic):* all 12 Krawczyk-certified discrete equilibria (a = 1, ρ ∈ {.5,.7,.9},
  f ∈ {.1,.4,.7,.95}, Np = 32, K = 40, radius 1e−9). Π' bounds are slope_lo/slope_hi of r13_batch_*.json.
  X' ≥ z_min − slope_hi, with z_min the certified min slope of X + σΠ (r13_post_*.json, σ = 1). Smallest
  margins: X' ≥ 0.01437 (ρ = .9, f = .1) and 0.02224 (ρ = .9, f = .95). Table in gap_certified.json.
- *Crude route fails at one point:* X' ≥ (inf Π' − βρ sup Π')/κ from X = (Π − βAΠ)/κ fails at ρ = .9,
  f = .95 (sup/inf = 1.187 > 1/(βρ) = 1.122). The z_min route above is the one to use.
- *Uncertified evidence:* all 36 r6 gap equilibria (ρ ∈ {.5,.7,.9}, a ∈ {.5,1,4}, 4 fractions):
  min Π' = 0.01256, min X' = 0.01362, never negative.
- *The point of `thm:E`:* Π' ≥ 0.5371ψ* and (X+σΠ)' ≥ 0.656 give the same conclusion (X' ≥ 0.656 − 0.5373ψ* > 0).

**Not covered.** No proof that Π' > 0 and X' > 0 at every gap equilibrium; the conditions of `cor:D` do not sign
them. Certified points are the discrete model, as elsewhere in the paper.
The date-t revisions (h = 0) are the paper's existing gap theorems and are not redone here.

Files: gap_forecasts.py (reproduces everything), gap_certified.json.
