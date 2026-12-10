# Note: the continuum inverse bound

The scripts here import `project/`.
Status: **one rigorous obstruction, one rigorous lemma, one structural identity, and float evidence on where the projection route stands.** No certified continuum bound yet.

## 1. Corollary F′ cannot be applied on a sup-norm ball (rigorous)

**Proposition O.** For every r > 0 there is Π with ‖Π − Π_N‖_∞ < r for which T(Π) is not defined by the model's formulas.

*Proof.* For m ∈ (0, 2), the window is y ∈ [ρ(p + m − 1), ρ(p + 1)], of length ρs with s = 2 − m. Let G(s) be the mean of Π over it. The code's formulas give G = Π(y) + Wρs/2, so

  D − ½ = (β/κ)(G − Π(y))/s.  (1)

As s → 0, (G − Π(y))/s → ρΠ′(τ⁻)/2 with τ = ρ(p + 1). So D(2⁻) = ½ + Π′(τ⁻)/(2ψ\*). Add to Π_N a ramp of height r/2 and slope 3ψ\* ending at τ. The sup-norm change is r/2, and D(2⁻) > 1. Then Φ, Lemma P and the monotonicity dΔ/dm = 1 − D > 0 (which fixes the path kinds and m₀) all fail. ∎

So hypotheses (ii)–(iii) of Corollary F′ are not finite quantities on a sup-norm ball. The domain of T has empty interior in C⁰, because D sees Π′ pointwise at the window tops. We see two ways to restate it:
- **Newton–Kantorovich in W^{1,∞}**, with norm max(‖Π‖_∞, γ‖Π′‖_∞). This is the same space item 3 (Υ) needs.
- **A two-norm (Newton–Schauder) form.** Work on a sup-norm ball intersected with a slope cone 𝒦 = {slopes in [s₋, s₊] ⊂ (−ψ\*, ψ\*)}. This set is convex and compact in C⁰. Show that N(u) = u − 𝔄(T(u) − u) maps it into itself. Then Schauder gives a fixed point, and injectivity of 𝔄 makes it a fixed point of T. We think this is the shorter route, because the sup-norm conclusion is what (b) needs. It needs slope invariance, which is what D3 already measures with margins of 0.46ψ\*.

## 2. The 1/(2 − |m|) factor is harmless for the linear problem

From (1) and dG/ds = (Π(y) − G)/s, we get

  D − ½ = −(β/κ) dG/ds,  equivalently  D = 1 − dΔ/dm.  (2)

So D is the m-derivative of Δ. The first variation of λ along a path carries δD only through ∫δD, and ∫₀ᵗ δD ds = (β/κ)(δΠ(τ) − mean over the window of length ρt). That is bounded by 2(β/κ)‖δΠ‖_∞, with no 1/s.

Sketch at the anchored layer, where w = 2λ − 1 ≈ (2Dt/|Δ_e|)^{1/2}:
- Φ_λ/|Δ| = −1/(2t)(1 + o(1)) and Φ_D ≈ 1/(2w).
- So δλ(t) ≈ t^{−1/2}(∫₀ᵗ δD)/(2√(2D_e|Δ_e|)) + (smoothing terms).
- The output weight is the density ~ t/4, so the contribution is bounded in sup norm.

Through-zero paths are handled by integrating by parts near m₀, using the Lipschitz bound on δG in m away from the edges.

So **DT, taken along Lipschitz directions, extends to a bounded operator on C⁰**. The linear half of the program, an inverse bound in sup norm, is meaningful. Only the nonlinear half, (iii), needs slope control (§1). This is a sketch, not yet a proof with constants.

## 3. The non-smoothing part of DT is tiny

The only point-evaluation part of DT that survives h → 0 comes from a spike of width h at an anchored window top τ(p). It is a(p)·u(τ(p)) (a weighted composition, which is not compact). Here

  a(p) = −(1 − q)β ∫ ψ Δ (2 − |m|)/4 dm,

where ψ is the singular solution of the linearized λ equation, with ψ ~ t^{−1/2}/(2√(2D_e|Δ_e|)). The script is `ba4_transport.py` (float, LSODA, rtol 10⁻¹⁰).
- At (0.5, 0.1), grid 32/40, the anchored nodes are j = 0, 1, 2, 29, 30, 31. Their |a| is at most 1.6 × 10⁻⁴, and it scales like |Δ_e|^{5/2}.
- Through-zero paths have no such term, because the spike lands where the density vanishes.
- So the transport part adds at most about 3 × 10⁻⁴ to ε below.

## 4. The projection lemma (rigorous)

**Lemma Q.** Let A ∈ L(X), let P be piecewise-linear interpolation onto V_N (‖P‖ = 1), and let B = PA|_{V_N}. Suppose:
- ‖(I − B)⁻¹‖ ≤ K_B,
- ‖PA‖ ≤ α,
- ‖(I − P)A‖ ≤ ε, with θ := ε(1 + K_B α) < 1.

Then I − A is invertible, and ‖(I − A)⁻¹‖ ≤ (1 + K_B α)/(1 − θ).

*Proof.* (I − PA)u = g is solved by u = g + v, where v ∈ V_N satisfies (I − B)v = PAg. So ‖(I − PA)⁻¹‖ ≤ 1 + K_B α. Write I − A = (I − PA)(I − (I − PA)⁻¹(I − P)A). The second factor is a Neumann series with ratio at most θ. ∎

With M_N's Jacobian J_N: if ‖B − (I + J_N)‖ ≤ η, then K_B ≤ K_N/(1 − K_Nη), where K_N = ‖J_N⁻¹‖. η is the Jacobian analogue of Theorem F's defect.

## 5. Where the numbers stand (float, not rigorous)

**Norm.** We use max(‖Π‖_∞, κ‖X‖_∞). Without the κ weight the X rows are 10 times larger and nothing closes (condition about 6).

At (0.5, 0.1), K = 40:

| | N = 32 | N = 64 |
|---|---|---|
| K_N (scaled) | 19.42 | 19.42 |
| ‖A_N‖ (scaled) | 1.394 | 1.394 |
| ε needed for θ < 1 | < 0.0356 | < 0.0356 |
| ε estimated with the 64-node Jacobian | 0.024 | — |
| ε estimated with the 128-node Jacobian | 0.057 | 0.036 |

`ba2_eps.py` estimates ε by applying I − P_N to A on a finer grid. The estimate rises with the fine grid, so it is a lower bound.

**The obstruction we see.** ε does not shrink like dp. From 32 to 64 it falls only by about 2^{−0.65}. The worst rows are the Π rows next to the switch between anchored and through-zero paths (rows 10 and 117 of 128). The entries there are spread thin over many columns, with none above 0.0045. The likely cause is non-smooth p-dependence of DT·u near the switch p_s, where Δ(±2) = 0, the anchored layer shrinks and m₀ meets the edge. A term like |p − p_s|^γ with γ < 1 would give ε ~ dp^γ.

**Consequences.**
- On a uniform grid, Lemma Q would need roughly N ≈ 200–256 nodes. F takes 120 s at 128 nodes, so this is feasible.
- Alternatively, refine the grid only around p_s. Or split off the switch region and bound it analytically: what is needed there is the exponent γ and a constant.
- If θ ≈ 0.5, the bound is about 2(1 + K_Bα) ≈ 56. Corollary F′'s distance would be about 2·56·δ_scaled ≈ 2 × 10⁻⁴ with δ_scaled = 1.9 × 10⁻⁶ (Theorem F, 32/40).

## 6. What is left for a certified bound

1. **Restate Corollary F′** in the two-norm form of §1. Slope invariance of N on the cone is the new hypothesis.
2. **A rigorous ε.** Bound the modulus of continuity in p of DT·u per unit ‖u‖, with the switch region treated separately (§5), plus the transport term (§3, at most 3 × 10⁻⁴).
3. **A rigorous η** = ‖PA|_{V_N} − (I + J_N)‖. This is the Jacobian version of Theorem F; r14_enc.py's duals already carry the gradient.
4. **K_N and ‖A_N‖ in interval arithmetic.** These are routine from the Krawczyk data.

## Files

- `ba1_tail.py`: J₃₂, J₆₄ and the cross-grid comparison.
- `ba2_eps.py`: the ε estimates and the Lemma Q condition.
- `ba3_j128.py`: the 128/40 Newton solve. The residual is 3.5 × 10⁻¹⁵ and the kinds are 9 l, 110 t, 9 h. Outputs `x_128_40.npy` and `J128_40.npy`.
- `ba4_transport.py`: the anchored transport coefficient a(p).
