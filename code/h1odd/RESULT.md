# The conditional argument (Theorem H of the open-problems note) on the odd subspace: result

**Verdict: the closing inequality closes on the odd subspace, with a margin of about 7.** The discrete inverse bound K_N^odd ≤ 3.622 is **certified** (interval arithmetic, 64/160, w = 1/4). ε, α and η are float values, as in the note. With K_N^odd the largest ε that closes (η 0.01, α 1.2, Z2 20) is **0.1315**. The kernel value ε^odd = 0.01899 sits below that, and so does the full-space ε = 0.019, which is an upper bound because odd functions form a subspace. The margin is 6.92.

What this does not change: the remaining hypotheses (H0)–(H6) are still float hypotheses, so Theorem H stays conditional. What it does change: (H1) at the 64-node P is no longer the bottleneck. The threshold can be raised from 0.015 to, say, 0.05. The float value 0.019 is then 2.6× inside that threshold, and 6.9× inside the largest value that still closes.

The scripts and outputs are in this folder.

## 1. Symmetry checks: all pass

Scripts: `s1_sym.py`, `s1b_paths.py`. Outputs: `s1_sym.json`, `s1b_paths.json`.

- **Fixed points are odd.** The certified centres are odd to rounding: 32/40 has |Π+RΠ| 2.3e-16 and |X+RX| 3.3e-16; 64/160 has 2.8e-16 and 2.2e-16. Path kinds mirror (`lll t… hhh`), and the frozen integer path structure of node j mirrors that of node n−1−j on both grids, with 0 mismatches. (The flag `path_structure_mirrors: false` in `s1_sym.json` is a sorting artefact, superseded by `s1b_paths.json`.)
- **T_N commutes with R.** The deviations |F(Rx) − R F(x)| are ≤ 2e-16, and |J(Rx) − R J(x) R| ≤ 7e-15. These hold at the fixed point and at random non-odd points of amplitude 1e-6 and 1e-4, on 32/40 and 64/160.
- **The exact fixed point x\* is odd.** x\* is the unique fixed point in the Krawczyk box X0 (radius 1e-10). Rx\* lies within r_final + |Rx̄ − x̄| = 3.27e-11 < 1e-10 of x̄, so Rx\* = x\* (`s5_kn_odd_64_160.json`, `xstar_odd_argument`). The same holds on 32/40: 6.8e-12 < 1e-9.
- **P preserves oddness.** The 64 nodes are symmetric and there is no node at 0; P of an odd function is odd to 6.7e-16.
- **J_0 commutes with R**, using the kernels of `cont.py`. k_{−p}(−e) = k_p(e) to 5e-10 (the ODE tolerance) at p = 0.3, 0.7123, 0.97. The anchor point masses swap (e=+1 ↔ e=−1) to 1.3e-11. B_N (built from the kernels) commutes with R to 2e-9 (quadrature error). So B = (I−B_N)^{-1}PJ_0 and A = I + B preserve oddness.

## 2. Constants (w = 1/4, norm max(‖Π‖, w‖X‖), the same convention as r16_shrink.bounds)

| Constant | full, float | full, certified | odd, float | odd, certified | script |
|---|---|---|---|---|---|
| K_N, 64/160 | 14.181 | 16.79 (reproduced 16.7896) | 3.549 | **3.622** | s2_kn_float, s5_kn_odd_cert |
| K_N, 32/40 | 14.180 | 14.21 (reproduced 14.209) | 3.542 | 3.543 | same |
| K_N, 64/40 | 14.180 | – | 3.551 | – | s2 |
| α = ‖DT_N‖_w (64/160) | 1.1239 | – | 1.1171 | – | s2 |
| α = ‖PJ_0‖_w (kernels, 64 nodes) | 1.1239 | – | 1.1238 | – | s3_eps_odd |
| η = ‖B_N − DT_N‖_w | 0.0029 | – | 0.0027 | – | s3 |
| ε = ‖(I−P)J_0‖_w, 64-node P | 0.01900 | – | 0.01899 | – | s3 |
| leading eigenvalue modulus of DT_N | – | – | 0.525 (even part: 0.898) | – | s2 |

Notes on the constants:

- The full-space K_N equals the even-subspace value to 1e-14 (14.1814), so the large constant is entirely the even mode.
- The odd restriction does **not** reduce ε. The jump-carrying edges ρ(p±1) of a row are not mirror images of each other for p ≠ 0, so an odd u can still alternate in sign at both edges. The ε columns reproduce `eps.py` exactly at every sample: max cell (62, t=½) gives 0.01856 for Π and 0.01900 for X.
- ε is sampled at t = ¼, ½, ¾ in every cell with p > 0; by R-symmetry the rows at −p are identical.

The certified bound K_N^odd ≤ 3.6220 comes from Krawczyk at r0 = 1e-10 (ratio 0.765), then 10 shrink steps to r = 3.27e-11. The odd restriction is L J(X) Q, formed by interval subtraction J[i,pos] − J[i,mir]. Then ‖A‖_w = 3.5487 and ‖I − A Jo‖_w = 0.0202. On the unshrunk box X0 the bound is already 3.806. The run took 893 s.

## 3. Closing inequality

Script: `s4_close.py`, with close() copied from theorem_h.py and exact fractions; ‖δ‖_w = 4.75e-6. Output: `s4_close.json`.

| K_N | Z2 | ε_max (η .01, α 1.2) | at ε = 0.019: θ, K_B, K_c | r-interval | margin ε_max/0.019 |
|---|---|---|---|---|---|
| 16.79 full, certified | 20 | 0.0163 | 0.479, 20.18, 48.4 | does not close | 0.86 |
| 16.79 full, certified | 10 | 0.0200 | same | [6.2e-4, 1.5e-3] | 1.05 |
| **3.622 odd, certified** | **20** | **0.1315** | **0.105, 3.758, 6.15** | **[3.3e-5, 1.45e-2]** | **6.92** |
| 3.622 odd, certified | 10 | 0.1394 | same | [3.3e-5, 2.9e-2] | 7.34 |

At ε = 0.019, η 0.01 and α 1.2, the largest Z2 that closes is 2228 on the odd subspace, against 12.2 on the full space. With all-float odd values (ε .019, η .0027, α 1.124) we get θ = 0.097, K_c = 5.66 and ε_max = 0.144. The note's r = 6e-4 lies inside the interval. A smaller r, down to about 1e-4, would also do and would relax (H4)–(H6).

## 4. Breaking attempts: every step carries over; three need a stated argument

1. **Equivariance of the continuous T** (needed everywhere). The argument needs a lemma that T(Ru) = R T(u). Under p, m, r → −p, −m, −r: W, G and Δ change sign, D is invariant, tz ↔ tz, hi ↔ lo, λ is invariant, Π_u and X_u are odd, and Π̄, X̄ and κp are odd. The checks above are float evidence for it, not a proof. It is easy to write.
2. **Exact oddness of u_N; the even mode of δ.** The note's u_N interpolates the float centre r13_x_32_40.npy, which is odd only to 3.3e-16. So δ = T(u_N) − u_N has a nonzero (tiny) even part, and 𝒰 is not R-invariant. Fix: define u_N from the exactly odd centre `xodd_32_40.npy` (not in this archive) (positive-node values plus their exact negatives; change ≤ 3.3e-16, inside the Theorem E box). The defect certificate has been **re-run there** (`s6_defect_xodd.log`; r14_enc, r15_between and r16_switch copied). The maxima are unchanged at 1.88150e-6 (Π) and 1.88148e-5 (X), both switch cells certify (41/41 points each), and the switch points are now exactly symmetric (±0.8612923042). With this, δ is exactly odd.
3. **The discrete inverse in Lemma Q.** η must compare B_N with an R-equivariant element of the generalized Jacobian of T_N at x\*. Such an element exists: take a Clarke element D′ and average it with R D′ R. This works because x\* is odd and the Clarke set is conjugation-invariant and convex, and the interval enclosure J(X) contains it. The certificate bounds (L J Q)^{-1} for every J in J(X), so it covers this element. The odd nodal vectors with the sup norm are isometric to V_N^odd.

The other steps carry over by restriction to Y_odd = {u : u(−p) = −u(p)}, a closed subspace:

- **𝒰.** 𝒰_odd = 𝒰 ∩ Y_odd is convex and compact (Lemma G0).
- **(G1) / Prop. C.** Restriction.
- **(G2).** A = I + B on Y_odd, with B of finite rank and odd-preserving, so A is Fredholm of index 0 there. Z1 ≤ θ_odd = 0.105 < 1 gives A(I−J_0) invertible on Y_odd. Injectivity is needed only on Y_odd, because N(u) − u ∈ Y_odd.
- **(G3a).** The same inequality with K_c^odd.
- **(G3b), (H3)–(H6).** Uniform bounds over 𝒰_odd ⊂ 𝒰 are implied by the stated ones, so nothing new is needed.
- **(H0)–(H2).** The odd norms are ≤ the full norms.
- **Conclusion.** u\* is an odd fixed point. The theorem should say so.
- **Uniqueness.** (G4) is not claimed anyway. Any future uniqueness would hold only within 𝒰_odd.

Nothing found that breaks the argument.
