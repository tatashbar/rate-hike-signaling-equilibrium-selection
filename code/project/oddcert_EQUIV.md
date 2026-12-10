# T_N commutes with the reflection, and its certified fixed point is odd (proof)

This is the part of the certificate that was taken as given before. It is proved here for the map that the paper's certificates actually use: M_N of code/project/r13_disc.py (batch points) and code/dgt1/node_disc.py (node points). The proof is in exact real arithmetic. The interval code encloses that exact map.

## Setting
- **Nodes.** p_j = −P̄ + j·dp with dp = 2P̄/(n−1), so p_{n−1−j} = −p_j exactly.
- **Unknowns.** x = (Π_j, X_j); Π and X denote their piecewise-linear interpolants.
- **Reflection.** (Rx)_j = −x_{n−1−j}. Because the grid is symmetric, the interpolant of Rx is y ↦ −Π(−y), and the cell slopes satisfy sl_c(RΠ) = sl_{n−2−c}(Π).
- **The map.** T_N(x)_j = q·Lin_j(x) + (1−q)·Stage_j(Π). Here Lin is Π̄ = W̄Π and X̄ = W̄X, with Π_c = βΠ̄ + κ(X̄ + σΠ̄ + p) and X_c = X̄ + σΠ̄ + p. Stage_j is the D1 stage play at prior p_j.
- **Frozen data κ.** These are the integer step counts κ_j of the through-zero paths, fixed when T_N is first evaluated (at the Newton starting point, as cert_all.py does), and the side of m0 recorded with them. T_N^κ is the map with these data.

**Proposition.** Suppose κ is mirror-symmetric: κ_{n−1−j} = κ_j, with the recorded side of m0 reversed. Let 𝒟 be the open set where every branch condition of T_N^κ holds strictly: the path kind at each node, the sign of Δ along each path, the implicit-Euler root in (1/2, 1) (or below λ_c at node play), and for node play D(m0) > 1. Then 𝒟 is R-invariant and T_N^κ(Rx) = R T_N^κ(x) on 𝒟.

**Proof.**
1. **Linear part.** Π̄_j = (1/2ρ)∫_{ρ(p_j−1)}^{ρ(p_j+1)} Π(y)dy. Substituting y → −y gives Π̄_{n−1−j}(RΠ) = −Π̄_j(Π), and the same holds for X̄. The constant terms are κp and p, and p_{n−1−j} = −p_j. So Lin(Rx) = R Lin(x).
2. **Windows.** Take the prior −p, signal −m, and RΠ. The code's m ≤ 0 formula gives σ'_c(−m) = clip((−p_c/ρ − p − m + 1)/(2 − m)), which is the m ≥ 0 argument at cell n−1−c, because p_{n−1−c} = −p_c. Hence seg'_c = seg_{n−2−c}. Together with sl'_c = sl_{n−2−c}, this gives W'(−m) = W(m). Then:
   - G'(−m) = −Π((m−1+p)ρ) − W(m)(2−m)ρ/2 = −G(m);
   - D'(−m) = D(m);
   - Δ'_l(−m) = −Δ_l(m).
3. **Kinds.** d2' = 1 − G'(2)·β/κ = −dm2 and dm2' = −d2. So the kind tz maps to tz, hi maps to lo, and node maps to node. The zero of Δ_l moves to −m0.
4. **Paths.** A through-zero path at the mirrored node uses the counts κ_{n−1−j} = κ_j, with sides swapped. Its nodes are the mirror images, and its step sizes |h| and trapezoid weights are the same. Anchored paths are (2s→0→−2s) with Kh steps each, mirrored. Node-play paths use the grid −2 + ih with h = 4/(2K+1), which is symmetric, and the last-node weights depend on the distance to m0, which is mirrored.
5. **Euler steps and sums.** Each implicit-Euler step solves λ_{k+1} − λ_k − A_{k+1}Φ(λ_{k+1}, D_{k+1}) = 0, with A = H/|Δ_l| and D unchanged. Its root is unique where g_λ ≥ 1, so the λ sequence is the same. The density factor (2 − m·side)/4 is unchanged and Δ_l changes sign, so both stage sums change sign: Stage_{n−1−j}(RΠ) = −Stage_j(Π).
6. **Domain.** Every branch condition is mapped to its mirror image, so 𝒟 is R-invariant. ∎

**Corollary (oddness and commutation at the certified point).** Let Krawczyk certify a unique fixed point x* of T_N^κ in the box X = x̄ ± r, with |x* − x̄| ≤ ℓ. Then |Rx* − x̄| ≤ |x* − Rx̄| ≤ ℓ + |x̄ − Rx̄|. If this is below r, then Rx* ∈ X. Since Rx* is also a fixed point, Rx* = x*. Differentiating T∘R = R∘T at x* gives DT(x*)R = R DT(x*). So the odd and even subspaces are invariant, and their blocks are L_o DT Q_o and L_e DT Q_e.

## What is checked by machine (oddcert2.py, every one of the 19 points)
- **Krawczyk.** Re-run with counts frozen exactly as in cert_all.py. It passes at every point, and ℓ + |x̄ − Rx̄| < r.
- **Symmetric data, rigorous.** The interval enclosures of p_j and −p_{n−1−j} overlap, as do those of W̄_{j,c} and W̄_{n−1−j,n−1−c}. The kind string is its own mirror (l↔h, t, n). The frozen counts are symmetric with the side of m0 reversed.
- **Implementation test, floating point.** At random non-odd points near x̄, |T(Rx) − R T(x)| ≤ 4e-16. This checks that the code computes the map in the Proposition.

The earlier ODDCERT run froze counts at the centre. That is a different map at (0.5, 0.95), (0.7, 0.7) and (0.7, 0.95), where cert_all_centre.json shows that Krawczyk fails. The numbers in ODDCERT2.md use the paper's freezing and replace the earlier ones. They differ by at most 0.003.
