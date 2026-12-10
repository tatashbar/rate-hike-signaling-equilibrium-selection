> Note for the archive: in this copy the scripts live in `code/qm/` and import the unchanged engines from `code/gapeq/`; they put both folders on `sys.path` themselves, so they run with `python3 -I` from any folder. Paths `gap-eq/code/` below mean `code/gapeq/`. At the two switch priors of each fixed point for q > q_M the equilibrium property is part (e) of Theorem N of the paper, as for Proposition gapB of the companion.

# QM: RESULT Theorem 7 at $q_M$ (calibration $B=(0.8,0.5,1)$, $n=5$), certified, and a certified branch over $[q_M,0.1477826]$

## 0. Summary

1. **Theorem QM [Proved; Certified, `qm_boot.out`].** At calibration $B$, $n=5$, let $\Pi_M=\psi_Mp$ with $\psi_M=\tfrac5{198}$, $D_M=\tfrac9{10}$ and $q_M=0.12704374689$. For every $q\in[q_M,q_M+\varepsilon]$ with $\varepsilon=2.1006\times10^{-4}$, $S_q$ has exactly one fixed point $\Pi_q$ in $\mathcal B_M=\{\|P-\Pi_M\|_X\le10^{-4},\ \|P''\|\le\tfrac3{500}\}$.
2. The contraction constant is $\theta\le0.77168$, and the invariance test reads $\theta r+(q-q_M)(\psi_c-\psi_u)\le9.99999\times10^{-5}\le r$. We also have $\sup\|S_q(P)''\|\le0.004894\le M$.
3. NL holds on $\mathcal B_M$, by the caps $r<\psi_M$ and $r<0.3793\,\psi_M$ ($G'>0$). The branch is Lipschitz, with $\|\Pi_q-\Pi_{q'}\|_X\le0.5887|q-q'|$ and $\Pi_{q_M}=\Pi_M$, and it gives exact stationary MPBE with D1 stage play. This is RESULT Thm 7 at $B$, $n=5$, with (H1)–(H2) replaced by certified rows.
4. **New ingredients.**
   - The anchored engine, run on the band $\Dl\in D_M\pm br$, with $l^*$ of Lemma L now a parameter ($l^*=0.9009<\lambda^*(0.9)$).
   - Lemma REF with a *virtual* linear reference beyond $\bar P$, so the condition $d_{0,\max}=0$ at $\Pi_M$ is harmless. Its BOUND2 data at $D_M$ come from `qm_b2`.
   - The $G'>0$ cap at $D_M$.
5. **Theorem C [Proved; Certified, `qm_glue.out`].** Chaining 192 continuation steps around exact linear base points $\psi_jp$ ($D_j\in(0.9,0.91947]$), each with an exact defect bound, gives one continuous branch $q\mapsto\Pi_q$ of fixed points with NL, starting at $\Pi_M$, on $q\in[q_M,0.1477826]$. That is 22.0% of the gap $\bar q-q_M=0.0942$.
6. **Comparison.** $\varepsilon=2.1\times10^{-4}$ is about 34 times the certified intervals around $q_N(0.4)$ ($6.2\times10^{-6}$) and $q_N(0.6)$ ($5.8\times10^{-6}$), and $0.22\%$ of the gap. The chained branch has length $0.02074$ (99 times $\varepsilon$).
7. The binding term is the anchored REF second-order term $\rho\kappa|c|\,a^2r\,\mathrm{TV2}$. Here $\mathrm{TV2}\approx2.8$–$4.1\times10^3$ grows with $D$, so the step shrinks from $1.5\times10^{-4}$ to $8.3\times10^{-5}$ in $q$.
8. **[Open].** The branch does not yet reach $q_N(0.4)=0.16472$ (missing: about $0.0169$ (about 240 more steps) in $q$, at the same cost of about 40 s of `qm_b2` per step). (H1′)/$C^{1,1}$ in $q$ ($K_3$, $X_2$) is not redone on these balls.
9. **Status.** All new numbers come from outward-rounded interval code (l4_rig, mpmath `iv`, `Fraction`). The proofs are below, and every script writes a `.out`.
10. **Files.** `code/qm_core.py`, `qm_b2.py`, `qm_anch.py`, `qm_boot.py`, `qm_chain.py`, `qm_glue.py` and their `.out`/`.json`.

---

## 1. Files and reproduction

All scripts are in `code/qm/`. Each writes a `.out`, and each run takes under 30 min.

```
python3 -B qm_b2.py 9/10 0.05 150 1e-3 DM          # 71 s   qm_b2_DM.out/.json    BOUND2 data at D_M, virtual priors
python3 -B qm_anch.py 1e-5 2e-4,4e-4,6e-4,1e-3     # 210 s  qm_anch_1e-5.out/.json  engine on B_M(r)
python3 -B qm_anch.py 3e-5 6e-4,1.2e-3,1.8e-3,3e-3 # 220 s
python3 -B qm_anch.py 1e-4 2e-3,4e-3,6e-3,1e-2     # 235 s
python3 -B qm_anch.py 2e-4 4e-3,8e-3,1.2e-2,2e-2   # 240 s
python3 -B qm_boot.py 1e-5 3e-5 1e-4 2e-4          # 1 s    qm_boot.out/.json      Theorem QM
python3 -B qm_chain.py 9/10 681/5000000 24 8                 # 22 min  qm_chain_9_10.*
python3 -B qm_chain.py 564543/625000 149/1250000 24 8        # 22 min  qm_chain_564543_625000.*
python3 -B qm_chain.py 566331/625000 1063/10000000 24 8      # 23 min  qm_chain_566331_625000.*
python3 -B qm_chain.py 1135851/1250000 481/5000000 24 8      # 22 min  qm_chain_1135851_1250000.*
python3 -B qm_chain.py 1138737/1250000 971/10000000 24 8      # 21 min  qm_chain_1138737_1250000.*
python3 -B qm_chain.py 22833/25000 227/2500000 24 8            # 21 min  qm_chain_22833_25000.*
python3 -B qm_chain.py 572187/625000 213/2500000 24 8          # 21 min  qm_chain_572187_625000.*
python3 -B qm_chain.py 114693/125000 803/10000000 24 8         # 22 min  qm_chain_114693_125000.*
python3 -B qm_glue.py                              # 1 s    qm_glue.out             Theorem C
```

The four `qm_chain` runs of each batch are independent: each starts at an exact rational $D$ where the previous one ends, and `qm_glue` checks the joins. The `qm_anch` M-lists are written as Fractions in the `.out` (for example `3/500`).

Trust base: as `CLOSE45.md`, namely binary64 with the outward rounding of `l4_rig`, mpmath interval $+,-,\times,\div,\sqrt{}$, and `Fraction`. All upstream engines are imported **unchanged**:
- `l4_b3_core.anchored_cell`, `Envelope` and `CalibD`;
- `l5_sliver.layer_tv`;
- the `l4_b2_core` profile routines;
- `hp_common` (`Band`, `TZ3`, `load('0.4')`, used only for the calibration constants, $C_W$, $N_c$ and $N_{c2}$).

`l5_sliver.layer_constants`/`sliver_cell` and the BOUND2 cell loop of `l4_b2_cert` are **copied** (`qm_core`, `qm_b2`), with the two changes stated in Lemmas L\* and V. Per-row closures in `qm_boot`/`qm_chain` bind their data by default arguments, so the `f9_x2` late-binding bug (H1PROPER §8) cannot occur.

## 2. Set-up

Units, calibration and notation are as in RESULT §0 and `BOUND3`/`LEMMAS`:
- $s=0.8$, $\rho=0.5$, $\beta=0.99$, $\kappa=0.1$, $\sigma=1$, $\bar P=0.8$;
- $a=\frac\beta\kappa\bar P=7.92$ and $b=\frac\beta\kappa s\rho=3.96$, so $2b=a$;
- $X$ is the odd $C^1$ functions with $\|h\|_X=\|h'\|_\infty$, and $S_q=q\Pi_c+(1-q)\Pi_u$.

Linear branch: for $D\in(s,1)$,
$$\psi(D)=\frac{\kappa(D-s)}{\beta\rho s},\quad k=\frac{D-s}{s(1-D)},\quad R=\lambda^*(D),\quad \psi_u=\beta\rho R\psi,\quad \psi_c=(1+\beta+\sigma\kappa)\rho\psi-\beta\rho^2\psi+\kappa,\quad q(D)=\frac{\psi-\psi_u}{\psi_c-\psi_u}.$$
At $D_M=1-\rho(1-s)=\frac9{10}$ this gives:
- $\psi_M=\frac5{198}$ and $k\bar P=1$;
- $R=0.9154759474$;
- $\psi_c-\psi_u=0.1086954395$;
- $q_M=q(D_M)=0.12704374689$.

The defect is exact: $S_q(\Pi_M)-\Pi_M=(q-q_M)(\psi_c-\psi_u)p$ (`hp_qm` (b), [Proved]).

**Lemma B (band, anchored range) [Proved; `hp_qm` (c),(d)].** Let $P$ satisfy $\|P-\psi p\|_X\le r$, where $\psi=\psi(D)$.
- Every field of $P$ has $\Dl\in[D-br,D+br]$.
- At a prior $p$ anchored for $P$, the anchor value satisfies $A_0\le(1-D)d_0^{\rm base}(p)_++ar$, where $d_0^{\rm base}(p)=kp-1$, so $d^{\rm base}_{0}\le d_{0,\max}=k\bar P-1$.
- At $D_M$ we have $d_{0,\max}=0$, so $A_0\in(0,ar]$.

*Proof.* $\Delta_{P,p}-\Delta_{\psi p,p}=-\frac\beta\kappa W_p(P-\psi p)$, which has sup at most $ar$ and slope at most $br$ (RESULT Lemma 2(c), LEMMAS REF proof). The linear field is $\Delta_{\psi p,p}(m)=(1-D)m-\frac\beta\kappa\psi\rho p$ (F2). $\square$

## 3. The anchored engine on the $D_M$ band

**Lemma L\* (Lemma L with a free $l^*$) [Proved].** CLOSE45 Lemma L holds verbatim for every $l^*\in(\tfrac12,\lambda^*(D_-))$, with
$$K_x=\min\big(8m^*,(2l^*-1)^2\big),\qquad m^*=\min_{[1/2,l^*]}(R-v)(v-r_2)\ \text{at}\ D_-.$$

*Proof.* In CLOSE45, $l^*$ enters only in the proof of (b): $x^2\ge\min(8m^*\sigma,(2l^*-1)^2)\ge K_x\sigma$, by integrating $d(x^2)/d\sigma=8(R-\Lambda)(\Lambda-r_2)$ while $\Lambda\le l^*$. This needs $m^*>0$, that is $l^*<R(D_-)=\lambda^*(D_-)$, and nothing else. The hard-coded value $l^*=0.932$ would violate this on the $D_M$ band, since $\lambda^*(0.9)=0.9155$. $\square$

`qm_core.best_lstar` picks $l^*$ on a grid to maximise $K_x$; any admissible choice is valid. For example, $l^*=0.900875$ at $r=10^{-4}$. `qm_core.qm_sliver_cell` is `l5_sliver.sliver_cell` with $l^*$ passed in, and `qm_core.QBall` carries the band $[D_-,D_+]$ as the attributes `anchored_cell`/`Envelope` read. The engine (BOUND3 Prop. 4, CLOSE45 Prop. S) is otherwise unchanged. Its hypotheses are a band of $\Dl$ and an anchor-value cell, and neither refers to a gap point $f$.

**Lemma V (virtual reference for Lemma REF) [Proved].** Let $\|P-\psi p\|_X\le r$, and let $p$ be anchored for $P$ with anchor value $A_0$ (anchored at $m=-1$, LEMMAS convention). Put
$$\mathrm{ref}(m)=(1-D)(m+1)+A_0,\qquad d_0=A_0/(1-D).$$
Then $H=\Delta_{P,p}-\mathrm{ref}$ satisfies $H(-1)=0$, $|H'|\le br$ and $|H|\le2br=ar$. So $H/(ar)$ lies in the mix2 envelope $(1,b/a)$, and Lemma AN holds with BOUND2 data $N_{1,\rm ref},N_2,N_3$ of the *linear field of slope $1-D$ and offset $d_0$*. This holds even when $d_0>d_{0,\max}$, that is, when ref is the field of no reachable prior.

*Proof.* The bounds on $H$ follow as in LEMMAS REF (shifted case), with $H'=D-\Dl_P$ and $|\Dl_P-D|\le br$ (Lemma B). On the segment from ref to $\Delta_{P,p}$ the anchor value is constantly $A_0$ and $\Dl$ stays in the band, so the engine cell of $A_0$ applies along it.

The BOUND2 kernel quantities of the linear anchored field are explicit integrals of $\hat f$ against the stationary profile $\Lambda_D$ at offset $d_0$ (BOUND2 Lemmas 1–5). They depend on $(D,d_0)$ only. The constraint $d_0\le k\bar P-1$ in `l4_b2_core.Calib` only says that $m_0=kp$ for some reachable $p$, and the integrals never use it. Note that LEMMAS REF needed $A_0\le(1-D_L)d_{0,\max}$ only to read ref as $\Delta_{\Pi_L,p'}$. $\square$

**Certified data.**
- `qm_b2_DM.out` (the $D_M$ data, $d_0\le0.05$, so it covers $r\le6.3\times10^{-4}$):
  - $B^*\le0.07439695$ (the stationary value is $0.07247878$);
  - $\max N_{1,\rm ref}\le0.9154762199$, $\max t_1\le1.521\times10^{-9}$, $\max N_3\le3.058\times10^{-8}$;
  - negative mass at most $1.363\times10^{-7}$.
- `qm_anch_1e-4.out` (the engine on $\Dl\in0.9\pm3.96\times10^{-4}$, $A_0\in(0,7.92\times10^{-4}]$, sliver plus 51 cells, all ok):
  - $\mathrm{TV0}\le1.46056$, $\mathrm{TV1}\le326.437$, $\mathrm{TV2}^{\rm mix2}\le2830.33$;
  - $\mathrm{TV1}^{gt}\le0.35478$ at $M=\frac3{500}$.

The maxima sit in the sliver and decrease for $A_0\gtrsim10^{-4}$.

## 4. The caps

**Lemma G ($G'>0$ cap) [Proved].** Let $\|P-\psi p\|_X\le r$ with
$$r<r_G(\psi):=\frac{(1+\sigma\kappa)-\beta\rho}{1+\sigma\kappa+\beta\rho}\,\psi .$$
Then $G_p'>0$ at every prior and type. At $D_M$, $r_G=0.379310\,\psi_M=0.0095785$.

*Proof.* As for the cap of `f9_x2.py` (F95.md), with $p_{\min}=p_{\max}=\psi$:
- $G_p'=\partial_mW_p(X+\sigma P)$, and by Prop. PC $(X+\sigma P)'=((1+\sigma\kappa)P'-\beta\rho\,\E P'(\rho(p+e)))/\kappa$ (RESULT §2, after Corollary 2′).
- $P'\ge\psi-r$ and $|\E P'(\rho(p+e))|\le\psi+r$.
- So $(X+\sigma P)'\ge((1+\sigma\kappa)(\psi-r)-\beta\rho(\psi+r))/\kappa=:g_{\min}$, and $g_{\min}>0$ exactly when $r<r_G(\psi)$.
- By RESULT Lemma 2(c) with $F=(X+\sigma P)(\rho(p+\cdot))$, $G_p'\ge s\rho\,g_{\min}>0$.

The bound is independent of $D$, so it holds at $D_M$, where the earlier caps were never evaluated. $\square$

**NL cap [Proved, same source].** We need $r<\min(\psi_s-\psi,\psi)$. At $D_M$, $\psi_s=\frac5{99}=2\psi_M$, so the cap is $r<\psi_M=0.02525$.

Both caps concern $P$ only and not $q$. They hold with large margin for every $r\le10^{-4}$ used here.

## 5. Theorem QM: RESULT Theorem 7 at $q_M$

**Rows on $\mathcal B_M(r,M)$.** Each row is affine in $q$ and evaluated as $N+q(N_c-N)$ with $q$ an interval.
- *Through-zero priors:* $N^U_{tz}$ and $S^U_{2,tz}$ from TZ1′/TZ3 on $\Dl\in D_M\pm br$, with $|c|=\frac\beta\kappa\psi_M$ and $\varepsilon_g=\frac\beta\kappa r$. The formulas are those of `hp_qm.rows` [Certified].
- *Anchored priors:* by Lemmas B, L\*, V, Lemma AN and BOUND3 Prop. 4,
$$T_{an}=\min(N_{1,\rm ref}+r\,\mathrm{TV1},\mathrm{TV0}),\qquad e_1(A,B)=\frac{AN_3+BN_2}{1-D_M}+a\,r\,\mathrm{TV2}^{\rm mix2}A,$$
$$N^U_{an}=\beta\rho T_{an}+\rho\kappa|c|\,e_1(a,b)+\rho\kappa\,\mathrm{TV1}\,\varepsilon_g,$$
$$S^U_{2,an}(M)=\rho^2\big(\beta T_{an}M+\kappa(c^2e_1(1,0)+2|c|e_1(\varepsilon_g,bM)+\mathrm{TV1}^{gt}\varepsilon_g)\big).$$
  The BOUND2 data are the $d_0$ cells covering $d_0\le ar/(1-D_M)$.
- Then
$$\theta(Q)=\sup_{q\in Q}\big[qN_c+(1-q)\max(N^U_{tz},N^U_{an})\big],\qquad S_2(Q)=\sup_{q\in Q}\big[qN_{c2}M+(1-q)\max(S^U_{2,tz},S^U_{2,an})\big].$$
  Here $N_c\le0.9599377$ and $N_{c2}\le0.50123442$ are $P$- and $q$-free (`l4_b2_cert_0.4.out`).

**Theorem QM [Proved; Certified, `qm_boot.out`].** Let $Q=[q_M,q_M+\varepsilon]$, $r=10^{-4}$, $M=\frac3{500}$ and $\varepsilon=\frac{10502963}{5\times10^{10}}=2.1006\times10^{-4}$. Then:
1. $\theta(Q)\le0.77167494<1$, with $N^U_{tz}\le0.61433$, $N^U_{an}\le0.74422$ and $T_{an}\le0.94812$.
2. $\theta(Q)r+\eta(Q)\le9.9999978\times10^{-5}\le r$, where $\eta(q)=(q-q_M)(\psi_c-\psi_u)$ exactly.
3. $S_2(Q)\le0.00489348\le M$.
4. $r<r_G(\psi_M)$ and $r<\psi_M$.

Consequently, for every $q\in Q$:
- (i) $S_q$ has exactly one fixed point $\Pi_q$ in $\mathcal B_M(r,M)$, and $\Pi_{q_M}=\Pi_M$.
- (ii) $\|\Pi_q-\Pi_{q'}\|_X\le D_{\mathcal B}|q-q'|/(1-\theta)\le0.58867|q-q'|$. Here
$$D_{\mathcal B}=\sup_{\mathcal B_M}\|(\Pi_c-\Pi_u)[P]'\|\le\big[(1+\beta+\sigma\kappa)\rho(\psi_M+r)-\beta\rho^2(\psi_M-r)+\kappa\big]+\kappa\rho\,T_{\max}\tfrac\beta\kappa(\psi_M+r)\le0.13441$$
  (H1PROPER §6).
- (iii) NL holds at every prior and type, and the profile of Theorem 3 built on $\Pi_q$ is an exact stationary MPBE with D1 stage play in which no hike backfires. Hypothesis (R) holds because $\Pi_q\in W^{2,\infty}$ (RESULT §2).

*Proof.*
- $\mathcal B_M(r,M)$ is convex and complete for $\|\cdot\|_X$.
- By the mean-value form of the rows (BOUND4/F95 bootstrap, as in H1PROPER Theorem 7′(i)), $\|S_q(P_1)-S_q(P_0)\|_X\le\theta(Q)\|P_1-P_0\|_X$ on the ball.
- Invariance: $\|S_q(P)-\Pi_M\|_X\le\theta r+\|S_q(\Pi_M)-\Pi_M\|_X\le\theta r+\eta(q)\le r$, and $\|S_q(P)''\|\le S_2(Q)\le M$.
- The uniform contraction principle in $q$ gives (i) and (ii). For (ii) we use $S_q-S_{q'}=(q-q')(\Pi_c-\Pi_u)$.
- (iii) follows from the caps (Lemma G and NL) and the argument of BOUND4/CLOSE45/F95, whose hypotheses concern only the ball.
- At $q=q_M$ the exact fixed point $\Pi_M$ lies in the ball, so by uniqueness it is $\Pi_{q_M}$. $\square$

This proves RESULT Theorem 7 at $B$, $n=5$, with (H1)–(H2) replaced by the certified rows. The only (H1)-type input used is the X-Lipschitz bound $\theta$ on the ball. The local branch is unique near $\Pi_M$, continuous, and Lipschitz in $q$.

**Scan over $(r,M)$** (`qm_boot.out`; "—" means $\theta(q_M)\ge1$ or $S_2(q_M)>M$):

| $r$ | $M$ | $N^U_{tz}$ | $N^U_{an}$ | $\theta(Q)$ | $\varepsilon$ |
|---|---|---|---|---|---|
| $10^{-5}$ | $\frac3{5000}$ | 0.59214 | 0.51464 | 0.63888 | $3.322\times10^{-5}$ |
| $10^{-5}$ | $\frac1{1000}$ | 0.59368 | 0.51464 | 0.64023 | $3.310\times10^{-5}$ |
| $3\times10^{-5}$ | $\frac9{5000}$ | 0.59698 | 0.56445 | 0.64313 | $9.850\times10^{-5}$ |
| $3\times10^{-5}$ | $\frac3{1000}$ | 0.60166 | 0.56445 | 0.64721 | $9.737\times10^{-5}$ |
| $10^{-4}$ | $\frac3{500}$ | 0.61433 | 0.74422 | 0.77167 | $\mathbf{2.1006\times10^{-4}}$ |
| $10^{-4}$ | $\frac1{100}$ | 0.63048 | 0.74422 | 0.77167 | $2.1006\times10^{-4}$ |
| $2\times10^{-4}$ | $\frac1{50}$ | 0.67416 | 1.01623 | — | — |

[Numerical] The model $N^U_{an}\approx0.489+2550r$ gives $\varepsilon(r)\approx r(0.451-2226r)/0.1087$, which is maximal near $r=1.0\times10^{-4}$. So $2.1\times10^{-4}$ is essentially the best single-ball $\varepsilon$ with this engine. The dominant term is $\rho\kappa|c|a^2r\,\mathrm{TV2}^{\rm mix2}$ (about $0.22$ at $r=10^{-4}$).

## 6. Continuation: Theorem C

**Base points.** For $D_j\in\mathbb Q\cap(D_M,1)$ put $\Pi_j=\psi(D_j)p$ and $q_j=q(D_j)$, and let $d_{0,\max,j}=k_j\bar P-1>0$.

**Lemma DEF (defect of a linear base point) [Proved; data Certified in `qm_b2`].** For every $q$,
$$\|S_q(\Pi_j)-\Pi_j\|_X\le\eta_j+|q-q_j|\,D_{q,j},$$
where
$$\eta_j=(1-q_j)\beta\rho\psi_j\sup_{d_0\le d_{0,\max,j}}(R-T(d_0)),\qquad D_{q,j}=(\psi_{c,j}-\psi_{u,j})+\beta\rho\psi_j\sup(R-T),$$
$$0\le R-T(d_0)=\int_0^2\hat f(y)\Big[(R-\Lambda(\sigma))+(e^\sigma-1)\Lambda'(\sigma)\Big]dy,\qquad \sigma=\ln(1+y/d_0).$$

*Proof.*
- $\Pi_c[\psi p]=\psi_cp$.
- $\Pi_u[\psi p]'(p)=\beta\rho\psi\,T_p$, with $T_p=R$ at through-zero priors (Theorem 5(a)) and $T_p=T(d_0(p))$ at anchored priors (BOUND2 §1, profile $\Lambda_{D_j}$ at offset $d_0=kp-1$).
- By the choice of $q_j$, $S_{q_j}(\Pi_j)'-\psi_j=(1-q_j)\beta\rho\psi_j(T_p-R)$, which is zero at through-zero priors. Moreover $S_q-S_{q_j}=(q-q_j)(\Pi_c-\Pi_u)$.
- The formula for $R-T$ is integration by parts of $\int\hat f\,\Lambda$ against the change of variable $y=d_0(e^\sigma-1)$. Both terms are $\ge0$, since $\Lambda\uparrow R$.
- `qm_b2` bounds the integral cell by cell on the profile table, with the exponential tail beyond $\sigma_N$.

$R-T(d_0)=O(d_0^5)$ [Numerical], with values below $3.2\times10^{-10}$ at $d_0\le0.05$ and $2.4\times10^{-7}$ at $d_0\le0.2$. $\square$

**Step $j$ (`qm_chain`) [Proved; Certified per step].** On $\mathcal B_j=\{\|P-\Pi_j\|_X\le r_j,\ \|P''\|\le M\}$ with $M=\frac3{500}$, $r_j\le10^{-4}$ (chosen on a grid of step $2\times10^{-6}$) and $Q_j=[q_{j-1},q_j]$, we use the rows of §5 with $\psi_M,D_M$ replaced by $\psi_j,D_j$. Lemma V then uses the reference of slope $1-D_j$ (a real prior if $d_0\le d_{0,\max,j}$, a virtual one otherwise) and BOUND2 data at $D_j$ for $d_0\le d_{0,\max,j}+ar_{\max}/(1-D_j)$. The engine runs once per chunk of 8 steps, on a band containing every $D_j\pm br_{\max}$, with $A_0\le\max_j(1-D_j)d_{0,\max,j}+ar_{\max}$. These rows bound the $r_j$-rows, because every engine quantity is monotone under inclusion of band, cell and envelope. Each step certifies:
- $\theta_j(Q_j)<1$;
- $\theta_jr_j+\eta_j+(q_j-q_{j-1})D_{q,j}\le r_j$;
- $S_2(Q_j)\le M$;
- the caps.

So $S_q$ has exactly one fixed point $\Pi^j_q\in\mathcal B_j$ for $q\in Q_j$, with $\|\Pi^j_q-\Pi_j\|_X\le\big(\eta_j+|q-q_j|D_{q,j}\big)/(1-\theta_j)$.

**Lemma G (gluing) [Proved].** Suppose
$$\rho_{j-1}+|\psi_j-\psi_{j-1}|\le r_j,\qquad \rho_{j-1}=\frac{\eta_{j-1}}{1-\theta_{j-1}}$$
(with $\rho_0=0$ and $\Pi^0_{q_M}=\Pi_M$), and the bound $S_2(Q_{j-1})\le M$ on $\|(\Pi^{j-1}_{q_{j-1}})''\|$ holds. Then $\Pi^{j-1}_{q_{j-1}}\in\mathcal B_j$, so $\Pi^{j-1}_{q_{j-1}}=\Pi^j_{q_{j-1}}$.

*Proof.* We have $\|\Pi^{j-1}_{q_{j-1}}-\Pi_j\|_X\le\rho_{j-1}+\|\Pi_{j-1}-\Pi_j\|_X$, and $\|(\psi_{j-1}-\psi_j)p\|_X=|\psi_{j-1}-\psi_j|$. The conclusion follows from uniqueness in $\mathcal B_j$ at $q_{j-1}\in Q_j$. $\square$

**Theorem C [Proved; Certified, `qm_glue.out`].** All 192 steps (8 runs of 24 steps) are certified and all joins glue, with $\rho_{j-1}+|\Delta\psi|\le3.5\times10^{-5}$ against $r_j\ge$5.4\times10^{-5}$$. Hence
$$q\mapsto\Pi_q:=\Pi^j_q\quad(q\in Q_j)$$
is one continuous branch of fixed points of $S_q$ on $[q_M,0.1477826]$, with $\Pi_{q_M}=\Pi_M$. It is Lipschitz on each $Q_j$ and has NL at every prior and type, so each $\Pi_q$ gives an exact stationary MPBE with D1 stage play, as in Theorem QM(iii). Near each base point it is locally unique (in $\mathcal B_j$).

| run | $D$ range | $q$ range | steps | $\max\theta_j$ | $r_j$ | step in $q$ |
|---|---|---|---|---|---|---|
| `qm_chain_9_10` | $[0.900000,0.903269]$ | $[0.127044,0.130609]$ | 24 | 0.79301 | $84$–$96\times10^{-6}$ | $1.48$–$1.49\times10^{-4}$ |
| `qm_chain_564543_625000` | $[0.903269,0.906130]$ | $[0.130609,0.133702]$ | 24 | 0.79614 | $78$–$82\times10^{-6}$ | $1.28$–$1.29\times10^{-4}$ |
| `qm_chain_566331_625000` | $[0.906130,0.908681]$ | $[0.133702,0.136438]$ | 24 | 0.79994 | $72$–$76\times10^{-6}$ | $1.14$–$1.14\times10^{-4}$ |
| `qm_chain_1135851_1250000` | $[0.908681,0.910990]$ | $[0.136438,0.138896]$ | 24 | 0.80174 | $68$–$72\times10^{-6}$ | $1.02$–$1.03\times10^{-4}$ |
| `qm_chain_1138737_1250000` | $[0.910990,0.913320]$ | $[0.138896,0.141360]$ | 24 | 0.80226 | $64$–$68\times10^{-6}$ | $1.02$–$1.03\times10^{-4}$ |
| `qm_chain_22833_25000` | $[0.913320,0.915499]$ | $[0.141360,0.143649]$ | 24 | 0.80483 | $60$–$64\times10^{-6}$ | $0.95$–$0.96\times10^{-4}$ |
| `qm_chain_572187_625000` | $[0.915499,0.917544]$ | $[0.143649,0.145783]$ | 24 | 0.80509 | $58$–$60\times10^{-6}$ | $0.89$–$0.89\times10^{-4}$ |
| `qm_chain_114693_125000` | $[0.917544,0.919471]$ | $[0.145783,0.147783]$ | 24 | 0.80575 | $54$–$56\times10^{-6}$ | $0.83$–$0.84\times10^{-4}$ |

## 7. Comparison and what remains

- **$\varepsilon$ vs the gap and vs $q_N$.**
  - The single-ball $\varepsilon=2.1006\times10^{-4}$ is $0.22\%$ of $\bar q-q_M=0.0942$ ($\bar q=0.22125$, RESULT §3). It is 34 times the width of the certified intervals around $q_N(0.4)$ ($[0.1647226,0.1647288]$) and $q_N(0.6)$ ($[0.1835638,0.1835696]$) (H1PROPER Theorem 7′).
  - The chained branch covers $[q_M,0.1477826]$, which is 22.0% of the gap. It does **not** yet reach $q_N(0.4)=0.16472$, so the three certified pieces are not yet connected [Open].
- **Cost of continuing [Numerical].**
  - The step $h_j\approx((1-\theta_j)r_j)/(\psi_c-\psi_u)$ falls from $1.5\times10^{-4}$ near $D_M$ to $8.3\times10^{-5}$ at $D\approx0.91947$.
  - The cause is that $\mathrm{TV2}^{\rm mix2}$ on the band grows (2830 at $0.9$, about 3400 at $0.909$, 4089 at $0.91947$) and $|c|=\frac\beta\kappa\psi_j$ grows with it.
  - Extrapolating, $[0.1477826,0.1647]$ needs about 240 more steps, about 40 s each plus about 140 s per 8-step engine chunk.
  - The defect $\eta_j$ stays small, since linear base points are near-exact: $\eta_j\le2\times10^{-8}$ for $d_{0,\max}\le0.31$, and $1.24\times10^{-7}$ at the last step ($d_{0,\max}=0.484$), against $(1-\theta_j)r_j\approx10^{-5}$.
- **Not done [Open].**
  - (H1′)/$C^{1,1}$ in $q$ along the branch ($K_3$ invariance and the $X_2$ inverse on these balls).
  - A step that uses a re-solved nonlinear base point, which would be needed once $d_{0,\max}\gtrsim0.7$ makes $\eta_j$ matter.
  - Whether a sharper TV2 (the REF second-order term) allows larger balls.
