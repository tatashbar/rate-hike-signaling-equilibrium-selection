# QX: the certified branch from $q_M$ through $q_N(0.4)$ (calibration $B=(0.8,0.5,1)$, $n=5$)

> Status labels inside this note are superseded by the companion: what is proved and what remains a hypothesis is stated in its appendix and in its status table.

The continuation. The branch is continued beyond $q=0.1693195321$ by balls that are used above the parameter of their base point (`qy_chain.py`, `qy_long.py`; the two lemmas are in the companion, in the section on this calibration). Items 6 and 7 of the summary and Section 6 below are about balls used at the parameter of their base point; the statement that no linear ball exists beyond $D\approx0.941$ holds for those only, and the count of about 160 spline base points is replaced by the estimate given in the companion. Final state of the continuation (`out/qy_long.json`, `out/qy_long.log`): 540 balls, $q\ge0.1734491248$, $D=0.945270396$, $49.2\%$ of the gap. The run was ended at ball 540 by a stop file; no test failed there, and no further ball was tried.

## 0. Summary

1. **Theorem CX [Proved; Certified, `qx_glue.out`].** The branch $q\mapsto\Pi_q$ of QM.md Theorem C (fixed points of $S_q$ with NL, starting at $\Pi_M=\tfrac5{198}p$) continues as one connected branch on $q\in[q_M,\,0.1693195321]$. This is $44.87\%$ of the gap $\bar q-q_M$ (QM: $22.0\%$). It uses 234 new balls around exact linear base points $\psi(D_j)p$, $D_j\in(0.91947,0.940978)$, and every $\Pi_q$ is an exact stationary MPBE with D1 stage play in which no hike backfires.
2. **Connection with $f=0.4$ [Proved; Certified].** The interval $Q_{0.4}=[0.1647226,0.1647288]$ of H1PROPER Theorem 7′ lies inside one chain ball, $B_J$ with $D_J=0.9362606$ and $r_J=\frac1{31250}$. Every $P$ in the $f=0.4$ ball has $\|P-\hat\psi p\|_X\le\frac1{250000}$ and $\|P''\|\le\frac1{500}$, and $\frac1{250000}+|\hat\psi-\psi_J|=5.05\times10^{-6}\le r_J$. So on $Q_{0.4}$ the H1PROPER fixed points (in $\mathcal B_3$, with $q\mapsto\Pi_q$ of class $C^{1,1}$) **are** the continuation of $\Pi_M$.
3. **New lemmas [Proved].**
   - **DEF′ (one-sided defect).** On $[q_j-h_1,q_j+h_2]$, $\|S_q(\psi_jp)-\psi_jp\|_X\le\max(h_1D_{q,j}+\eta_j,\ h_2D_{q,j})$. The anchored defect and the $q$-drift have opposite signs above $q_j$.
   - **MG (midpoint glue).** Consecutive balls are glued at the half point $\bar q=q(\bar D)$ through the small invariant ball $\{\|P-\psi(\bar D)p\|_X\le\eta(\bar D)/(1-\theta_j)\}\subset B_j$, so each ball covers $q_j\pm h$ rather than $[q_{j-1},q_j]$.
   - **GB (glue ball).** Where MG's radius is too large, the glue goes through a separately certified ball of radius $\rho'$ at the single parameter $\bar q$.
4. **Gain.** The ball width in $q$ is $1.2$–$1.8\times10^{-4}$ at the start and shrinks with $D$ (to $<10^{-5}$ at $D=0.941$); each ball costs about $16$ s. The BOUND2 code `qx_b2` is bitwise identical to `qm_b2` and 2.4 times faster. `qx_chain` is resumable from disk, and four runs ran in parallel.
5. **Numbers [Certified].**
   - $\theta_j\le0.845027$.
   - $r_j\in[\frac{13}{500000},\frac{13}{250000}]$, with $M=\frac1{100}$.
   - $\mathrm{TV2}^{\rm mix2}$ grows from 4313 at $D=0.9195$ to $7326$ at $D\approx0.94$.
   - The linear-base defect is $\eta_j\le4.92\times10^{-6}$.
   - We re-ran 6 balls and their 4 engine bands on the machine of the first runs; all are bitwise identical (`qx_verify_s1.out`, `qx_verify_s4.out`, `qx_verify_s5.out`). On a second machine two further balls pass again with differences in the last digits of some floating-point bounds (`qx_verify_s6g.out`); the grids of the float engine depend on the last digit of the library logarithm.
6. **Limit of linear base points [Certified data; Numerical extrapolation].** The radius test needs $\eta_j<\max_r(1-\theta(r))r$. Here $\theta(r)\approx\theta_0+\kappa_2r$ with $\theta_0\approx0.64$ and $\kappa_2=(1-q)\rho\kappa|c|a^2\mathrm{TV2}\approx6300$, so this maximum is about $(1-\theta_0)^2/(4\kappa_2)\approx5.1\times10^{-6}$. Since $\eta\approx(1-q)\beta\rho\psi\,(R-T)(d_{0,\max})$ reaches $5.0\times10^{-6}$ at $D=0.9415$, no linear ball exists beyond $D\approx0.941$ ($q\approx0.1694$). This was checked at $D=0.9415$: no ball, and no glue ball.
7. **$f=0.6$ [Open].** $Q_{0.6}=[0.1835638,0.1835696]$ (at $D\approx0.956$) is *not* reached. There the linear defect is $\eta\approx2.1\times10^{-5}$, four times the maximal budget. Reaching it needs nonlinear (spline) base points with defect $\lesssim2\times10^{-6}$, that is a b1-type rigorous evaluation of $S$ plus the LOC/REF anchored rows at every base. That is about 160 bases at $\gtrsim25$ min each, or a sharper bound on the REF second-order term $\rho\kappa|c|a^2r\,\mathrm{TV2}$.
8. **Not redone [Open].** (H1′)/$C^{1,1}$ in $q$ on the chain balls (as in QM). Outside $Q_{0.4}$ the branch is only Lipschitz on each ball.
9. **Status.** All numbers come from outward-rounded code (`l4_rig`, mpmath `iv` at 40 digits with `mp.dps=40`, so that `hp_common.U/L` are exact, and `Fraction`). The upstream engines are imported unchanged. Every script writes a `.out`.
10. **Files.**
    - Scripts: `qx_b2.py`, `qx_core.py`, `qx_chain.py`, `qx_glue.py`, `qx_verify.py`, `qx_b2_check.py`, `qx_rmt_check.py`.
    - Outputs: `qx_chain_{s1,s2,s3,s4,s5,s6g}.json/.out`, `qx_glue.out`, `qx_verify_{s1,s4,s5,s6g}.out`, `qx_b2_check.out`, `qx_rmt_check.out`.
    - For the continuation: `qy_chain.py`, `qy_long.py` and the folder `out/` (state files and logs).

---

## 1. Reproduction

All scripts are in this folder, together with the modules and stored outputs they read; they also run with `python3 -I`. `qx_chain.py` and `qx_verify.py` write their logs to the folder named by the environment variable `QX_OUTDIR`. A run that stops after `tmax` seconds (or is killed) resumes from its `.json` when it is started again with the same arguments. The fifth argument is `tmax` and the sixth is $M$.

```
python3 -B qx_b2_check.py                                                    # 95 s   qx_b2 == qm_b2 bitwise
python3 -B qx_rmt_check.py                                                   # 45 s   rmt_only == qm_b2 RmT bitwise
python3 -B qx_chain.py 1149339/1250000 924/1000 s1 12/100000 1650 1/100     # 20 min  [q 0.14778, 0.15244]
python3 -B qx_chain.py 924/1000 9285/10000 s2 12/100000 1650 1/100          # 24 min  [0.15244, 0.15700]
python3 -B qx_chain.py 9285/10000 9325/10000 s3 10/100000 1650 1/100        # 24 min  [0.15700, 0.16100]
python3 -B qx_chain.py 9325/10000 937/1000 s4 9/100000 1650 1/100           # 2 chunks [0.16100, 0.16544]
QX_BAND=6/10000 QX_GLUEBALL=1 python3 -B qx_chain.py 937/1000 940/1000 s5 8/100000 1650 1/100      # [0.16544, 0.16837]
QX_BAND=6/10000 QX_GLUEBALL=1 python3 -B qx_chain.py 940/1000 9415/10000 s6g 4/100000 1650 1/100   # [0.16837, 0.1693195321]
python3 -B qx_glue.py                                                        # 1 s    Theorem CX, f = 0.4 identification
python3 -B qx_verify.py s1 1,2 ; python3 -B qx_verify.py s4 42,43 ; QX_GLUEBALL=1 python3 -B qx_verify.py s5 31,32
```

The runs are independent: each one covers a fixed interval of half points, and `qx_glue` checks the joins.
- Runs s1–s4 began with earlier settings of the step-size heuristics (band width, safety factors). Run s5 was re-balanced once: its end moved from $0.945$ to $0.940$. The heuristics only *choose* $(D_m,D,D_p)$ and the engine band. A ball's certificate depends only on $(D_m,D,D_p,\text{band},M)$, and `qx_verify` recomputes it from these.
- Run s6g was stopped by hand after its 30th ball, once the widths fell below $10^{-5}$. Two exploratory runs, at $D=0.9415$ (no ball possible) and at $0.940$ without glue balls, are not in this folder and are not used.

Trust base: as QM.md.
- Imported unchanged: `l4_b3_core.anchored_cell`/`Envelope`/`CalibD`, `l5_sliver.layer_tv`, the `l4_b2_core` profile routines, `qm_core` (`QBall`, `qm_sliver_cell`, `best_lstar`), `qm_b2` (`default_edges`, `rows_upto`) and `hp_common` (calibration constants, `Band`, `TZ3`).
- `qx_b2.b2_data` is `qm_b2.b2_data` with its 24000-step scalar Q0c loop evaluated by the same elementwise outward-rounded operations on arrays. `qx_b2_check.out` shows identical rows.
- `qx_core.rmt_only` is the defect part of `qm_b2.b2_data`, copied. `qx_rmt_check.out` shows it is identical.

**Rounding note [Certified correction, harmless].** `hp_common.U(x)=mp.mpf(x.b)` rounds the 40-digit `iv` endpoint to the working precision of `mp`, which is 53 bits and round-to-nearest unless it is raised. The `qx_*` scripts set `mp.dps=40`, so `U`/`L` are exact there. Every float stored in a `.json` is rounded outward (`fu`/`fd`). On the QM side, `qx_glue` absorbs the possible one-ulp rounding by the factor $1+10^{-12}$. The smallest relative margin of any test in QM's `qm_chain` is $1.5\%$, so QM is unaffected.

## 2. Set-up

Notation is as in QM.md §2:
- $\psi(D)=\kappa(D-s)/(\beta\rho s)$, $k=(D-s)/(s(1-D))$, $d_{0,\max}(D)=k\bar P-1$ and $R=\lambda^*(D)$;
- $\psi_u=\beta\rho R\psi$, $\psi_c=(1+\beta+\sigma\kappa)\rho\psi-\beta\rho^2\psi+\kappa$ and $q(D)=(\psi-\psi_u)/(\psi_c-\psi_u)$;
- $\mathrm{RmT}(D)\ge\sup_{0<d_0\le d_{0,\max}}(R-T(d_0))$ is the certified defect density of QM Lemma DEF;
- $\eta(D)=(1-q(D))\beta\rho\psi(D)\,\mathrm{RmT}(D)$ and $D_q(D)=(\psi_c-\psi_u)+\beta\rho\psi\,\mathrm{RmT}$.

A ball is $B(D,r,M)=\{\|P-\psi(D)p\|_X\le r,\ \|P''\|_\infty\le M\}$ (scaled units, as in QM and BOUND4). Its rows $\theta(Q)$ and $S_2(Q)$ on a $q$-interval $Q$ are those of QM §5–6, unchanged:
- through-zero TZ1′/TZ3 rows on $\Dl\in D\pm br$;
- anchored rows by Lemmas B, L\*, V, AN and BOUND3 Prop. 4, with BOUND2 data at $D$ for $d_0\le d_{0,\max}+ar_{\max}/(1-D)$;
- engine sups on a band $\supseteq D\pm br_{\max}$ and $A_0\le(1-D)d_{0,\max}+ar_{\max}$ ($r_{\max}=10^{-4}$).

Every row is monotone under inclusion of band, cell and envelope (QM §6), so one engine band serves every ball whose field band it contains.

## 3. New lemmas

**Lemma DEF′ (one-sided defect) [Proved].** Let $\Pi_j=\psi_jp$ with $\psi_j=\psi(D_j)$, $q_j=q(D_j)$, $\eta_j=\eta(D_j)$ and $D_{q,j}=D_q(D_j)$. For $q\in[q_j-h_1,q_j+h_2]$ with $h_1,h_2\ge0$,
$$\|S_q(\Pi_j)-\Pi_j\|_X\le\max\big(h_1D_{q,j}+\eta_j,\ h_2D_{q,j},\ \eta_j\big).$$

*Proof.* By QM Lemma DEF, $S_q(\Pi_j)'(p)=q\psi_c+(1-q)\beta\rho\psi_jT_p$, where $T_p=R$ at through-zero priors and $T_p=T(d_0(p))\le R$ at anchored priors. Since $\psi_j=q_j\psi_c+(1-q_j)\beta\rho\psi_jR$,
$$S_q(\Pi_j)'(p)-\psi_j=(q-q_j)(\psi_c-\psi_u)-(1-q)\beta\rho\psi_j\,(R-T_p).$$
The second term lies in $[-(1-q)\beta\rho\psi_j\mathrm{RmT},0]$.
- For $q\ge q_j$: the first term lies in $[0,h_2(\psi_c-\psi_u)]$ and $1-q\le1-q_j$. The two terms have opposite signs, so $|\cdot|\le\max(h_2(\psi_c-\psi_u),\eta_j)$.
- For $q<q_j$: both terms are $\le0$, and $1-q\le1-q_j+h_1$. So $|\cdot|\le h_1(\psi_c-\psi_u)+(1-q_j)\beta\rho\psi_j\mathrm{RmT}+h_1\beta\rho\psi_j\mathrm{RmT}=h_1D_{q,j}+\eta_j$.

The function is odd and $\|\cdot\|_X$ is the sup of the slope. $\square$

QM used the symmetric bound $\eta_j+|q-q_j|D_{q,j}$ on $[q_{j-1},q_j]$. DEF′ makes the side above $q_j$ cost no $\eta_j$, so a ball $[q_j-h_1,q_j+h_2]$ with $h_2-h_1=\eta_j/D_{q,j}$ is admissible whenever $\theta r+h_2D_{q,j}\le r$.

**Lemma MG (midpoint glue) [Proved].** Let $B_j=B(D_j,r_j,M)$ and $B_{j+1}=B(D_{j+1},r_{j+1},M')$ be certified on $Q_j$ and $Q_{j+1}$, with $M\le M'$, contraction constants $\theta_j,\theta_{j+1}<1$ and second-derivative bounds $S_2(Q_j)\le M$, $S_2(Q_{j+1})\le M'$. Let $\bar D$ be rational, $\bar\psi=\psi(\bar D)$ and $\bar q=q(\bar D)\in Q_j\cap Q_{j+1}$. Put $\bar\rho=\eta(\bar D)/(1-\theta_j)$. If
$$\bar\rho+|\bar\psi-\psi_j|\le r_j\qquad\text{and}\qquad\bar\rho+|\bar\psi-\psi_{j+1}|\le r_{j+1},$$
then $\Pi^j_{\bar q}=\Pi^{j+1}_{\bar q}$, and $\|\Pi^j_{\bar q}-\bar\psi p\|_X\le\bar\rho$.

*Proof.*
- Let $B'=\{\|P-\bar\psi p\|_X\le\bar\rho,\ \|P''\|\le M\}$. By the first condition $B'\subset B_j$, and $\bar\psi p\in B'$.
- For $P\in B'$, the segment $[\bar\psi p,P]$ lies in the convex set $B_j$, on which $S_{\bar q}$ is $\theta_j$-Lipschitz in $X$ (QM §5, mean-value form, $\bar q\in Q_j$). By QM Lemma DEF at the base point $\bar D$ with $q=q(\bar D)$, $\|S_{\bar q}(\bar\psi p)-\bar\psi p\|_X\le\eta(\bar D)$. Hence
$$\|S_{\bar q}(P)-\bar\psi p\|_X\le\theta_j\bar\rho+\eta(\bar D)=\bar\rho,$$
  and $\|S_{\bar q}(P)''\|\le S_2(Q_j)\le M$.
- So $S_{\bar q}$ maps the complete set $B'$ into itself as a contraction. Its fixed point $P^*\in B'\subset B_j$ is $\Pi^j_{\bar q}$, by uniqueness in $B_j$.
- Then $\|P^*-\psi_{j+1}p\|_X\le\bar\rho+|\bar\psi-\psi_{j+1}|\le r_{j+1}$ and $\|P^{*\prime\prime}\|\le M\le M'$. So $P^*\in B_{j+1}$, and $P^*=\Pi^{j+1}_{\bar q}$ by uniqueness in $B_{j+1}$, since $\bar q\in Q_{j+1}$. $\square$

QM Lemma G is the case $\bar D=D_j$.

**Lemma GB (glue ball) [Proved].** Suppose instead that the rows of QM §5, at base $\bar D$ with radius $\rho'$, $M$ and the single parameter $Q''=\{\bar q\}$ (an enclosure of width $10^{-40}$, handled by the term $|q-\bar q|D_q$ of Lemma DEF), give:
- $\theta''<1$;
- $\theta''\rho'+\eta(\bar D)+|Q''|D_q(\bar D)\le\rho'$;
- $S_2''\le M$;
- the NL and $G'>0$ caps.

If also $\rho'+|\bar\psi-\psi_j|\le r_j$ and $\rho'+|\bar\psi-\psi_{j+1}|\le r_{j+1}$, then $\Pi^j_{\bar q}=\Pi^{j+1}_{\bar q}$.

*Proof.* $S_{\bar q}$ has a unique fixed point $P^*$ in $B''=B(\bar D,\rho',M)$ (QM Theorem QM argument). As in MG, $P^*$ lies in $B_j$ and in $B_{j+1}$, and uniqueness in each ball gives the claim. $\square$

GB pays off near the end of the linear range, where $\theta_j\approx0.82$ but the small ball has $\theta''\approx0.71$. For example $\rho'=1.3\times10^{-5}$, against $\bar\rho\approx2.0\times10^{-5}$ ($D\approx0.938$).

## 4. Theorem CX

**Chain.** We take half points $\bar D_{1/2}=D_{192}=\frac{1149339}{1250000}$ (the last base point of QM Theorem C) $<\bar D_{3/2}<\dots$, all exact rationals, and base points $D_j\in(\bar D_{j-1/2},\bar D_{j+1/2})$. Ball $j$ is $B_j=B(D_j,r_j,\frac1{100})$, with $r_j$ on the grid $2\times10^{-6}\mathbb Z\cap[2\times10^{-5},10^{-4}]$, and
$$Q_j=[q(\bar D_{j-1/2}),q(\bar D_{j+1/2})]\quad\text{(outward)},\qquad h_1=q_j-q(\bar D_{j-1/2}),\qquad h_2=q(\bar D_{j+1/2})-q_j .$$
`qx_chain` certifies for every $j$:
1. $\theta_j(Q_j)<1$;
2. $\theta_jr_j+\max(h_1D_{q,j}+\eta_j,h_2D_{q,j},\eta_j)\le r_j$ (Lemma DEF′);
3. $S_2(Q_j)\le\frac1{100}$;
4. $r_j<\min(\psi_j,\psi_s-\psi_j)$ (NL) and $r_j<r_G(\psi_j)$ ($G'>0$);
5. $\eta(\bar D_{j+1/2})$, from `rmt_only`;
6. and, in runs s5 and s6g, a glue ball at $\bar D_{j+1/2}$ (Lemma GB).

`qx_glue` then checks, in exact arithmetic:
- contiguity $\bar D_{j+1/2}$ (end of ball $j$) $=\bar D_{j+1/2}$ (start of ball $j+1$);
- the glue at every half point: for $j=1$ this is QM Lemma G with step-192 data ($\theta_{192}\le0.80255$, $\eta_{192}\le1.24\times10^{-7}$); afterwards Lemma MG or GB with $\rho_{\rm out}=\min(\bar\rho_j,\rho'_j)$;
- the second-derivative bounds at the joins.

**Theorem CX [Proved; Certified, `qx_glue.out`].** All 234 balls are certified and all 234 joins glue. Hence
$$q\mapsto\Pi_q:=\Pi^j_q\qquad(q\in[q(\bar D_{j-1/2}),q(\bar D_{j+1/2})])$$
extends QM Theorem C to one continuous branch of fixed points of $S_q$ on $[q_M,0.1693195321]$ with $\Pi_{q_M}=\Pi_M$. On each ball:
- it is Lipschitz;
- it is locally unique (in $B_j$);
- it has NL at every prior and type, so each $\Pi_q$ gives an exact stationary MPBE with D1 stage play in which no hike backfires (QM Theorem QM (iii)).

*Proof.* The uniform contraction principle on each $B_j$ gives $\Pi^j_q$ for $q\in Q_j$; the hypotheses are items 1–4 with Lemma DEF′ as the defect bound. The glue lemmas identify consecutive pieces at the half points. $\square$

**Corollary F4 (the $f=0.4$ interval lies on the branch) [Proved; Certified].** For every $q\in Q_{0.4}=[q_N-\Delta q,q_N+\Delta q]$, with $q_N=\frac{72121410}{437827309}$ and $\Delta q=3.1\times10^{-6}$, the fixed point $\Pi_q$ of H1PROPER Theorem 7′ equals the chain's $\Pi_q$. Consequently, on $Q_{0.4}$ the branch from $\Pi_M$ lies in $\mathcal B_3$ and is $C^{1,1}$ in $q$, with $\partial_q\Pi_q=(I-\mathcal D_q(\Pi_q))^{-1}(\Pi_c-\Pi_u)[\Pi_q]$.

*Proof.* $Q_{0.4}\subset Q_J$ for the ball with $D_J=\frac{187252121}{200000000}$ and $r_J=\frac1{31250}$, $M_J=\frac1{100}$ (`qx_chain_s4`, ball 43).
- The $f=0.4$ ball is $\mathcal B=\{\|P-\hat\Pi\|_X\le\delta-\varepsilon_0,\ \|P''\|\le\frac1{500}\}$, with $\delta=\frac1{250000}$ and $\varepsilon_0=\|\hat\Pi'-\hat\psi\|$ (`l5_b4_x2_0.4.out`). So it satisfies $\|P-\hat\psi p\|_X\le\delta$ with $\hat\psi=\frac{29937281}{870009490}$.
- Hence $\|\Pi_q-\psi_Jp\|_X\le\delta+|\hat\psi-\psi_J|=5.0488\times10^{-6}\le r_J$ and $\|\Pi_q''\|\le\frac1{500}\le M_J$.
- So $\Pi_q\in B_J$, and $\Pi_q=\Pi^J_q$ by uniqueness in $B_J$. The rest is H1PROPER Theorem 7′. $\square$

## 5. Numbers

| run | $D$ range | $q$ range | balls | $\max\theta_j$ | $r_j$ | ball width in $q$ | $\max\eta_j$ | bands ($\mathrm{TV2}^{\rm mix2}$) |
|---|---|---|---|---|---|---|---|---|
| s1 | 0.9194712–0.9240000 | 0.1477826642–0.1524359569 | 29 | 0.810052 | $23/500000$–$13/250000$ | 1.24e-04–1.76e-04 | 3.48e-07 | 5 (4313–4596) |
| s2 | 0.9240000–0.9285000 | 0.1524359569–0.1569968922 | 34 | 0.812310 | $21/500000$–$23/500000$ | 7.98e-05–1.50e-04 | 8.25e-07 | 6 (4758–5041) |
| s3 | 0.9285000–0.9325000 | 0.1569968922–0.1609988330 | 36 | 0.814222 | $9/250000$–$1/25000$ | 8.41e-05–1.24e-04 | 1.58e-06 | 6 (5282–5626) |
| s4 | 0.9325000–0.9370000 | 0.1609988330–0.1654425700 | 52 | 0.818288 | $1/31250$–$17/500000$ | 7.09e-05–9.93e-05 | 2.99e-06 | 7 (5835–6236) |
| s5 | 0.9370000–0.9400000 | 0.1654425700–0.1683708244 | 53 | 0.844407 | $13/500000$–$17/500000$ | 4.39e-05–6.64e-05 | 4.36e-06 | 5 (6437–7326) |
| s6g | 0.9400000–0.9409780 | 0.1683708244–0.1693195321 | 30 | 0.845027 | $7/250000$–$1/31250$ | 8.39e-06–4.90e-05 | 4.92e-06 | 2 (6848–6970) |
| total | 0.9194712–0.9409780 | 0.1477826642–0.1693195321 | 234 | 0.845027 | $\frac{13}{500000}$–$\frac{13}{250000}$ | 8.39e-06–1.76e-04 | 4.92e-06 | 31 (4313–7326) |

Each ball takes 14–16 s ($\approx$32 s with a glue ball), and each engine band 125–170 s. In total there are 234 balls and 31 bands, about 3 h of CPU in parallel runs.

[Numerical] The step is limited by the REF second-order term:
- $\theta(r)\approx\theta_0+\kappa_2r$ with $\kappa_2=(1-q)\rho\kappa|c|a^2\mathrm{TV2}^{\rm mix2}$, where $|c|=\frac\beta\kappa\psi$. This grows from about 3500 at $D=0.92$ to 6300 at $D=0.94$, and $\theta_0\approx0.63$–$0.64$.
- The optimal radius is $r\approx(1-\theta_0)/(2\kappa_2)$, which falls from $5.2\times10^{-5}$ to $2.8\times10^{-5}$.
- The ball width is $\approx(2(1-\theta)r-\eta)/D_q$.
- Beyond $D\approx0.9405$ the glue condition ($\bar\rho$ or $\rho'$ plus $|\Delta\psi|$ at most $r$) binds as well.

## 6. What remains

- **$q_N(0.6)$ [Open].** From $0.1693195321$ to $Q_{0.6}=[0.1835638,0.1835696]$ (at $D\approx0.956$) is $\approx0.0142$ in $q$.
  - Linear base points cannot reach it: `rmt_only` gives $\mathrm{RmT}=7.37\times10^{-5}$, $2.27\times10^{-4}$, $7.96\times10^{-4}$ and $1.31\times10^{-3}$ at $D=0.93$, $0.938$, $0.95$ and $0.956$. So $\eta=4.2$, $7.5$ and $21\times10^{-6}$ at $0.94$, $0.945$ and $0.956$, against $\max_r(1-\theta)r\approx5\times10^{-6}$.
  - The $f=0.6$ fixed point itself is visibly nonlinear: its slopes span $2.1\times10^{-5}$ (F95).
  - Continuing needs nonlinear base points $\hat\Pi_j$ (splines re-solved at $q_j$) with rigorous defects $\|S(\hat\Pi_j)-\hat\Pi_j\|_X\lesssim2\times10^{-6}$ (the b1 machinery, `l4_b1_run`, generalised from the gap points $f$ to arbitrary $q$), and the LOC/REF anchored rows of F95 at each base.
  - With the same TV2 limit, the widths would be $\le9\times10^{-5}$, so about 160 bases are needed. At 25 min per base (f9_anch) that is out of reach here.
  - A sharper bound on $\rho\kappa|c|a^2r\,\mathrm{TV2}$ (for example an exact second-order REF term instead of the mix2 envelope) would enlarge every ball, and it is the cheaper route.
- **(H1′)/$C^{1,1}$ along the chain [Open].** This is done only on $Q_{0.4}$, via Corollary F4.

## 7. LaTeX (paper notation)

```latex
\begin{lemma}[one-sided defect of a linear base point]\label{lem:defprime}\status{Proved}
Let $\Pi_j=\psi(D_j)p$, $q_j=q(D_j)$, $\eta_j=(1-q_j)\beta\rho\psi_j\sup_{0<d_0\le d_{0,\max}}(R-T(d_0))$ and
$D_{q,j}=(\psi_c-\psi_u)+\beta\rho\psi_j\sup(R-T)$. For $q\in[q_j-h_1,q_j+h_2]$,
\[
\|S_q(\Pi_j)-\Pi_j\|_X\le\max\big(h_1D_{q,j}+\eta_j,\;h_2D_{q,j},\;\eta_j\big).
\]
\end{lemma}
\begin{proof}
$S_q(\Pi_j)'(p)-\psi_j=(q-q_j)(\psi_c-\psi_u)-(1-q)\beta\rho\psi_j(R-T_p)$ with $0\le R-T_p\le\sup(R-T)$ and
$T_p=R$ at through-zero priors. Above $q_j$ the two terms have opposite signs; below $q_j$ they add.
\end{proof}

\begin{lemma}[midpoint glue]\label{lem:mg}\status{Proved}
Let $B_j=\{\|P-\psi_jp\|_X\le r_j,\|P''\|\le M\}$ and $B_{j+1}$ (with $M'\ge M$) be balls on which $S_q$ is a
$\theta_j$- (resp.\ $\theta_{j+1}$-) contraction mapping the ball into itself for $q\in Q_j$ (resp.\ $Q_{j+1}$), and let
$\bar q=q(\bar D)\in Q_j\cap Q_{j+1}$, $\bar\psi=\psi(\bar D)$, $\bar\rho=\eta(\bar D)/(1-\theta_j)$. If
$\bar\rho+|\bar\psi-\psi_j|\le r_j$ and $\bar\rho+|\bar\psi-\psi_{j+1}|\le r_{j+1}$, the fixed points of $S_{\bar q}$ in
$B_j$ and $B_{j+1}$ coincide and lie within $\bar\rho$ of $\bar\psi p$.
\end{lemma}
\begin{proof}
$B'=\{\|P-\bar\psi p\|_X\le\bar\rho,\|P''\|\le M\}\subset B_j$ is mapped into itself, since
$\|S_{\bar q}P-\bar\psi p\|_X\le\theta_j\bar\rho+\|S_{\bar q}(\bar\psi p)-\bar\psi p\|_X\le\theta_j\bar\rho+\eta(\bar D)=\bar\rho$;
its fixed point is the one in $B_j$, and it lies in $B_{j+1}$.
\end{proof}

\begin{theorem}[the conventional branch from $q_M$ through $q_N(0.4)$]\label{thm:cx}\status{Proved; Certified}
At calibration $B=(0.8,0.5,1)$, $n=5$, there is a continuous branch $q\mapsto\Pi_q$ of fixed points of $S_q$ on
$[q_M,0.1693195321]$ with $\Pi_{q_M}=\tfrac5{198}p$, satisfying Assumption NL at every prior and type; each $\Pi_q$ yields an
exact stationary MPBE with D1 stage play in which no hike backfires. On $[0.1647226,0.1647288]\ni q_N(0.4)$ the branch
coincides with the fixed points of Theorem~\ref{thm:cont}, hence lies in $\mathcal B_3$ and is $C^{1,1}$ in $q$ there.
\end{theorem}
\noindent The proof chains 426 certified balls around exact linear base points (192 of Theorem~C and 234 new
ones, glued by Lemma~\ref{lem:mg}); the connection to $q_N(0.6)=0.18357$ is \status{Open}: beyond $D\approx0.941$ the
defect of linear base points exceeds the contraction budget $\max_r(1-\theta(r))r\approx5\times10^{-6}$.
```
