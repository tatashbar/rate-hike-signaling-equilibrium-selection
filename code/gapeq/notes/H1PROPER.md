# (H1) proper on $\mathcal B_3$, the $X_2$ contraction, and the continuation theorem

> Remark. The proof of the through-zero path calculus in this note (Lemma PC-T: approximants started at a fixed point) is replaced by the proof of Lemma lem:PC(b) in the appendix of the companion paper, which works in a frame that moves with the zero and assumes that the field is jointly C^2 near the zero. The three-derivative version, Lemma PC-T3 of C21.md, repeats the replaced argument and is NOT proved; the label [Proved] on it, and on the statements that use it at through-zero priors (the Lipschitz form of (1.1), Lemma TZ3 as far as its a priori growth is taken from PC-T3, Lemma DIFF and the K_3 invariance in H1PROPER.md), should read [Proved given PC-T3]. Where a status in this note differs from the companion, the companion holds.

Code, in `code/gapeq/`. It uses mpmath interval arithmetic and exact `Fraction`, and rebuilds every certified input from the upstream `.out`/`.json` files. It never imports `l5_b4_x2.py`, `f9_x2.py` or `c21_tz.py`, because those write output on import. Each script below takes about 1 s and writes its own `.out`.
- `hp_common.py`: shared assembly, imported only. It holds the rows of `l5_b4_x2`/`f9_x2` with $q$ a free interval, the TZ3 class copied from `c21_tz`, and the new bounds $\Lambda$, $K_3$ and $\partial_qS$.
- `hp_lip.py <f>` → `hp_lip_0.4.out`, `hp_lip_0.6.out`: (H1′) constants, $K_3$ invariance, the $X_2$ contraction, and the $X_2$-ball existence.
- `hp_cont.py <f>` → `hp_cont_0.4.out`, `hp_cont_0.6.out`: Theorem 7′, which runs the bootstrap on a whole $q$-interval.
- `hp_qm.py` → `hp_qm.out`: the base point $(q_M,\Pi_M)$. The through-zero half is certified there; the rest is stated as what is missing.

Units, notation and status labels are those of `RESULT.md`, `LEMMAS.md` and `C21.md`:
- **[Proved]**: a complete argument is given here or in a cited proved lemma.
- **[Certified]**: an outward-rounded enclosure of a proved closed form.
- **[Numerical]**: floating point only.
- **[Open]**: not proved.

## Summary

1. **(H1′), Fréchet differentiability relative to $\mathcal B_3$ [Proved; constants Certified].** Let $\mathcal B_3=\{P\in\mathcal B:\|P'''\|\le M_3\}$. For $P_0,P_1\in\mathcal B_3$, $g=P_1-P_0$ and odd $h\in W^{2,\infty}$:
   $$\|(\mathcal D(P_1)-\mathcal D(P_0))h\|_X\le(1-q)\big[\bar\alpha_{11}\|h'\|\|g'\|+\alpha_{12}(\|h'\|\|g''\|+\|h''\|\|g'\|)\big],$$
   $$\|S(P_1)-S(P_0)-\mathcal D(P_0)g\|_X\le\tfrac12(1-q)\big[\bar\alpha_{11}\|g'\|^2+2\alpha_{12}\|g'\|\|g''\|\big].$$
   There is no $\|g''\|^2$ term ($\alpha_{22}=0$ exactly). The proof is Lemma DIFF: PC-T3 in the path parameter, PC-A, and SC2 at type changes.
2. **Numbers [Certified].**
   - $f=0.4$, $M_3=3$: $\bar\alpha_{11}=6441.80$ (anchored; through-zero $236.68$) and $\alpha_{12}=4.5261$. So $P\mapsto\mathcal D(P)$ is Lipschitz from $(\mathcal B_3,|\cdot|_c)$ to $L(X_2,X)$ with $L_{21}\le5380.67$.
   - $f=0.6$, $M_3=10$: $\bar\alpha_{11}=13565.97$ and $\alpha_{12}=5.4871$, so $L_{21}\le11075.71$.
3. **$o(\|g\|_X)$ remainder [Proved/Certified].** By interpolation, $\|g''\|\le2\sqrt{2M_3\|g'\|}+4\|g'\|/\bar P$ on $\mathcal B_3$. So the remainder is at most $18.52\|g\|_X^{3/2}+2709.2\|g\|_X^2$ at $f=0.4$, and $40.07\|g\|_X^{3/2}+5560.3\|g\|_X^2$ at $f=0.6$. Also $\mathcal D$ is $\tfrac12$-Hölder from $(\mathcal B_3,X)$ to $L(X_2,X)$.
4. **$K_3$ invariance [Proved; Certified].** $\sup_{\mathcal B_3}\|S(P)'''\|\le qN_{c3}M+(1-q)\max(K_3^{tz},K_3^{an})$, which is $\le2.1317\le3$ at $f=0.4$ and $\le7.4375\le10$ at $f=0.6$. So $S(\mathcal B_3)\subset\mathcal B_3$, and the fixed point satisfies $\|\Pi^{*\prime\prime\prime}\|\le2.0376$ ($f=0.4$) and $\le7.1603$ ($f=0.6$). Note that $\|\hat\Pi'''\|$ is $1.9\times10^{-4}$ and $6.6\times10^{-4}$, so these bounds are crude: they come from the anchored $\mathrm{TV}_2$.
5. **$X_2$ contraction [Proved; Certified].** On $\mathcal B_3$, $|S(P_1)-S(P_0)|_c\le\theta_{\mathcal B}|P_1-P_0|_c$, with $\theta_{\mathcal B}=0.68273$ and $c\ge2.44505\times10^{-3}$ ($f=0.4$), and $\theta_{\mathcal B}=0.74377$ and $c\ge1.12520\times10^{-3}$ ($f=0.6$). So $\Pi^*$ is the unique fixed point in $\mathcal B_3$, and it is the $X_2$ limit of $S^n(\hat\Pi)$.
6. **Independent $X_2$-ball existence at $f=0.4$ [Certified].** $S$ has exactly one fixed point in $\{|P-\hat\Pi|_c\le2.3763\times10^{-6},\ \|P'''\|\le3\}$, and $\|\Pi^{*\prime\prime}-\hat\Pi''\|\le9.72\times10^{-4}$. This does not use the $M$-invariance test. At $f=0.6$ the ball version fails, because $\eta/(1-\theta)=8.28\times10^{-6}$ exceeds $c(M-\|\hat\Pi''\|)=5.46\times10^{-6}$.
7. **Classical NK in $X_2$ [Open].** It would need $P\mapsto\mathcal D(P)$ Lipschitz in $L(X_2,X_2)$. At through-zero priors the variation of $(\mathcal Dh)''$ contains $D^4V$ and the $C^2$ envelopes of every slot, $h'''$ included: one derivative is lost. Items 5 and 6 replace NK.
8. **Theorem 7′, continuation in $q$ [Proved; Certified].** For every $q\in Q_{0.4}=[0.1647226,0.1647288]$ ($\Delta q=3.1\times10^{-6}$) and $Q_{0.6}=[0.1835638,0.1835696]$ ($\Delta q=2.9\times10^{-6}$), $S_q$ has a unique fixed point $\Pi_q\in\mathcal B$. Moreover:
   - $\Pi_q\in\mathcal B_3$;
   - $q\mapsto\Pi_q$ is $C^{1,1}$ into $X$, with $\partial_q\Pi_q=(I-\mathcal D_q(\Pi_q))^{-1}(\Pi_c-\Pi_u)[\Pi_q]$;
   - it is Lipschitz into $X_2$, with constants $0.463$ and $0.593$.

   The binding test is the radius $\theta r+\eta\le r$.
9. **RESULT Thm 7 at $q_M$ [base Proved; through-zero half Certified; anchored half Open].** $\Pi_M=\tfrac5{198}p$ is an exact fixed point at $q_M=0.1270437$, with exact defect $(q-q_M)\cdot0.1086954\,p$. On $\mathcal B_M(r,M)$ the through-zero row is $\theta_{tz}(q_M)\le0.6401$ ($r=10^{-6}$, $M=10^{-3}$). Every anchored prior there has $A_0\le7.92r$. If the anchored rows obeyed the same bound, $\varepsilon\approx3.3r$ would follow [conditional]. What is missing is the anchored engine on the $D_M=0.9$ band, plus a REF reference by virtual priors beyond $\bar P$.
10. **Upstream bug found [Certified correction].** In `f9_x2.py` the closures `S2an`/`e1` bind their variables late, so every cell used the last cell's constants. Rebound per cell:
    - the anchored $M$-invariance term at $f=0.6$ is $0.0046107$ (printed $0.0040270$), still $<M=0.005$, so the conclusion stands;
    - the corrected $M_{\min}$ is $0.0044061$ (printed $0.0035140$).

---

## 1. Setting

Throughout we use scaled units and calibration $B=(s,\rho,a)=(0.8,0.5,1)$ with $n=5$. The constants are $\bar P=0.8$, $\beta=0.99$, $\kappa=0.1$, $\sigma=1$, $a=(\beta/\kappa)\bar P=7.92$ and $b=(\beta/\kappa)s\rho=3.96$. Then:
- $S_q(P)=q\Pi_c[P]+(1-q)\Pi_u[P]$, where $\Pi_c$ is affine in $P$ and $\Pi_c,\Pi_u$ do not depend on $q$.
- $\mathcal D_q(P)=q\mathcal D_c+(1-q)\mathcal U(P)$, with $\mathcal Uh=-\kappa\,DV_p[G_h]$ and $G_\varphi=-(\beta/\kappa)W_p\varphi$.

The spaces are:
- $X$: odd Lipschitz functions on $[-\bar P,\bar P]$, with $\|h\|_X=\|h'\|_\infty$;
- $X_2$: odd $W^{2,\infty}$ functions, with $|h|_c=\max(\|h'\|,c\|h''\|)$.

$\mathcal B$ is the bootstrap ball. At $f=0.4$ (`BOUND4.md`, `CLOSE45.md`) it has $r=2.72008\times10^{-6}$ and $M=1/500$. At $f=0.6$ (`F95.md`) it has $r=10^{-5}$ and $M=1/200$, with LOC cells. We set $\mathcal B_3=\mathcal B_3(M,M_3)=\{P\in\mathcal B:\|P'''\|\le M_3\}$.

$\mathcal B_3$ is convex. It is complete for $|\cdot|_c$, because Lipschitz constants are lower semicontinuous under uniform convergence. It contains $\hat\Pi$, which is a $C^2$ cubic spline with $\|\hat\Pi'''\|=1.93\times10^{-4}$ ($f=0.4$) and $6.64\times10^{-4}$ ($f=0.6$).

**Slot envelopes** (C21.md §1). We write $(|F|,|F'|,|F''|)\le(A,B,C)$:
- $G_h$: $(a,b,0)\|h'\|+(0,0,c_W')\|h''\|$, with $c_W'=(\beta/\kappa)\rho^2C_W$ (Lemma W);
- $G_{h'}$: $((\beta/\kappa),0,0)\|h'\|+(0,b,0)\|h''\|$;
- $G_{P'}$: $E_{P1}=(A_2,bM_2,c_W'M_3)$ on $\mathcal B_3$, with $A_2=(\beta/\kappa)(\hat\psi+\delta)$;
- $G_{P''}$: $E_{P2}=((\beta/\kappa)M_2,bM_3,0)$.

$D_2(\cdot,\cdot)$ and $D_3(\cdot,\cdot,\cdot)$ are the bounds of Lemma TZ3 for $|D^2V|$ and $|D^3V|$ at through-zero priors. They are multilinear with nonnegative coefficients, and symmetric. $D_2$ does not use the $C$ components.

**Prior types along a segment** (`LEMMAS.md` MV step 1). For $P_t=P_0+tg$ the field $\Delta_{t,p}=\Delta_{0,p}+tG_{g,p}$ is affine in $t$. So a fixed prior changes type at most twice, except at $p=\pm p_s(P_0)$, which we handle by continuity in $p$.

## 2. Theorem H1′ (Fréchet differentiability relative to $\mathcal B_3$)

**Lemma DIFF [Proved].** Let $P_0,P_1\in\mathcal B_3\cap C^\infty$, $g=P_1-P_0$, $P_t=P_0+tg$, let $h$ be smooth and odd, and let $p$ be fixed with $p\ne\pm p_s(P_0)$. Then $Z(t)=(\mathcal U(P_t)h)'(p)$ is Lipschitz on $[0,1]$, and
$$|Z'(t)|\le\Lambda(h,g):=\max\big(\Lambda_{tz}(h,g),\Lambda_{an}(h,g)\big)\quad\text{a.e.},$$
$$\Lambda_{tz}=\kappa\rho\big[D_3(E_h,E_g,E_{P1})+D_2(E_h,E_{g'})+D_2(E_g,E_{h'})\big],\qquad \Lambda_{an}=\rho\big[\kappa A_2\mathrm{TV2}(a,b)+2\beta\,\mathrm{TV1}(a,b)\big]\|h'\|\|g'\| .$$

*Proof.*
1. *Through-zero $t$-intervals.* By (SF),
$$Z(t)=-\kappa\rho\big[D^2V_t[G_h,G_{P_t'}]+DV_t[G_{h'}]\big].$$
   - The field family $\Delta_{t,p}$ is the convex combination of $\Delta_{t_1,p}$ and $\Delta_{t_2,p}$. This is the $m$-frame family of PC-T3, and $\Dl_t\in W^{2,\infty}$ because $P_t$ is smooth. So $t\mapsto\int v_{12}f_z$ is absolutely continuous, with derivative $D^3V_t[G_h,G_{P_t'},G_g]$, dominated by TZ3(d).
   - The slot $G_{P_t'}=G_{P_0'}+tG_{g'}$ is affine in $t$, and $D^2V_t$ is bilinear in its slots. This adds $D^2V_t[G_h,G_{g'}]$.
   - By PC-T, $\partial_tDV_t[G_{h'}]=D^2V_t[G_{h'},G_g]$.
   - The TZ3 constants depend only on the band and on $L_1,L_2$. These are uniform on $\mathcal B_3$ ($L_1=(\beta/\kappa)\rho^2C_WM$, $L_2=(\beta/\kappa)\max(C_3\rho^2M,\tfrac47\rho^3M_3)$), and $P_t\in\mathcal B_3$ by convexity.
   - The field direction $G_g$ carries the full envelope $E_g$, including $|G_g''|\le c_W'\|g''\|$. This is why $g\in W^{2,\infty}$ is needed.
2. *Anchored $t$-intervals.* Use PC-A ($K=3$) with $\omega=(t,p,\sigma)$ and the symmetries S7. These give $Z\in C^1$, with
$$Z'=-\kappa\rho\big[\langle D^2T[G_h,G_g],G_{P_t'}\rangle+\langle DT[G_h],G_{g'}\rangle+\langle DT[G_g],G_{h'}\rangle\big]$$
   (`BOUND3.md` §1). The engine sups $\mathrm{TV1}(a,b)$ and $\mathrm{TV2}(a,b)$ are taken over every anchor value of the set, the sliver included. At $f=0.6$ they are taken per LOC cell, and we take the maximum over cells. The test slots are bounded by $|G_{P'}|\le A_2$ and $|G_{g'}|\le(\beta/\kappa)\|g'\|$.
3. *Type changes.* There are at most two of them. The fields converge in $C^1$ with $\Dl''$ bounded, and the zero moves to the edge. The proof of SC2, read with $t$ in place of $p$, gives continuity of the second-variation part of $Z$, and SC1 gives continuity of the first-variation part. A continuous function that is absolutely continuous on finitely many adjacent closed intervals, with a.e. derivative bounded by $\Lambda$, is $\Lambda$-Lipschitz. $\square$

**Coefficients.** Expand $E_h$, $E_g$, $E_{h'}$, $E_{g'}$ in their per-norm parts.
- $D_3$ with two $C$-only slots vanishes, and $D_2$ with a $C$-only slot vanishes, since $m(0,0,C)=0$ and $D_2$ does not read $C$. Hence $\alpha_{22}=0$ exactly (asserted in `hp_lip`).
- $\Lambda_{tz}\le\alpha_{11}\|h'\|\|g'\|+\alpha_{12}(\|h'\|\|g''\|+\|h''\|\|g'\|)$, where
$$\alpha_{11}=\kappa\rho\big[D_3(E_h^{(1)},E_h^{(1)},E_{P1})+2D_2(E_h^{(1)},E_{h'}^{(1)})\big],$$
$$\alpha_{12}=\kappa\rho\big[D_3(E_h^{(1)},E_h^{(2)},E_{P1})+D_2(E_h^{(1)},E_{h'}^{(2)})\big].$$
- We set $\bar\alpha_{11}=\max(\alpha_{11},\Lambda_{an}/(\|h'\|\|g'\|))$.

**Theorem H1′ [Proved; constants Certified in `hp_lip_<f>.out`].** For all $P_0,P_1\in\mathcal B_3$, $g=P_1-P_0$ and odd $h\in W^{2,\infty}$:
- (a) $\|(\mathcal D(P_1)-\mathcal D(P_0))h\|_X\le(1-q)\big[\bar\alpha_{11}\|h'\|\|g'\|+\alpha_{12}(\|h'\|\|g''\|+\|h''\|\|g'\|)\big]\le L_{21}|h|_c|g|_c$, where $L_{21}=(1-q)\max(\alpha_{11}+2\alpha_{12}/c,\ \Lambda_{an})$.
- (b) $\|S(P_1)-S(P_0)-\mathcal D(P_0)g\|_X\le\tfrac12(1-q)\big[\bar\alpha_{11}\|g'\|^2+2\alpha_{12}\|g'\|\|g''\|\big]\le\tfrac12L_{21}|g|_c^2$.
- (c) By interpolation, $\|g''\|\le2\sqrt{\|g'\|\|g'''\|}+4\|g'\|/\bar P$, and $\|g'''\|\le2M_3$. Hence
$$\|S(P_1)-S(P_0)-\mathcal D(P_0)g\|_X\le C_{3/2}\|g\|_X^{3/2}+C_2\|g\|_X^2 .$$
  So $S$ is Fréchet differentiable relative to $\mathcal B_3$, in the $X$ topology, with derivative $\mathcal D(P)\in L(X)$ ($\|\mathcal D(P)\|_X\le\theta_{\mathcal B}$). Also $P\mapsto\mathcal D(P)$ is Lipschitz into $L(X_2,X)$ for $|\cdot|_c$, and $\tfrac12$-Hölder into $L(X_2,X)$ for $\|\cdot\|_X$.

*Proof.*
- (a) Smooth case: apply Lemma DIFF at every $p\ne\pm p_s(P_0)$. The difference of slopes is $(1-q)(Z(1)-Z(0))$, because $\mathcal D_c$ does not depend on $P$. Then extend to all $p$ by SC2-continuity in $p$.
- (b) Smooth case: by MV (V1), $S(P_1)(p)-S(P_0)(p)=\int_0^1\mathcal D(P_t)g(p)\,dt$. So the remainder is $\int_0^1(\mathcal D(P_t)-\mathcal D(P_0))g\,dt$, whose Lipschitz constant in $p$ is at most $\int_0^1(1-q)\Lambda(g,tg)\,dt=\tfrac12(1-q)\Lambda(g,g)$.
- Interpolation: Taylor at step $h_0\le\bar P$ on an interval of length $2\bar P$ gives $\|u'\|\le2\|u\|/h_0+h_0\|u''\|/2$; optimise in $h_0$ and apply it to $u=g'$.
- *Density.* Take the approximants of MV step 2 with a *common* $\epsilon_n$ and $\hat\Pi_n$ for both endpoints:
$$P_i^n=\hat\Pi_n+(1-\epsilon_n)(P_{i,\rm m}-\hat\Pi_n).$$
  - Then $g^n=(1-\epsilon_n)g_{\rm m}$, so $\|g^{n\prime}\|\le\|g'\|$ and $\|g^{n\prime\prime}\|\le\|g''\|$. Also $P_i^n\in\mathcal B_3$, because dilation and mollification do not increase $\|P''\|$ or $\|P'''\|$, and $\|\hat\Pi_n'''\|\le\|\hat\Pi'''\|\le M_3$.
  - By Lemma C and SC1, $S(P_i^n)\to S(P_i)$ and $\mathcal D(P_i^n)h^n\to\mathcal D(P_i)h$ pointwise.
  - Lipschitz constants are lower semicontinuous. $\square$

**What is not claimed.**
- $P\mapsto\mathcal D(P)$ continuous in $L(X)$ is **[Open]**. The $\alpha_{12}\|h''\|\|g'\|$ term needs $h\in X_2$; the anchored part alone would be Lipschitz in $L(X)$.
- $\mathcal B_3$ is not open in $X$ or $X_2$. So RESULT's (H1) in its literal form, $C^1$ on an open set of $C^1$, is replaced by (H1′). Theorem 7′ uses only (H1′).

## 3. The $X_2$ mean value and contraction

**Proposition X2-MV [Proved; Certified].** For $P_0,P_1\in\mathcal B_3$,
$$\operatorname{Lip}(S(P_1)'-S(P_0)')\le\theta_2\|g''\|+C_{21}\|g'\| .$$
Hence $|S(P_1)-S(P_0)|_c\le\theta_{\mathcal B}|g|_c$ for $c=(\theta_{\mathcal B}-\theta_2)/C_{21}$.

*Proof.*
- Smooth case: by literal S1\*, $t\mapsto S(P_t)'(p)$ is continuous and differentiable except at two points, with derivative $(\mathcal D(P_t)g)'(p)$. So $S(P_1)'-S(P_0)'=\int_0^1(\mathcal D(P_t)g)'dt$, and Theorem C21 at $P_t\in\mathcal B_3$ bounds the Lipschitz constant.
- General case: by MV, $S(P^n)'\to S(P)'$ uniformly; then use lower semicontinuity. $\square$

The numbers are recomputed in `hp_lip` at $M_2=M$ and the chosen $M_3$:

| | $f=0.4$, $M_3=3$ | $f=0.6$, $M_3=10$ |
|---|---|---|
| $\theta_{\mathcal B}$ | 0.6827305 | 0.7437663 |
| $\theta_2$ (tz / an) | 0.40153857 / 0.27824607 | 0.43605436 / 0.28791759 |
| $C_{21}$ (tz / an) | 9.6076 / 115.00446 | 39.239 / 273.47346 |
| $c$ | $\ge2.4450524\times10^{-3}$ | $\ge1.1251986\times10^{-3}$ |
| $\|(I-\mathcal D)^{-1}\|_{X_2}$ | $\le3.1518945$ | $\le3.9026873$ |

## 4. Lemma K3: third-derivative invariance

**Lemma K3 [Proved; Certified].** For $P\in\mathcal B_3(M,M_3)$,
$$\|S(P)'''\|\le qN_{c3}M+(1-q)\max(K_3^{tz},K_3^{an}),$$
$$K_3^{tz}=\kappa\rho^3\big[D_3(E_{P1},E_{P1},E_{P1})+3D_2(E_{P1},E_{P2})+T_{tz}\tfrac\beta\kappa M_3\big],$$
$$K_3^{an}=\rho^3\big[\kappa\,\mathrm{TV2}(A_2,bM)A_2+3\beta\,\mathrm{TV1}(A_2,bM)M+\beta T_{an}M_3\big],$$
$$N_{c3}=\big[(1+\beta+\sigma\kappa)\rho^2+\beta\rho^5\big]\|f_e'\|_1=\tfrac{10}3\big[(1+\beta+\sigma\kappa)\rho^2+\beta\rho^5\big]\le1.84479 .$$

*Proof.*
- (a) *Constrained block.* By `BOUND2.md` Lemma 7, $(\mathcal Ah)''(p)=\rho^2\int h''(t)f_{\rho e}(t-\rho p)\,dt$, so $|(\mathcal Ah)'''|\le\rho^3\|h''\|\|f_{\rho e}'\|_1=\rho^2\|f_e'\|_1\|h''\|$.
  - Similarly $|(\mathcal A^2h)'''|\le\rho^6\|h''\|\|f_{\rho e'}'\|_1=\rho^5\|f_e'\|_1\|h''\|$, using $f_{\rho^2e+\rho e'}=f_{\rho^2e}*f_{\rho e'}$.
  - Here $e$ is a sum of four $U[-0.2,0.2]$. Its density is unimodal and symmetric, so $\|f_e'\|_1=2f_e(0)=2\cdot\frac{2/3}{0.4}=\frac{10}3$ (exact).
- (b) *Through-zero.* For smooth $P$, Corollary K gives $\Pi_u''=-\kappa\rho^2\big[D^2V_p[G_{P'},G_{P'}]+DV_p[G_{P''}]\big]$ on type intervals. Write the difference between $p$ and $p'$ in the Lipschitz form of C21 §5:
  - the field changes by $\rho\int_p^{p'}G_{P',s}\,ds$ (PC-T3 for the $D^2V$ part and PC-T for the $DV$ part);
  - the slots change by $\rho\int G_{P''}$ and $\rho\int G_{P'''}$;
  - Lemma TZ3 and $\|T\|\le T_{tz}$ bound the result.
- (c) *Anchored.* PC-A ($K=3$) gives $\Pi_u'''=-\kappa\rho^3\big[\langle D^2T[G_{P'},G_{P'}],G_{P'}\rangle+3\langle DT[G_{P'}],G_{P''}\rangle+\langle T,G_{P'''}\rangle\big]$, using S7.
  - At $f=0.4$ the $\mathrm{TV}$'s with envelope $(A_2,bM)$ are the certified `gp` sups: $17.442$ and $513.54$.
  - At $f=0.6$ we use inclusion per cell: $\mathrm{TV}_k(A_2,bM)\le t^k\,\mathrm{TV}_k(a,b)$, with $t=\max(A_2/a,M)$.
- (d) *Switch.* $\Pi_u''$ is continuous at $\pm p_s$ (SC2, SC1).
- (e) *Density.* For $P\in\mathcal B_3$, $P''$ is uniformly continuous, so $P^n\to P$ in $X_2$. By Proposition X2-MV, $S(P^n)''\to S(P)''$ uniformly; then use lower semicontinuity. $\square$

**Numbers [Certified, `hp_lip`].**
- $f=0.4$, $M_3=3$: $K_3^{tz}=0.8007$ and $K_3^{an}=2.5514$, so $K_3\le2.13174\le3$.
- $f=0.6$, $M_3=10$: $K_3^{tz}=3.2296$ and $K_3^{an}=9.1077$, so $K_3\le7.4375\le10$.
- Bisection gives invariant levels $M_3^*=2.03757$ ($f=0.4$) and $7.16033$ ($f=0.6$).

**Theorem X2-C [Proved; Certified].** $S$ maps $\mathcal B_3$ into itself:
- $S(\mathcal B)\subset\mathcal B$ is the certified bootstrap;
- $K_3\le M_3$ gives the third-derivative bound.

It is a $|\cdot|_c$ contraction with factor $\theta_{\mathcal B}$. So its unique fixed point in $\mathcal B_3$ is $\Pi^*$, the unique fixed point in $\mathcal B$. Applying the same argument to $\mathcal B_3(M,M_3^*)$ gives $\|\Pi^{*\prime\prime\prime}\|\le M_3^*$. So the fixed point does lie in the $W^{3,\infty}$ class, by an invariance argument in the bootstrap's style. The bound is crude, about $10^4$ times $\|\hat\Pi'''\|$, because it is driven by the anchored $\mathrm{TV2}$ as $A_0\downarrow0$. The class constants are robust: $\theta_2$ does not depend on $M_3$, and $C_{21}^{tz}$ stays below $C_{21}^{an}$ up to $M_3=10$.

## 5. $X_2$-ball existence, and why not NK

**$X_2$ ball [Certified at $f=0.4$; fails at $f=0.6$].**
- Let $d=|S(\hat\Pi)-\hat\Pi|_c\le\max(\eta,c\|\delta''\|)=7.53932\times10^{-7}$, where $\|\delta''\|\le3.0835\times10^{-4}$.
- Then $r_2=d/(1-\theta_{\mathcal B})\le2.37631\times10^{-6}\le r$, and $\|\hat\Pi''\|+r_2/c=9.992\times10^{-4}\le M$. So $\{|P-\hat\Pi|_c\le r_2,\ \|P'''\|\le3\}\subset\mathcal B_3$ is mapped into itself.
- $S$ therefore has exactly one fixed point there, with $|\Pi^*-\hat\Pi|_c\le2.37631\times10^{-6}$ and $\|\Pi^{*\prime\prime}-\hat\Pi''\|\le9.719\times10^{-4}$.
- This does not use the $M$-invariance bisection. It is the $X_2$ existence–uniqueness statement that NK in $X_2$ would have given.
- At $f=0.6$, $\eta/(1-\theta)=8.28\times10^{-6}$ exceeds $c(M-\|\hat\Pi''\|)=5.46\times10^{-6}$, so only the $\mathcal B$-bootstrap form (Theorem X2-C) holds there.

**NK in $X_2$ [Open, structural].** C21.md asks for $L_{X_2}\le6.64\times10^4$ ($f=0.4$) and $\le6.91\times10^3$ ($f=0.6$) for $P\mapsto\mathcal D(P)$ in $L(X_2,X_2)$. We certify only the $L(X_2,X)$ constant $L_{21}$ ($5380.7$ and $11075.7$). The $X_2\to X_2$ constant would require bounding the $P$-variation of (1.1) at through-zero priors. That variation contains:
- $D^4V$, whose TZ-type bound needs the $C$ envelope of every slot, including $|G_{h'}''|$, which involves $h'''$;
- $D^3V[G_h,G_{P'},G_{g'}]$, which needs $|G_{g'}''|$, which involves $g'''$.

So $\mathcal D$ loses one derivative and is not Lipschitz into $L(X_2,X_2)$ on any bound we can prove. Theorem X2-C and the $X_2$ ball give the same conclusions without NK. Note also that $L_{21}$ at $f=0.6$ already exceeds the $X_2$ NK threshold.

## 6. Theorem 7′: continuation in $q$ around $q_N$

Since $S_q(P)=S_{q_N}(P)+(q-q_N)(\Pi_c-\Pi_u)[P]$ exactly, every certified row is affine in $q$. `hp_cont` evaluates them with $q\in Q=[q_N-\Delta q,q_N+\Delta q]$ as an interval. The defect satisfies
$$\eta(q)\le\eta(q_N)+|q-q_N|\,D_{\mathcal B},\qquad D_{\mathcal B}=\sup_{\mathcal B}\big(\|\Pi_c[P]'\|+\|\Pi_u[P]'\|\big)\le\big[(1+\beta+\sigma\kappa)\rho p_{\max}-\beta\rho^2p_{\min}+\kappa\big]+\kappa\rho T_{\max}A_2,$$
where $p_{\min/\max}$ are the slope bounds of $\mathcal B$. The values are $D_{\mathcal B}\le0.14685$ ($f=0.4$) and $0.15196$ ($f=0.6$).

**Theorem 7′ [Proved; Certified, `hp_cont_<f>.out`].** Let $Q_{0.4}=[0.1647226001,0.1647288001]$ and $Q_{0.6}=[0.1835637767,0.1835695767]$. For every $q\in Q_f$:
1. $\theta(Q)<1$ ($0.6827354$ and $0.7437711$).
2. $\theta(Q)r+\eta(Q)\le r$ ($2.71964\times10^{-6}\le2.72008\times10^{-6}$ and $9.99998\times10^{-6}\le10^{-5}$).
3. $\sup_{\mathcal B}\|S_q(P)''\|\le M$ ($0.00144214$ and $0.0046107$).
4. $K_3(Q)\le M_3$ ($2.1317$ and $7.4375$).
5. $\theta_2(Q)<\theta(Q)$.

The NL and $G'>0$ caps are conditions on $P$ only and do not depend on $q$. Hence:
- (i) $S_q$ has exactly one fixed point $\Pi_q$ in $\mathcal B$. It lies in $\mathcal B_3(M,M_3)$ and gives an exact stationary MPBE with D1 stage play, as in `BOUND4.md`/`CLOSE45.md`/`F95.md`, whose hypotheses concern $\mathcal B$ only.
- (ii) $\|\Pi_q-\Pi_{q'}\|_X\le D_{\mathcal B}|q-q'|/(1-\theta)$ ($0.4629$ and $0.5930$), and the same with $|\cdot|_c$.
- (iii) $q\mapsto\Pi_q\in X$ is $C^{1,1}$, with
$$\partial_q\Pi_q=(I-\mathcal D_q(\Pi_q))^{-1}(\Pi_c-\Pi_u)[\Pi_q],\qquad\|(I-\mathcal D_q)^{-1}\|_X\le3.152\ \text{and}\ 3.903 .$$

*Proof.*
- (i), (ii): the uniform contraction principle in $X$ (bootstrap) and in $|\cdot|_c$ (Theorem X2-C with $q\in Q$).
- (iii), derivative: put $w_\tau=\Pi_{q+\tau}-\Pi_q$. By Theorem H1′(b) and (ii),
$$(I-\mathcal D_q(\Pi_q))w_\tau=\tau(\Pi_c-\Pi_u)[\Pi_{q+\tau}]+O(\tau^2)\quad\text{in }X .$$
  Then $\Pi_c$ is affine and bounded, and $\Pi_u$ is $N_U$-Lipschitz on $\mathcal B$ (MV with $q=0$). So $w_\tau/\tau$ converges.
- (iii), Lipschitz derivative: with $y_q=\partial_q\Pi_q\in X_2$ (the $X_2$ inverse of C21),
$$\|y_q-y_{q'}\|_X\le K_X\big[(N_c+N_U)\big(\|\Pi_q-\Pi_{q'}\|_X+|q-q'|\,\|y_{q'}\|_X\big)+L_{21}|\Pi_q-\Pi_{q'}|_c|y_{q'}|_c\big].\ \square$$

The binding test is the radius $\theta r+\eta\le r$: $\Delta q\approx(1-\theta)r-\eta$ divided by $D_{\mathcal B}$. The interval is tiny, $3\times10^{-6}$ against a gap $\bar q-q_M=0.094$. Widening it needs a larger certified ball, that is, a smaller defect $\eta$ at a re-solved base point. This is the same route as `F95.md`.

## 7. RESULT Theorem 7 at $q_M$: what is proved and what is missing

**Base point [Proved; `hp_qm.out`].**
- $D_M=1-\rho(1-s)=\tfrac9{10}$, $\psi_M=\kappa(D_M/s-1)/(\beta\rho)=\tfrac5{198}$, $k=\tfrac54$ and $k\bar P=1$: the switch prior is exactly $\bar P$, so every prior is through-zero.
- $R=\lambda^*(D_M)=0.9154759474$.
- $\Pi_u[\Pi_M]=\psi_up$ with $\psi_u=\beta\rho R\psi_M$, and $\Pi_c[\Pi_M]=\psi_cp$.
- $q_M=(\psi_M-\psi_u)/(\psi_c-\psi_u)=0.12704374689$, which equals $G_0/(G_0-G_1)$ of `h_H2_bound` (asserted).
- The defect is exact: $S_q(\Pi_M)-\Pi_M=(q-q_M)(\psi_c-\psi_u)p$, with $\psi_c-\psi_u=0.1086954395$ and $\delta''=0$.

**Through-zero half [Certified].** On $\mathcal B_M(r,M)=\{\|P-\Pi_M\|_X\le r,\ \|P''\|\le M\}$ we use the band $\Dl\in D_M\pm br$, the TZ1′/TZ3 constants, $|c|=(\beta/\kappa)\psi_M$ and $\varepsilon_g=(\beta/\kappa)r$. Then:

| $r$ | $M$ | $N_{tz}^U$ | $\theta_{tz}(q_M)$ | $S_2^{tz}(q_M)$ |
|---|---|---|---|---|
| $10^{-6}$ | $10^{-3}$ | 0.593600 | 0.640141 | $3.599\times10^{-4}$ |
| $10^{-5}$ | $10^{-2}$ | 0.629161 | 0.671184 | $3.653\times10^{-3}$ |
| $10^{-3}$ | $10^{-3}$ | 0.603549 | 0.648826 | $3.726\times10^{-4}$ |

For comparison, at the point $\Pi_M$ itself, H1.md's constant-$\gamma$ bound is $\theta_B\le0.73702$.

**Anchored priors.** On $\Pi_M$, $\Delta_{\Pi_M,p}(-1)=-(1-D_M)(1+kp)\le0$ for $|p|\le\bar P$, and $|\Delta_{P,p}-\Delta_{\Pi_M,p}|\le ar$. So every anchored prior of every $P\in\mathcal B_M$ has $A_0\in(0,ar]$. These are only the sliver and switch-layer priors, and they appear as soon as $q>q_M$.

**Conditional $\varepsilon$ [not certified].** Suppose the anchored rows on $\mathcal B_M$ were at most the through-zero rows. The bootstrap with exact defect would then give $\varepsilon(r)=(1-\theta(q_M))r/\big((\psi_c-\psi_u)+(N_c-N^U)r\big)$. This is $\approx3.3r$: for example $\varepsilon=3.3\times10^{-6}$ at $r=10^{-6}$ and $2.9\times10^{-3}$ at $r=10^{-3}$, $M=10^{-2}$. The NL cap $r<0.379\psi_M=0.00957$ holds.

**Still needed for a certified $\varepsilon$ [Open].**
1. The anchored engine (BOUND3 Prop. 4 and CLOSE45 Prop. S) run on the band $D_M\pm br$, for $A_0\in(0,ar]$. It must give $\mathrm{TV0},\mathrm{TV1},\mathrm{TV2}$ for the envelopes std, mix, gt and gp. The current engine is tuned to $D_L\approx0.936$: its profile tables, and `lstar=0.932` in `l5_sliver.layer_constants` (while $\lambda^*(0.9)=0.9155$).
2. A reference for Lemma REF. On $\Pi_M$ the set of anchored priors is empty ($d_{0,\max}=k\bar P-1=0$), so the shifted linear reference must use virtual priors $p'>\bar P$ of the linear field. This needs BOUND2-type data $N_{1,\rm ref},N_2,N_3$ at $D_M$, and `l4_b2_core.Calib` asserts $d_{0,\max}>0$.
3. The $G'>0$ cap at $D_M$.

With items 1–3 in hand, `hp_qm` and `hp_cont` give the certified $\varepsilon$ directly. Then Theorem H1′ on $\mathcal B_{M,3}$ gives the branch as $C^{1,1}$ on $[q_M,q_M+\varepsilon)$. This is RESULT Thm 7 with (H1) replaced by (H1′), and with (H2) given by the row $\theta<1$.

## 8. Upstream correction (`f9_x2.py`, $f=0.6$)

In `f9_x2.py` lines 148–153, `e1` and `S2an` are defined inside the cell loop without default arguments. They are called only after the loop (lines 177 and 186), so every cell used the *last* cell's `Tan`, `eg`, `dl`, `TV2N` and `TV1gt`.

Rebinding per cell (`hp_common.load`) gives:
- the anchored $M$-invariance term is $0.00461067$ (printed $0.00402697$);
- $M_{\min}$ is $0.00440607$ (printed $0.00351403$).

The theorem is unaffected, because $0.00461067<M=0.005$. The $\theta_{\mathcal B}$ row of that file is computed inside the loop and is correct; we reproduce it to 8 digits. Any later use of $M_{\min}=0.0035$ at $f=0.6$ should use $0.00441$ instead. The rows of `c21_tz.py` bind per cell and are reproduced exactly. At $f=0.4$ there is a single row, so the issue does not arise.

## 9. LaTeX (paper notation)

```latex
\paragraph{Differentiability on $\mathcal B_3$.}
Let $\mathcal B_3=\{P\in\mathcal B:\|P'''\|_\infty\le M_3\}$ and $|h|_c=\max(\|h'\|_\infty,c\|h''\|_\infty)$.
\begin{theorem}[(H1$'$)]\label{thm:H1prime}\status{Proved; constants Certified}
For $P_0,P_1\in\mathcal B_3$, $g=P_1-P_0$ and odd $h\in W^{2,\infty}$,
\[
\|(\mathcal D(P_1)-\mathcal D(P_0))h\|_X\le(1-q)\big[\bar\alpha_{11}\|h'\|\|g'\|+\alpha_{12}(\|h'\|\|g''\|+\|h''\|\|g'\|)\big],
\]
\[
\|S(P_1)-S(P_0)-\mathcal D(P_0)g\|_X\le\tfrac12(1-q)\big[\bar\alpha_{11}\|g'\|^2+2\alpha_{12}\|g'\|\|g''\|\big]
\le C_{3/2}\|g\|_X^{3/2}+C_2\|g\|_X^2 .
\]
At $f=0.4$ ($M_3=3$): $\bar\alpha_{11}=6441.80$, $\alpha_{12}=4.5261$, $C_{3/2}=18.52$, $C_2=2709.2$, and
$P\mapsto\mathcal D(P)$ is $5380.7$-Lipschitz from $(\mathcal B_3,|\cdot|_c)$ to $L(X_2,X)$. At $f=0.6$ ($M_3=10$):
$13565.97$, $5.4871$, $40.07$, $5560.3$ and $11075.7$.
\end{theorem}
\begin{proof}[Idea]
Along $P_t=P_0+tg$ the field $\Delta_{t,p}$ is affine in $t$, so each prior changes type at most twice. On through-zero
pieces $\partial_t(\mathcal U(P_t)h)'=-\kappa\rho[D^3V_t[G_h,G_{P_t'},G_g]+D^2V_t[G_h,G_{g'}]+D^2V_t[G_{h'},G_g]]$
(Lemma PC-T3 in $t$), bounded by Lemma TZ3; on anchored pieces the same with $\langle D^2T\cdot\rangle$ (Lemma PC-A,
engine bounds $\TV_1,\TV_2$); at type changes continuity follows from Lemma SC2. Integrate in $t$, then pass to general
$P,h$ by mollification inside $\mathcal B_3$ and lower semicontinuity of $\Lip$.
\end{proof}
\begin{proposition}[$W^{3,\infty}$ invariance and $X_2$ contraction]\status{Proved; Certified}
$\sup_{\mathcal B_3}\|S(P)'''\|\le qN_{c3}M+(1-q)\max(K_3^{tz},K_3^{an})$, which is $\le2.132<3$ ($f=0.4$) and
$\le7.438<10$ ($f=0.6$), and $|S(P_1)-S(P_0)|_c\le\theta_{\mathcal B}|P_1-P_0|_c$ on $\mathcal B_3$. Hence the fixed
point $\Pi^*$ lies in $\mathcal B_3$, with $\|\Pi^{*\prime\prime\prime}\|\le2.038$ and $7.160$ respectively.
\end{proposition}
\begin{theorem}[continuation in $q$]\label{thm:cont}\status{Proved; Certified}
For every $q\in[0.1647226,0.1647288]$ ($f=0.4$) and $q\in[0.1835638,0.1835696]$ ($f=0.6$), $S_q$ has a unique
fixed point $\Pi_q\in\mathcal B$, which lies in $\mathcal B_3$ and gives an exact stationary MPBE with D1 play; the map
$q\mapsto\Pi_q$ is $C^{1,1}$ into $X$ with $\partial_q\Pi_q=(I-\mathcal D_q(\Pi_q))^{-1}(\Pi_c-\Pi_u)[\Pi_q]$.
\end{theorem}
\noindent At $q_M$ the base point $\Pi_M=\tfrac5{198}p$ and its defect $(q-q_M)(\psi_c-\psi_u)p$ are exact, and the
through-zero rows are certified ($\theta_{tz}(q_M)\le0.6401$); the anchored rows on the $D_M$ band are \status{Open}.
```

## 10. Reproduction

```
cd gap-eq/code
python3 -B hp_lip.py 0.4 ; python3 -B hp_lip.py 0.6     # hp_lip_<f>.out (1 s each)
python3 -B hp_cont.py 0.4 ; python3 -B hp_cont.py 0.6   # hp_cont_<f>.out (2 s each)
python3 -B hp_qm.py                                      # hp_qm.out (1 s)
```

Inputs, read only: `l4_b2_cert_0.4.out`, `f9_b2_cert_0.6.out`, `l5_b3_nk2.out`, `l5_b4_x2_0.4.out`, `f9_x2_0.6.out`, `f9_b1_run_0.6.out`, `l4_b4_anch_0.4.json`, `l5_sliver_0.4.json`, `f9_anch_0.6.json`, `b4_cw.out` and `c21_w3.out`.
- The scripts assert that they reproduce the certified rows at $q_N$: $\theta_{\mathcal B}=0.6827305$ and $0.7437663$; $S_2^{tz}=0.000831997$ and $0.00217354$; $S_2^{an}(0.4)=0.00144213$.
- They also assert that $\alpha_{22}=0$ and that every envelope inclusion holds.
- Run them without `python -I`, since they import neighbouring modules.
