# CERT.md Section 4, item 4: the fixed point in $W^{2,\infty}$, hypothesis (R), and existence at $f=0.4$

> Status labels inside this note are superseded by the companion: what is proved and what remains a hypothesis is stated in its appendix and in its status table. Paths `gap-eq/code/...` mean `code/gapeq/` and `code/qm/`.

Code (all new, in `gap-eq/code/`; each script writes a `.out` next to it):
- `b4_cw.py`: the window constant $C_W$ of Lemma W (`b4_cw.out`, 4 s).
- `b4_anch.py`: the anchored-stage engine of `BOUND3.md` Prop. 4 (`b3_core.anchored_cell`, unchanged), run at the five envelopes this file needs (`b4_anch_0.4.out`, `.json`, 400 s).
- `b4_x2.py`: the assembly. It covers the through-zero lemmas TZ1–TZ2, $\theta_{\mathcal B}$, the contraction and invariance tests, $\theta_2$, $C_{21}$ and the defect in $X_2$ (`b4_x2_0.4.out`, 1 s).
- The same scripts at $f=0.95$: `b4_anch_0.95.*` and `b4_x2_0.95.out`, where the verdict is FAIL (§7).
- `b4_num.py`: a floating-point check of the scale of $\|S(\Pi)''\|$ (`b4_num_0.4.out`, 100 s, not certified).

We use numpy and mpmath only. We reuse `b1_core.py`, `b2_core.py` and `b3_core.py` unchanged. We edited no existing file and did not touch the paper.

Status labels are those of `BOUND3.md`: **[Proved]**, **[Sketched]** (outline only; listed in §8), **[Certified]** (outward-rounded `mpmath.iv`, given the lemmas it rests on), **[Numerical]**, **[Conjecture]**. Units are the scaled units of `BOUND2.md`: $z\in[-1,1]$, $\bar P=0.8$, $a=(\beta/\kappa)\bar P=7.92$, $b=(\beta/\kappa)s\rho=3.96$. Calibration is $B=(0.8,0.5,1)$, $n=5$, $f=0.4$, $q=q_N$. Printed upstream numbers are rounded outward by one unit in their last digit before use.

## Summary

1. **Route [Proved, abstract].** We do not run Newton–Kantorovich in $W^{2,\infty}$, because its Lipschitz constant would need a third variation of the path through the switch layer. Instead we use a bootstrap on $\mathcal B=\{P\text{ odd}:\|P-\hat\Pi\|_X\le r,\ \|P''\|_\infty\le M\}$ with $r=2.7191\times10^{-6}$ and $M=2\times10^{-3}$. If $\sup_{\mathcal B}\|\mathcal D(P)\|_X=\theta_{\mathcal B}<1$, $\eta\le(1-\theta_{\mathcal B})r$ and $S(\mathcal B)\subset\{\|P''\|\le M\}$, then $S$ is an $X$-contraction of the complete set $\mathcal B$. No Lipschitz constant $L_{\mathcal D}$ is needed, so (TZ) is not needed.
2. **Uniform derivative bound [Certified, given §8].** $\theta_{\mathcal B}\le\mathbf{0.68273}$. The parts are: through-zero priors $0.68273$, anchored priors $0.63416$, and the constrained block $q_NN_c=0.15813$. The through-zero part is bounded directly on $\mathcal B$ (Lemmas W, TZ1, TZ2), not as a perturbation of $\Pi_L$.
3. **Contraction [Certified].** $\eta/(1-\theta_{\mathcal B})=1.2835\times10^{-6}\le r=2.7191\times10^{-6}$.
4. **Invariance of $K_M$ [Certified].** $\sup_{P\in\mathcal B}\|S(P)''\|_\infty\le1.443\times10^{-3}<M$. Also $\|\hat\Pi''\|_\infty=2.7313\times10^{-5}\le M$, computed exactly from the rational spline. The smallest self-consistent level is $M_{\min}\le1.1731\times10^{-3}$. Numerically $\|S(\Pi)''\|\approx2\times10^{-5}$ near $\hat\Pi$, so these bounds are conservative by a factor of about 50 [Numerical].
5. **Item (A) [Certified].** $\theta_2\le\mathbf{0.31807}$ at every prior. $C_{21}\le\mathbf{115.0}$ at anchored priors. $C_{21}$ at through-zero priors is **open**: it needs a derivative of $\partial^2_mW_p\Pi'$, which behaves like $\mathrm{osc}(\Pi'')/(\text{edge}-|m|)$ in the switch layer. With the weight $c=3.17\times10^{-3}$, $\|(I-\mathcal D)^{-1}\|_{X_2}\le3.152$ holds on the anchored part only. The existence proof does not use this bound.
6. **Item (B) [Certified].** $\|\delta'\|\le4.072\times10^{-7}$ and $\|\delta''\|\le3.086\times10^{-4}$ (crude, from item 4). The bootstrap does not need $\delta''$.
7. **Item (C) [Certified, given §8].** (TZ) is discharged, in the sense that it is no longer needed: the through-zero/switch-layer contribution to $\|\mathcal D(P)\|_X$ is bounded uniformly on $\mathcal B$. $S$ has a unique fixed point $\Pi^*$ in $\mathcal B$, with $\|\Pi^{*\prime}-\hat\Pi'\|_\infty\le1.2835\times10^{-6}$. On this ball (NL) and $G'>0$ hold (`BOUND3.md`).
8. **Item (D) [Certified, given §8].** $\Pi^*\in W^{2,\infty}$ with $\|\Pi^{*\prime\prime}\|_\infty\le1.1731\times10^{-3}$. By Lemma W, $H_p,G_p\in C^{1,1}(I)$ at every reachable prior, which is (R) with the trivial partition. `RESULT.md` Thm 3 then gives an exact stationary MPBE of the continuous model at $f=0.4$, with D1 stage play at every reachable prior and no backfiring hike.
9. **(H1) [reduced].** For this existence claim, (H1) is replaced by the pointwise-Gateaux statement S1*: along segments in $\mathcal B$, $t\mapsto S(P_t)'(p)$ is continuous and has derivative $(\mathcal D(P_t)h)'(p)$ except at countably many $t$. The certified bounds supply the domination. Fréchet $C^1$ (needed only for `RESULT.md` Thm 7) is not addressed.
10. **Still conditional.** The claim rests on S1*, Lemma W's edge regime, TZ1–TZ2, AN, REF, `BOUND3.md` S2–S7, `BOUND2.md` S1–S3, `BOUND1.md` §6 and the paper's Lemma P band (§8). At $f=0.95$ the same route fails [Certified FAIL, §7]: the through-zero bound needs $M<4.4\times10^{-4}<\|\hat\Pi''\|$, and the anchored bound needs $\varepsilon_0\lesssim10^{-7}$.

---

## 1. Why not Newton–Kantorovich in $W^{2,\infty}$, and what replaces it

`BOUND2.md` Lemma 9 transfers $\|(I-\mathcal D)^{-1}\|$ from $X$ (odd Lipschitz, $\|h\|_X=\|h'\|_\infty$) to $X_2$ (odd $W^{2,\infty}$) if
$$\|(\mathcal Dh)''\|_\infty\le\theta_2\|h''\|_\infty+C_{21}\|h'\|_\infty,\qquad\theta_2<1 .$$
Newton–Kantorovich in $X_2$ also needs a Lipschitz constant of $P\mapsto\mathcal D(P)$ in $\mathcal L(X_2)$. That is a bound on $\delta_g(\mathcal Dh)''$, which involves $D^3T$, a fourth variation of the path functional $P$. At through-zero priors it also involves the $p$-derivative of the switch layer. We have neither, and the singularity in §5 suggests the second does not exist as a bounded quantity.

**The bootstrap [Proved].** Let $K_M=\{P:\|P''\|_\infty\le M\}$ and $\mathcal B=\bar B^X_r(\hat\Pi)\cap K_M$ (odd $P$).
- $\mathcal B$ is convex. It is closed in $X$, because a uniform limit of $P_n'$ with $\mathrm{Lip}(P_n')\le M$ has $\mathrm{Lip}\le M$. So $\mathcal B$ is complete.
- Suppose (i) $\|\mathcal D(P)\|_X\le\theta_{\mathcal B}<1$ for every $P\in\mathcal B$, (ii) the mean-value inequality $\|S(P_1)-S(P_2)\|_X\le\sup_{t}\|\mathcal D(P_t)\|_X\|P_1-P_2\|_X$ holds on segments of $\mathcal B$ (this is S1*, §6), (iii) $\eta=\|S(\hat\Pi)-\hat\Pi\|_X\le(1-\theta_{\mathcal B})r$, and (iv) $S(\mathcal B)\subset K_M$.
- Then $S(\mathcal B)\subset\mathcal B$ and $S$ is a $\theta_{\mathcal B}$-contraction there. Banach's theorem gives a unique fixed point $\Pi^*\in\mathcal B$, with $\|\Pi^*-\hat\Pi\|_X\le\eta/(1-\theta_{\mathcal B})$.
- Moreover, if $\|S(P)''\|\le F(\|P''\|)$ on $\mathcal B$ with $F$ convex, $F(0)>0$ and $F(M)<M$, then $\|\Pi^{*\prime\prime}\|\le M_{\min}$, the unique root of $F(M)=M$ in $(0,M)$. Our $F$ is a polynomial in $M$ with nonnegative coefficients.

Compared with `BOUND3.md`, the hypothesis changes from "$L_{\mathcal D}$ on an $X$-ball is small" (which needed (TZ)) to "$\|\mathcal D(P)\|_X<1$ uniformly on $\mathcal B$". The second can be proved non-perturbatively, prior by prior, using only first and second variations of the path and the a priori bound $\|P''\|\le M$.

## 2. Lemma W (second derivative of the window operator)

**Lemma W.** For $F\in W^{2,\infty}([-s,s])$, $|\partial_m^2\,\E[F(e)\mid z=m]|\le C_W\|F''\|_\infty$ with $C_W\le\mathbf{6.92736}$ (`b4_cw.out`).
- The interior closed form, for $|m|\le0.6$, is [Proved]:
$$E''=\big[G_b'f_b-G_a'f_a+(G_b-E)f_b'-(G_a-E)f_a'-2E'(f_b-f_a)\big]/Z,$$
from the representation of `b1_core.Dm_box`.
- The constant on $|m|\le0.6$ is [Certified]: 3000 interval cells, $Z$ bounded below by $F_e(b^{lo})-F_e(a^{hi})$, and a sup of $6.9274$ at $m\to0.6$ ($1.33$ at $m=0$).
- The edge regime $|m|\ge0.6$ has bound $2/3$ [Sketched, S-W].
- A float finite-difference check on 3 test functions at 50 points gives a ratio of $0.667$ [Numerical].

**Consequences.**
- $W_p$ maps $W^{2,\infty}$ into $C^{1,1}(I)$, with $|\partial_m^2W_pF|\le\rho^2C_W\|F''\|$.
- On $K_M$: $|\Dl_p'|=(\beta/\kappa)|\partial_m^2W_pP|\le L_D:=(\beta/\kappa)\rho^2C_WM=0.034290$.
- With $X=(P-\beta\mathcal AP)/\kappa\in W^{2,\infty}$: $H_p=sm+G_p+\tfrac\beta\kappa W_pP$ and $G_p=W_p(X+\sigma P)$ are in $C^{1,1}(I)$. This is (R) of `RESULT.md` Thm 3 with the trivial partition, and the local coefficients $H_p',G_p'$ are Lipschitz.

## 3. Through-zero priors on $K_M$ (Lemmas TZ1, TZ2)

At a through-zero prior the path starts at the zero $m_0$ of $\Delta_p$, where $\lambda=\lambda^*(\Dl(m_0))$, and the path field $\Dl$ is no longer constant. Every $P\in\mathcal B$ has $\|P-\Pi_L\|_X\le\delta=r+\varepsilon_0=4\times10^{-6}$. So `b3_core.Ball` gives $\Dl\in[D_-,D_+]=[0.9362489,0.9362806]$ and $|\Dl'|\le L_D$ on $K_M$. We write $c_\mp=1-D_\pm$, $\lambda\in[\lambda^*(D_-),\lambda^*(D_+)]$, $x=2\lambda-1\in[0.886184,0.886235]$, and
$$B_{lo/hi}=1+D_\mp(x_{hi/lo}^{-2}-1),\quad g=B_{lo}/c_+=19.698,\quad g'=\frac{D_-}{x_{hi}^2c_+}=18.698,\quad \Phi_{D,hi}=1.007309,\quad b_{hi}=0.064217 .$$

**Lemma TZ1 [Sketched].** On a through-zero path with $\Dl\in[D_-,D_+]$ and $|\Dl'|\le L_D$:
- (a) $\lambda$ stays in the band;
- (b) $|\lambda'|\le\ell_1=B_{hi}\Lambda_1L_D/((1+g)c_-)=0.026568$, where $\Lambda_1=\sup|\lambda^{*\prime}|$ over the band $=0.81362$;
- (c) $\|T\|_{TV}\le T_{tz}=b_{hi}+\Phi_{D,hi}+2\ell_1/x_{lo}^2=1.13919$.

*Idea.* $\lambda-\lambda^*(\Dl)$ obeys a linear ODE with decay rate at least $g$, forced by $\lambda^{*\prime}\Dl'$. The kernel measure is the constant-$\Dl$ measure of `H1.md` Lemma 3.3 plus a correction linear in $\lambda'$.

**Lemma TZ2 [Sketched].** Let $F_i$ be directions with $|F_i|\le A_i$ and $|F_i'|\le B_i$.
- The first variation of the path satisfies $|\mu_i|\le m(A_i,B_i)=(\Phi_{D,hi}B_i+\ell_1A_i)/(c_-g)$.
- The mixed second variation of $P$ is bounded by
$$V_{12}=\kappa\Big[\frac{2\sigma_r}{g'+1}+\frac{\sigma_s}{g'}\Big],\quad\sigma_r=\frac{m_1B_2+m_2B_1}{x_{lo}^2}+\frac{4D_+m_1m_2}{x_{lo}^3},\quad\sigma_s=\frac{D_+(m_1A_2+m_2A_1)}{x_{lo}^2c_-}.$$

*Idea.* The second variation solves the linearized equation with a source quadratic in $(\mu_1,\mu_2)$ and in $(F_i,F_i')$. The source has a $1/u$ singularity at the start, which is integrable against the propagator weight $(t/u)^{g'}$. That integrability is why $K_M$ is needed: it controls $|\tilde g'|\le bM$ in the slot $G_{P'}$.

**Through-zero part of $\theta_{\mathcal B}$ [Certified, given TZ1–TZ2, S1*].** Write $G_{P'}=c+\tilde g$, with $c=-(\beta/\kappa)\hat\psi$, $|\tilde g|\le\varepsilon_g=(\beta/\kappa)\delta$ and $|\tilde g'|\le bM$. From the slope formula $(\mathcal Uh)'=\rho D^2P[G_h,G_{P'}]+\rho DP[G_{h'}]$:
$$N_{tz}=qN_c+(1-q)\big[\beta\rho T_{tz}+\rho(|c|V_{12}(a,b;1,0)+V_{12}(a,b;\varepsilon_g,bM))\big]=0.15813+0.47101+0.05072+0.00287=\mathbf{0.68273}.$$

## 4. Anchored priors (Lemmas AN, REF)

**Lemma REF [Sketched].** For $P$ in the $\delta$-ball we compare with a reference.
- If the anchor value satisfies $A_0\le(1-D_L)d_{0,\max}=0.072522$, we use the shifted linear reference with anchor $A_0$.
- Otherwise we use the segment $\Pi_L\to P$.
- In both cases $H_\delta=P-\text{ref}$ satisfies $|H_\delta|\le2a\delta$ and $|H_\delta'|\le b\delta$.

The engine (`b4_anch_0.4.out`; 113 $A_0$ cells on $[10^{-12},0.07258]$; all cells ok) gives, at $\delta=4\times10^{-6}$:

| envelope $(A,B)$ | use | TV1 | TV2 |
|---|---|---|---|
| $(a,b)$ | $\mathfrak D_1,\mathfrak D_2$ | 457.02 | 351589 |
| $(2a,b)$ | $\|DT[H_\delta]\|\le\delta\,$TV1 | 859.98 | |
| $(1,b/2a)$ | $\|D^2T[1,H_\delta]\|\le2a\delta\,$TV2 | | 4970.5 |
| $(\varepsilon_g,bM)$ | slot $\tilde g$ | 0.11025 | |
| $(|c|+\varepsilon_g,bM)$ | slot $G_{P'}$ in $C_{21}$ | 17.442 | |

The bounds are constant to 6 digits for $A_0=10^{-12},10^{-18},10^{-24}$ (S5) [Numerical].

**Lemma AN [Sketched; uses the symmetry S7].** The naive bound $|\langle DT[F],c\rangle|\le\mathfrak D_1|c|$ is too weak: its $M$-coefficient in §5 exceeds 1. Instead we write $\langle DT_\Delta[F],1\rangle=\langle DT_\Delta[1],F\rangle$ and use the closed forms of `BOUND2.md` at $\Pi_L$:
$$e_1(A,B)=\frac{AN_3+BN_2}{1-D_L}+2a\delta\,\mathrm{TV2}(1,b/2a)\,A,\qquad N_3=|\partial_{m_0}T|\le7.34\times10^{-4},\ N_2\le0.053318 .$$
With $\|T\|\le T_{an}=0.943106+\delta\cdot859.98$:
$$N_{an}=qN_c+(1-q)\big[\beta\rho T_{an}+\rho\kappa(|c|e_1(a,b)+\mathrm{TV1}(a,b)\varepsilon_g)\big]=0.15813+0.39136+0.08392+0.00076=\mathbf{0.63416}.$$

## 5. Invariance of $K_M$, $\theta_2$, $C_{21}$ (items A, B)

$S(P)''=q\Pi_c''+(1-q)\rho^2\big[D^2P[G_{P'},G_{P'}]+DP[G_{P''}]\big]$.
- The constrained block gives $\|\Pi_c''\|\le N_{c2}\|P''\|$ with $N_{c2}=(1+\beta+\sigma\kappa)\rho^2+\beta\rho^4-2\rho^2\inf\int\min(A_c,B_c)=0.50123$ [Certified].
- Insert $G_{P'}=c+\tilde g$.
- Through-zero:
$$\|S''\|\le qN_{c2}M+(1-q)\rho^2[\beta T_{tz}M+c^2V_{12}(1,0;1,0)+2|c|V_{12}(1,0;\varepsilon_g,bM)+V_{12}(\varepsilon_g,bM;\varepsilon_g,bM)]=8.32\times10^{-4}.$$
- Anchored:
$$\|S''\|\le qN_{c2}M+(1-q)\rho^2[\beta T_{an}M+\kappa(c^2e_1(1,0)+2|c|e_1(\varepsilon_g,bM)+\mathrm{TV1}(\varepsilon_g,bM)\varepsilon_g)]=1.442\times10^{-3}.$$

Both are $<M=2\times10^{-3}$ [Certified]. In the anchored case the $M$-independent term is $C_0=(1-q)\rho^2\kappa c^2e_1(1,0)=7.91\times10^{-4}$. The bisection of §1 gives $M_{\min}\le1.1731\times10^{-3}$.

**Scale check [Numerical, `b4_num_0.4.out`].** Second differences of $S(\Pi)$ for $h\in[10^{-2},4\times10^{-2}]$ are stable at $\max|S(\Pi)''|\approx1.95\times10^{-5}$, at $\Pi_L$ and at the solver fixed point. Smaller $h$ shows quadrature noise growing like $h^{-2}$. The certified $M_{\min}$ is therefore about 50 times the true size, and the slack sits mainly in $C_0$ and in $e_1$.

**$\theta_2$ (item A) [Certified, all priors].** The $h''$ part of $(\mathcal Dh)''$ is $q\mathcal D_c$ acting on $h''$, plus $(1-q)\rho^2DP[G_{h''}]$:
$$\theta_2=qN_{c2}+(1-q)\beta\rho^2\max(T_{an},T_{tz})=\mathbf{0.31807}.$$

**$C_{21}$ at anchored priors [Certified, given AN].** We use $(\mathcal Uh)''=\rho^2(D^3P[G_h,G_{P'},G_{P'}]+2D^2P[G_{h'},G_{P'}]+D^2P[G_h,G_{P''}])$ in symmetric form, with $A_2=|c|+\varepsilon_g$ and $M\le A_2/a$ (checked), so that the scaled directions lie in one envelope. This gives
$$C_{21}\le(1-q)\rho^2[\kappa(A_2/a)\mathrm{TV2}(a,b)A_2+2\beta\,\mathrm{TV1}(A_2,bM)+\beta M\,\mathrm{TV1}(a,b)]=107.60+7.21+0.19=\mathbf{115.0}.$$
- With the norm $\max(\|h'\|,c\|h''\|)$ and $c=(\theta_{\mathcal B}-\theta_2)/C_{21}=3.17\times10^{-3}$: $\|\mathcal D(P)\|_{X_2}\le\theta_{\mathcal B}$ and $\|(I-\mathcal D(P))^{-1}\|_{X_2}\le3.152$.
- In Lemma 9's form $\|h'\|+\mu\|h''\|$: $3.683$ ($\mu=10^{-3}$) and $3.205$ ($\mu=10^{-4}$).
- All three numbers hold for the anchored-prior rows only.

**$C_{21}$ at through-zero priors: open.** The term $D^2P[G_h,G_{P''}]$ has the slot $G_{P''}=-(\beta/\kappa)W_pP''$, which is only $L^\infty$. The TZ2 bound needs $|F'|$ for both slots of a second variation, because the start point $m_0$ moves. By symmetry (S7) the $L^\infty$ slot can be made a test function. But the derivative then falls on $\partial_m^2W_pP'$, which near the type edges is of order $\mathrm{osc}(P'')/(\text{edge}-|m|)$. In the switch layer $m_0\to\pm1$, so this is not bounded uniformly. Whether $C_{21}$ is finite there is a **[Conjecture]**. Numerically $(\mathcal Dh)''$ looks bounded (the second differences above), but we have no estimate. The existence result does not need $C_{21}$: the bootstrap of §1 needs only $\theta_{\mathcal B}$ in $X$ and the $K_M$ bound.

**Defect in $X_2$ (item B) [Certified].** $\|\delta''\|\le\|S(\hat\Pi)''\|+\|\hat\Pi''\|\le2.812\times10^{-4}+2.731\times10^{-5}=3.086\times10^{-4}$. We get $\|S(\hat\Pi)''\|$ from the invariance bound with $\delta\to\varepsilon_0$ and $M\to\|\hat\Pi''\|$. The bootstrap does not use it.

## 6. Assembly, (TZ), and (H1) (items C, D)

`b4_x2_0.4.out`: $\theta_{\mathcal B}\le0.6827305$, $\eta\le4.072\times10^{-7}$, $r_{\min}=1.2834514\times10^{-6}\le r=2.7191\times10^{-6}$, invariance holds, and the verdict is **PASS**.

**(TZ).** `BOUND3.md` needed the through-zero part of the Lipschitz constant of $\mathcal D$ to be below 63652. We do not bound that Lipschitz constant. We bound $\|\mathcal D(P)\|_X$ directly at every $P\in\mathcal B$, and the through-zero rows are the binding ones ($0.68273$ against $0.63416$). So (TZ) is replaced, not proved. The radii test in this setting is §1 (iii): it passes with a margin of $2.12$ ($r/r_{\min}$). The old NK enclosure was $r_-=1.0416\times10^{-6}$; ours, $1.2835\times10^{-6}$, is slightly larger because $\theta_{\mathcal B}$ is a sup over $\mathcal B$, not the value at $\hat\Pi$.

**(H1) reduced to S1*.** The bootstrap uses the derivative only through the mean-value inequality (ii). It suffices that, for $P_0,P_1\in\mathcal B$, $P_t=P_0+th$ and every $p$:
- **(S1*)** $t\mapsto S(P_t)'(p)$ is continuous on $[0,1]$, and differentiable with derivative $(\mathcal D(P_t)h)'(p)$ except at countably many $t$.

Then $|S(P_1)'(p)-S(P_0)'(p)|\le\sup_t\|\mathcal D(P_t)\|_X\|h\|_X$. This uses the standard fact that a continuous function, differentiable off a countable set with $|g'|\le K$, is $K$-Lipschitz. The exceptional $t$ are those at which the prior $p$ changes type (anchored or through-zero) along the segment. Continuity there is `BOUND2.md` S3. Away from them, S1* is differentiation of the path functional under the integral, dominated by the certified bounds of §§3–4.
- S1* is much weaker than (H1). It needs no Fréchet differentiability and no continuity of $P\mapsto\mathcal D(P)$ in operator norm. Fréchet differentiability in $X$ indeed fails to be uniform at switch-layer priors.
- (H1) proper is still needed for the continuation theorem `RESULT.md` Thm 7, and it is not addressed here.

**Conclusion (item D) [Certified, given §8].** At $B$, $n=5$, $f=0.4$, $q=q_N$:
- $S$ has a unique fixed point $\Pi^*$ in $\mathcal B$;
- $\|\Pi^{*\prime}-\hat\Pi'\|_\infty\le1.2835\times10^{-6}$ and $\|\Pi^{*\prime\prime}\|_\infty\le1.1731\times10^{-3}$;
- (NL) and $G'>0$ hold (the `BOUND3.md` caps $r<0.01305$);
- by Lemma W, (R) holds with the trivial partition;
- `RESULT.md` Thm 3 then applies: the stationary Markov profile built on $\Pi^*$ is an exact stationary MPBE of the continuous model. Its stage play satisfies D1 at every reachable prior and is unique among continuous increasing separating profiles, and every policy shock lowers inflation.

## 7. $f=0.95$: the route fails, and why

We ran `b4_anch.py 0.95 1/5000 1/100`. That is $\delta=2\times10^{-4}$, the smallest round value above $\varepsilon_0+\eta/(1-\theta)$ with $\varepsilon_0=1.09\times10^{-4}$, and $M=10^{-2}$ (`b4_anch_0.95.out`, 540 s, all 65 cells ok). The assembly is in `b4_x2_0.95.out`, verdict **FAIL** [Certified]. Its parts:
- **Through-zero:** $\theta\le27.3$. Here $\Dl\in[0.99289,0.99447]$, so $c_-=0.0055$, $\sup|\lambda^{*\prime}|=78.5$ and $\ell_1=17.3$, which give $T_{tz}=36.6$.
- **Anchored:** $\theta\le410$. This is dominated by $\rho\kappa|c|e_1$, where $2a\delta\,\mathrm{TV2}(1,b/2a)=2.7\times10^{3}$.
- **Invariance:** fails, with $C_0=12.5$.

Two numbers are missing, and the first is structural.
1. **Through-zero.** $\ell_1\approx1.7\times10^3M$. The test $(1-q)\beta\rho T_{tz}<1$ needs $T_{tz}<2.56$, that is $\ell_1<0.75$ and $M<4.4\times10^{-4}$. But $\|\hat\Pi''\|=8.8\times10^{-4}$ already, so no $K_M$ containing $\hat\Pi$ passes with Lemma TZ1 as stated. A sharper TZ1 is needed, one that does not multiply the worst $|\lambda^{*\prime}|$ by the worst $|\Dl'|$; the true $\Pi^{*\prime\prime}$ is concentrated away from $m_0$.
2. **Anchored.** We need $2a\delta\,\mathrm{TV2}(1,b/2a)\lesssim1$. With the present engine that means $\delta\lesssim10^{-7}$, hence a spline with $\varepsilon_0\lesssim10^{-7}$: about $10^3$ times more accurate than `BOUND1.md`, or a sharper engine.

So $f=0.95$ remains **open** for this route, as it was for NK in `BOUND3.md`.

## 8. What remains conditional

The existence claim at $f=0.4$ is [Certified] given:
- **S1*** (§6): pointwise Gateaux differentiability along segments of $\mathcal B$, off countably many $t$, with derivative $\mathcal D(P_t)h$. This replaces (H1) for existence.
- **S-W**: the edge regime $|m|\ge0.6$ of Lemma W (bound $2/3$). The interior constant is certified.
- **TZ1, TZ2** (§3): the band, $\lambda'$ and second-variation bounds for through-zero paths with non-constant $\Dl$, including the integrability of the $1/u$ start source and the moving start point $m_0$.
- **AN, REF** (§4): the symmetric rewriting of the anchored $c$-term, the BOUND2 closed forms at $\Pi_L$ used with a $\delta$-perturbation, and the reference choice.
- **`BOUND3.md` S2–S7**: differentiation under the integral, continuity at the switch prior, floating-point accuracy of `exp`/`log`/`log1p`/`expm1` (S4), the sliver $A_0<10^{-12}$ (S5; numerically constant to $A_0=10^{-24}$), the envelopes (S6), and the symmetry of $D^2P$, $D^3P$ (S7). S8 of `BOUND3.md` is no longer needed: $W^{2,\infty}$ comes from $K_M$ invariance.
- **`BOUND2.md` S1–S3** and the **`BOUND1.md` §6** lemmas behind $\varepsilon_0$, $\eta$.
- **The paper's Lemma P** (`lem:P`), the two-sided $\lambda$ band, used in TZ1 and in the engine.

No (H1) and no (TZ) remain for this claim.

## 9. Suggested LaTeX (supplement, after Theorem `thm:nk` of `BOUND3.md`)

```latex
\begin{theorem}[An exact equilibrium of the continuous model at the gap point]\label{thm:exist-f04}
\status{Computer-assisted; conditional on the lemmas listed in Remark~\ref{rem:exist-f04}}
At $(s,\rho,a)=(0.8,0.5,1)$, $n=5$, $q=q_N(0.4)$, let $\hat\Pi$ be the certified spline and
$\mathcal B=\{\Pi\ \text{odd}:\ \|\Pi'-\hat\Pi'\|_\infty\le2.72\cdot10^{-6},\ \|\Pi''\|_\infty\le2\cdot10^{-3}\}$.
Then $\sup_{\Pi\in\mathcal B}\|D_\Pi S_q(\Pi)\|_{X}\le0.683$ and $S_q(\mathcal B)\subset\mathcal B$, so $S_q$
has a unique fixed point $\Pi^*\in\mathcal B$. It satisfies $\|\Pi^{*\prime}-\hat\Pi'\|_\infty\le1.29\cdot10^{-6}$
and $\|\Pi^{*\prime\prime}\|_\infty\le1.18\cdot10^{-3}$. On $\mathcal B$, $0<\Pi'<\psis$ and Assumption~\ref{ass:NL}
holds at every reachable prior; $H_p,G_p\in C^{1,1}$ for every reachable $p$. Consequently the stationary
Markov profile that plays the D1 equilibrium of Theorem~\ref{thm:N} at every prior, with forecasts
$(\Pi^*,(\Pi^*-\beta\mathcal A\Pi^*)/\kappa)$, is an exact stationary MPBE of the continuous model; its stage
play satisfies D1 at every reachable prior, and every policy shock lowers inflation.
\end{theorem}

\begin{remark}\label{rem:exist-f04}
The proof bounds $\|D_\Pi S_q(\Pi)\|$ prior by prior on $\mathcal B$ (through-zero priors $0.683$,
anchored priors $0.634$, constrained block $0.158$) and $\sup_{\mathcal B}\|S_q(\Pi)''\|\le1.45\cdot10^{-3}$, in
outward-rounded interval arithmetic. It uses $|\partial_m^2\E[F(e)\mid m]|\le6.93\|F''\|_\infty$ and no Lipschitz
bound on $\Pi\mapsto D_\Pi S_q$. It is conditional on: pointwise G\^ateaux differentiability of $S_q$ along segments of
$\mathcal B$ (off countably many points), the through-zero path lemmas for non-constant $\Dl$, the edge regime of
the window bound, and and the differentiation, continuity, envelope and symmetry lemmas of the
computer-assisted appendix.
\end{remark}
```

## 10. Reproduction

```
cd gap-eq/code
timeout 600  python3 -B b4_cw.py               # ~4 s,   writes b4_cw.out
timeout 1800 python3 -B b4_anch.py 0.4         # ~400 s, writes b4_anch_0.4.out/.json (delta=1/250000, M=1/500)
timeout 1200 python3 -B b4_x2.py 0.4           # ~1 s,   reads the above + b2_cert_0.4.out, b3_nk2.out; writes b4_x2_0.4.out
timeout 1500 python3 -B b4_num.py 0.4          # ~100 s, writes b4_num_0.4.out (floating point)
timeout 1800 python3 -B b4_anch.py 0.95 1/5000 1/100   # ~540 s, writes b4_anch_0.95.out/.json
timeout 1200 python3 -B b4_x2.py 0.95          # writes b4_x2_0.95.out (verdict FAIL)
```
