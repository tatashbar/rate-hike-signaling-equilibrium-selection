# CERT.md Section 4, item 3: the Lipschitz constant $L_{\mathcal D}$ of $\Pi\mapsto\mathcal D(\Pi)$, and the Newton–Kantorovich test

Code (all new, in `gap-eq/code/`):
- `b3_core.py` holds the interval engine: ball fields, anchored-path envelopes, and `anchored_cell`.
- `b3_anch.py` runs the certified anchored-stage constants over all anchor values $A_0$.
- `b3_nk2.py` reruns the NK test of `b3_nk.py` with the certified constant.
- Earlier partial files are kept unchanged: `b3_kernel.py` (float check of the kernel form, Lemma 1), `b3_num.py` (float finite-difference estimate of $L$) and `b3_nk.py` (the NK test as a function of $L$).
- Each script writes a `.out` next to it.

We use numpy and mpmath, and we reuse `b2_core.py` (intervals, `Calib`, `Profile`, the type density). We edited no existing file.

Status labels follow `CERT.md` and `BOUND2.md`:
- **[Proved]**: the proof is given here.
- **[Sketched]**: only an outline is given; these are listed in §7.
- **[Certified]**: outward-rounded interval arithmetic.
- **[Numerical]**: floating point, not enclosed.
- **[Conjecture]**: not proved.

Units are the scaled units of `BOUND2.md`: $z\in[-1,1]$, $\bar P=0.8$, path variable $y=1-w\in[0,2]$. Slopes and the slope norm $\|h\|_X=\|h'\|_\infty$ are the same as in paper units. Calibration is $B=(\frac45,\frac12,1)$, $n=5$, $\beta=0.99$, $\kappa=0.1$, $\sigma=1$, $q=q_N(f)$.

## Summary

1. **Reduction [Proved, given S1, S6, S7].** $\mathcal D(\Pi)=q\,\mathcal D_c+(1-q)\,\mathcal U(\Pi)$, and the constrained block is affine in $\Pi$, so only $\mathcal U$ varies. Write $G_\varphi=-(\beta/\kappa)W_p\varphi$ and $T_p$ for the kernel measure of $\Delta_p$ ($\mathcal Uh(p)=-\kappa\langle T_p,G_h\rangle$). Then $\big|\delta_g(\mathcal Uh)'(p)\big|\le\beta\rho\,[\,\sup|\Pi'|\,\mathfrak D_2+2\,\mathfrak D_1\,]\,\|h'\|\|g'\|$, so $L_{\mathcal D}\le(1-q)\beta\rho\sup_p[(\hat\psi+r)\mathfrak D_2+2\mathfrak D_1]$. Here $\mathfrak D_k=\sup\|D^kT[H_1,..]\|_{TV}$ over $|H|\le a=7.92$, $|H'|\le b=3.96$. By the symmetry of $D^2P$ and $D^3P$, every slot that is only $L^\infty$ ($g'$, $h'$, $\Pi'$) is a test function, never a direction.
2. **Second variations [Proved, given S1].** We derive the first and second variations $\mu,\mu_{12}$ of the anchored $\lambda$-path at a general base, with $\mathrm{Dl}\in[D_-,D_+]$ arbitrary measurable, and the variations of the kernel $(c_0,k)$ (§3). A normalization identity, $\mathrm{Dl}/(x^2A)=(\ln x)_y+\tilde c/(xA)$, removes the $\log$ divergence at the anchor.
3. **Anchored stages, $f=0.4$ [Certified, given S1–S6].** On $\|\Pi-\Pi_L\|_X\le r_b=2\times10^{-5}$, uniformly over all anchored priors and all anchor values $A_0\in[10^{-12},0.07278]$: $\|T\|\le1.3935$, $\mathfrak D_1\le459.28$, $\mathfrak D_2\le3.5439\times10^5$. Hence $L_{\rm anch}\le\mathbf{5425}$, below the NK threshold $63652$ by a factor $11.7$ (`b3_anch_0.4.out`, 86 s).
4. **NK at $f=0.4$ [Certified, given (TZ) and S1–S7].** With $L=5425$:
   - (a) $\|(I-\mathcal D(\hat\Pi))^{-1}\|_X\le\mathbf{2.5217}$.
   - (b) $p(r)<0$ for $r\in(1.0417\times10^{-6},\,7.2057\times10^{-5})$. With the ball constraint $\varepsilon_0+r\le r_b$, every $r\in(1.0417\times10^{-6},1.872\times10^{-5}]$ is admissible.
   - So $S$ has a unique fixed point $\Pi^*$ in $B_r(\hat\Pi)$, with $\|\Pi^*-\hat\Pi\|_X\le1.0417\times10^{-6}=2.06\times10^{-5}\psi_s$, and (NL) and $G'>0$ hold on the whole ball.
5. **$f=0.95$: the crude bound fails [Certified negative].** $\mathfrak D_1\le5769$ and $\mathfrak D_2\le4.63\times10^7$ give $L_{\rm anch}\le8.85\times10^5$, about $1153$ times the threshold $767.65$. The losses scale with $1/(1-D)=158$ and with the ball's $\mathrm{Dl}$ band, $\pm10\%$ of $1-D_L$. The numerical $L$ is about $7$–$10$.
6. **Through-zero and switch layer [not certified].** The second variation has a moving-zero term $H(m_0)/A^2$. Our available bound needs a base with $\mathrm{Dl}$ Lipschitz and $\Pi''$ bounded near $m_0$, i.e. $W^{2,\infty}$. Hypothesis **(TZ)**: on the ball, the through-zero part satisfies $L_{tz}<63652$ ($f=0.4$) [Conjecture; numerically the whole $L\approx7$–$11$, `b3_num`].
7. **Crudeness [Numerical].** The certified anchored constant $5425$ is about $500$ times the finite-difference estimate of the whole $L$ ($\le10.75$). The test needed only a factor $63652/11\approx5800$ of slack, so the crude route suffices at $f=0.4$.
8. **Item 4.**
   - Existence, uniqueness and (NL) hold in the slope norm, given (TZ).
   - The anchored bound uses no base regularity.
   - Hypothesis (R) of `RESULT.md` Thm 3 is not delivered by an $X$-fixed point. It needs the regularity bootstrap S8, which needs $\Pi^{*\prime}\in C^{0,\alpha}$ with $\alpha>\frac12$, or $W^{2,\infty}$ (`CERT.md` §7). So D1 stage play at every prior still waits on item 4.
9. **Still conditional.** (H1); (TZ); the sketched lemmas S1–S8 of §7, including the $A_0<10^{-12}$ sliver S5, whose bounds are numerically constant down to $A_0=10^{-24}$; item 4.
10. **Validation [Numerical].**
    - The certified $\|T\|\le1.39$ sits above the exact $T\le R=0.9431$.
    - The kernel form (Lemma 1) matches central finite differences of `gapmodel` (`b3_kernel_*.out`).
    - $\sup_z\partial_zE[e\mid z]=0.800$ on a $4001$-point grid, consistent with the bound $|H'|\le b$ (`RESULT.md` Lemma 2(c)).

---

## 1. What is bounded

The NK test of `b3_nk.py` needs a constant $L$ with $\|\mathcal D(P_1)-\mathcal D(P_2)\|_X\le L\|P_1-P_2\|_X$ on $B_{\varepsilon_0+r}(\Pi_L)$. At $f=0.4$ it passes iff $L<63652$. The transfer bound needs $L<315045$. At $f=0.95$ the thresholds are $767.65$ and $2716.9$.

The ball is convex. So, given S7, $L$ is the supremum over the ball and over unit directions $g$ of $\|\delta_g\mathcal D(\Pi)\|_{X\to X}$. Since $\mathcal D h=q\mathcal D_ch+(1-q)\mathcal Uh$ with $\mathcal D_c$ independent of $\Pi$, we get $\delta_g\mathcal D=(1-q)\delta_g\mathcal U$.

**Lemma 1 (kernel form) [Proved, given S1; float-checked in `b3_kernel.py`].** Fix a prior $p$, its fields $(\Delta,\mathrm{Dl}=1-\Delta')$ and a perturbation $F$ of $\Delta$ (so $\delta\mathrm{Dl}=-F'$). Then
$$DP(\Delta)[F]=-\kappa\,\langle T,F\rangle,\qquad\langle T,F\rangle=c_0F(\mathrm{anchor})+\int k\,F\,dy,$$
$$k=\frac{\lambda Q}{x^2A}-\frac{(1-\lambda)f}{x},\qquad Q(y)=\int_y^2e^{-\int_y^z\mathrm{Dl}/(x^2A)}f(z)\,dz,\qquad c_0=\lim_{y\to0}\frac{(1-\lambda)Q}{x}.$$
Here $x=2\lambda-1$, $A=|\Delta|$ and $f=\hat f$ is the type density.

**Slope formula.** $\partial_p\Delta_p=\rho\,G_{\Pi'}$ and $\partial_pG_{h,p}=\rho\,G_{h',p}$. Using the symmetry $\langle DT[A],B\rangle=\langle DT[B],A\rangle$ (that is, $D^2P$ symmetric, S7):
$$(\mathcal Uh)'(p)=-\kappa\rho\big[\langle DT[G_h],G_{\Pi'}\rangle+\langle T,G_{h'}\rangle\big].$$
Varying the base in direction $g$, using $D^3P$ symmetric:
$$\delta_g(\mathcal Uh)'=-\kappa\rho\big[\langle D^2T[G_h,G_g],G_{\Pi'}\rangle+\langle DT[G_h],G_{g'}\rangle+\langle DT[G_g],G_{h'}\rangle\big].$$
Now use the following bounds:
- $|G_h|\le a=(\beta/\kappa)\bar P=7.92$ and $|G_h'|\le b=(\beta/\kappa)s\rho=3.96$ for $\|h'\|\le1$ (`RESULT.md` Lemma 2(c); numerically $\sup\partial_zE[e|z]=0.800=s$).
- $|G_{\varphi}|\le(\beta/\kappa)\|\varphi\|_\infty$, with $\sup|\Pi'|\le\hat\psi+r_b$ on the ball.

**Theorem 5 (assembly) [Proved, given S1, S6, S7].**
$$L_{\mathcal D}\le(1-q)\,\beta\rho\,\sup_p\big[(\hat\psi+r_b)\,\mathfrak D_2(p)+2\,\mathfrak D_1(p)\big].$$
Here $\mathfrak D_1=\sup\|DT[H]\|_{TV}$ and $\mathfrak D_2=\sup\|D^2T[H_1,H_2]\|_{TV}$, over $|H|\le a$, $|H'|\le b$. The supremum over $p$ is the maximum of the anchored part (certified, §4) and the through-zero / switch-layer part (TZ).

The directions $G_h,G_g$ carry the bound $|H'|\le b$. The $L^\infty$-only slots $g',h',\Pi'$ enter only as test functions against measures; the atom is tested at the anchor, where $W_p\varphi$ is defined for a.e. $p$. This is why no regularity of $\Pi$ beyond Lipschitz enters the anchored bound.

**Ball fields [Proved].** On $\|\Pi-\Pi_L\|_X\le r_b$:
- $\mathrm{Dl}\in[D_-,D_+]=D_L\mp(\beta/\kappa)\rho s\,r_b$;
- $|\Delta-\Delta_L|\le(\beta/\kappa)\bar Pr_b$;
- $A'=1-\mathrm{Dl}\in[c_-,c_+]$ with $c_->0$, so anchored paths never meet $\Delta=0$.

**The variable $X$ ($G'>0$).** $X$ enters $\mathcal D$ only through the case split (NL, $G'>0$). Both are open conditions, certified on $B_r(\hat\Pi)$ for $r<0.01305$ ($f=0.4$) in `b3_nk`. On that ball the stage formulas, and hence Lemma 1, apply unchanged. There is no separate variation of $X'$ to bound.

## 2. The anchored path and its envelopes

Along $y\in[0,2]$, $\lambda_y=\Phi(\lambda,\mathrm{Dl})/A$ with $\lambda(0)=\frac12$, where
$$\Phi=\mathrm{Dl}\,\Phi_D-\lambda,\qquad \Phi_D=\lambda+(1-\lambda)/x.$$
Its derivatives are
$$\Phi_\lambda=-\mathrm{Dl}/x^2-(1-\mathrm{Dl}),\qquad\Phi_{\lambda\lambda}=4\mathrm{Dl}/x^3,\qquad\Phi_{\lambda D}=1-1/x^2,\qquad\Phi_{DD}=0.$$

**Lemma 2 (envelopes) [Sketched, S6: scalar comparison].** For every base in the ball with anchor value $A_0\in[A_{0a},A_{0b}]$:
$$\Lambda_{D_-}\big(\ln(1+c_+y/A_{0b})\big)\le\lambda(y)\le\Lambda_{D_+}\big(\ln(1+c_-y/A_{0a})\big).$$
Here $\Lambda_D$ is the closed-form profile of `BOUND2.md` §2, in $\sigma=(1-D)\tau$. It is tabulated with certified enclosures by `b2_core.Profile`. The proof uses three facts: $\Phi_D>0$; $\Phi$ is decreasing in $\lambda$ on $(\frac12,R)$; and $A_0+c_-y\le A\le A_0+c_+y$. The band $\lambda\in(\frac12,\lambda^*(D_+))$ follows.

## 3. First and second variations (anchored)

Perturb $\Delta$ by $H$ (so $\delta\mathrm{Dl}=-H'$), or by $H_1,H_2$.

**Lemma 3 [Proved, given S1].**
- The first variation $\mu=\delta\lambda$ solves
  $$\mu_y=\frac{\Phi_\lambda}{A}\mu+\frac{\Phi_D\,\delta\mathrm{Dl}}{A}-\frac{\Phi H}{A^2},\qquad \mu(0)=0.$$
- The second variation $\mu_{12}$ solves the same linear equation with source
  $$s_{12}=\frac{\Phi_{\lambda\lambda}\mu_1\mu_2+\Phi_{\lambda D}(\mu_1\delta_2\mathrm{Dl}+\mu_2\delta_1\mathrm{Dl})}{A}-\frac{(\Phi_\lambda\mu_1+\Phi_D\delta_1\mathrm{Dl})H_2+(\Phi_\lambda\mu_2+\Phi_D\delta_2\mathrm{Dl})H_1}{A^2}+\frac{2\Phi H_1H_2}{A^3}.$$
- **Normalization identity.** $\dfrac{\mathrm{Dl}}{x^2A}=(\ln x)_y+\dfrac{\tilde c}{xA}$ with $\tilde c=1+x(1-\mathrm{Dl})$. Hence the propagator of the $\mu$-equation is $E_\mu(t,y)=\frac{x_tA_t}{x_yA_y}\hat E_1(t,y)$, where $\hat E_1=e^{-\int\tilde c/(xA)}\le1$.
- The same identity gives $Q=x\,\mathfrak q$ with $\mathfrak q(y)=\int_y\hat E_1f/x$. Then $k=\lambda\mathfrak q/(xA)-(1-\lambda)f/x$ and $c_0=\mathfrak q(0)/2$. This removes the $\log$ divergence at the anchor.
- **Kernel variations.** Let $\varepsilon_1$ be the variation of the exponent rate $\tilde c/(xA)$:
  $$\varepsilon_1=-\frac{2\mu}{x^2A}-\frac{H}{xA^2}+\frac{H'}{A}-\frac{(1-\mathrm{Dl})H}{A^2}.$$
  Its second variation is
  $$\varepsilon_{12}=-\frac{2\mu_{12}}{x^2A}+\frac{8\mu_1\mu_2}{x^3A}+\frac{2(\mu_1H_2+\mu_2H_1)}{x^2A^2}+\frac{2H_1H_2}{xA^3}-\frac{H_1'H_2+H_2'H_1}{A^2}+\frac{2(1-\mathrm{Dl})H_1H_2}{A^3}.$$
  With $\psi=-2\mu/x$ and $\psi_{12}=-2\mu_{12}/x+4\mu_1\mu_2/x^2$:
  $$\delta\mathfrak q=\int\hat E_1\tfrac fx[L+\psi],\qquad \delta_{12}\mathfrak q=\int\hat E_1\tfrac fx\big[(L_1+\psi_1)(L_2+\psi_2)+L_{12}+\psi_{12}\big],$$
  where $L=-\int\varepsilon_1$ and $L_{12}=-\int\varepsilon_{12}$ are integrated from $y$ to the point of integration.
- The factor $g=\lambda/(xA)$ has $\delta g=g\gamma$ with $\gamma=\mu/\lambda-2\mu/x-H/A$. Also $\delta[(1-\lambda)f/x]=-\mu f/x^2$ and $\delta_{12}[(1-\lambda)f/x]=-\mu_{12}f/x^2+4\mu_1\mu_2f/x^3$.

**Proposition 4 (anchored bounds) [Certified, given S1, S4, S6; `b3_core.anchored_cell`].** For $A_0\in[A_{0a},A_{0b}]$ we cover $y$ by cells geometric in $s=\ln(1+c_Ly/A_{0a})$ (first node $10^{-10}$; up to $\sim2.4\times10^4$ cells). On each cell we enclose $A,\lambda,x,f$, $\Phi$ and its derivatives. Then:
- forward recursions bound $|\mu|xA$, $|\mu_{12}|xA$ and the integrals $\int|\varepsilon_1|$, $\int|\varepsilon_{12}|$;
- backward suffix recursions bound $\int\hat E_1 f/x\,[\cdots]$, using the decay $\hat E_1\le e^{-\int\tilde c/(xA)}$ cell by cell.

The first cell is analytic. There $x^2\ge\kappa_2y$, with $\kappa_2=8m^*c_+/(A_{0b}+c_+y_1)$ and $m^*=\min_{[\frac12,\lambda_{hi}]}(R-u)(u-r_2)$ at $D_-$.

Near the edges the density is the exact polynomial $\hat f(y)=y^4/(24\cdot0.4^5)$ for $y\le0.4$, and its mirror image for $y\ge1.6$. We need the polynomial: with the $10^{-11}$ absolute error of the generic enclosure, the bound blew up like $1/A_0$ for $A_0<10^{-11}$.

All arithmetic is outward rounded (`b2_core` conventions, S4).

## 4. Certified numbers

`b3_anch.py` covers $A_0\in[10^{-12},A_{0\max}]$ with geometric cells, where $A_{0\max}=(1-D_-)(k\bar P-1)+(\beta/\kappa)\bar Pr_b$. The cell ratio is 1.25 at $f=0.4$ and 1.5 at $f=0.95$. All cells are ok.

| | $f=0.4$, $r_b=2\times10^{-5}$ | $f=0.95$, $r_b=1.6\times10^{-4}$ |
|---|---|---|
| $\mathrm{Dl}$ band | $[0.9361856,0.9363440]$ | $[0.9930443,0.9943115]$ |
| $A_{0\max}$ | $0.072778$ | $0.2074$ |
| $\sup\|T\|$ | $1.3935$ | $1.6766$ |
| $\mathfrak D_1$ | $459.28$ | $5769.2$ |
| $\mathfrak D_2$ | $3.5439\times10^5$ | $4.6284\times10^7$ |
| $(1-q)\beta\rho$ | $0.413461$ | $0.387814$ |
| $\hat\psi+r_b$ | $0.034430$ | $0.049069$ |
| $L_{\rm anch}$ | $\mathbf{5424.73}$ | $8.85\times10^5$ |
| NK threshold | $63652$ (pass, factor $11.7$) | $767.65$ (fail, factor $1/1153$) |

**Where the bound comes from.**
- The suprema are attained as $A_0\downarrow0$, the switch-layer side.
- The bounds are constant to 6 digits for $A_0\in[10^{-24},10^{-6}]$ [Numerical for $A_0<10^{-12}$, lemma S5].
- $\mathfrak D_2$ accumulates at $y\in[0.2,1.5]$, where $\hat f$ is large and the crude sup of $|\mu_{12}|$ (about $10^3$–$5\times10^3$) multiplies it. Near the anchor $\hat f\sim y^4$, so near-anchor terms, which are individually as large as $A_0^{-2}$, do not contribute.

## 5. NK check (`b3_nk2.out`)

**$f=0.4$, $L=5425$.**
- $K_L\le2.478255$, $\varepsilon_0\le1.2808\times10^{-6}$, $\eta\le4.0719\times10^{-7}$.
- (a) $\|(I-\mathcal D(\hat\Pi))^{-1}\|_X\le K_L/(1-K_LL\varepsilon_0)=\mathbf{2.52168}$.
- (b) The NK1 coefficients are $Y=1.00912\times10^{-6}$, $Z_1=0.017220$ and $Z_2=13444.5$. The radii polynomial is negative on $(r_-,r_+)=(1.04165\times10^{-6},\,7.20572\times10^{-5})$. NK2 gives the same interval.
- The ball used for $L$ needs $\varepsilon_0+r\le r_b$, so the admissible radii are $r\in(1.0417\times10^{-6},1.872\times10^{-5}]$.
- Both caps hold far beyond this: $r<0.0161$ (NL) and $r<0.0130$ ($G'>0$).
- The contraction form (C) also holds there: $\theta_L+L(\varepsilon_0+r)<1$ and $\eta\le(1-\theta_L-L(\varepsilon_0+r))r$.
- **Conclusion [Certified, given (H1), (TZ), S1–S7].** $S$ has a unique fixed point $\Pi^*$ in $B_r(\hat\Pi)$ for every admissible $r$. It satisfies $\|\Pi^{*\prime}-\hat\Pi'\|_\infty\le1.0417\times10^{-6}$ ($=2.06\times10^{-5}\psi_s$) and $\|\Pi^{*\prime}-\hat\psi\|_\infty\le2.323\times10^{-6}$. (NL) and $G'>0$ hold on the ball.
- (TZ) is needed only in the form $L_{tz}<63652$: any value below that keeps the test passing, with the radii of `b3_nk.out` at that $L$.

**$f=0.95$.** At $L=8.85\times10^5$ even the transfer fails ($K_LL\varepsilon_0=326$). The crude anchored bound is $1153$ times too large. Three things would be needed:
- a sharper treatment of the $\mathrm{Dl}$ band: $r_b=1.6\times10^{-4}$ moves $1-\mathrm{Dl}$ by $\pm10\%$, and the profile depends on $1-D$ through $\gamma=162$;
- use of the cancellations behind the closed forms of `BOUND2.md` §§2–3 in place of absolute values;
- or a smaller $\varepsilon_0$, from a finer spline.

## 6. Through-zero stages and the switch layer (not certified)

**At $\Pi_L$ [Proved].** Here $\mathrm{Dl}\equiv D$ and $\lambda\equiv R$. With $u=|w-m_0|$, the first variation is
$$\mu(u)=-\frac{\Phi_D}{1-D}u^{-\gamma}\int_0^ut^{\gamma-1}H'(t)\,dt,\qquad|\mu|\le\frac{\Phi_D\,b}{\gamma(1-D)}.$$
The source term $\Phi H/A^2$ vanishes because $\Phi(R,D)=0$.

**In the second variation.** The terms $(\Phi_\lambda\mu_1+\Phi_D\delta_1\mathrm{Dl})H_2/A^2=\mu_1'H_2/A$ are singular like $H_2(m_0)/u$ times $\mu_1'$. With $H'$ only $L^\infty$, $\mu_1'=O(1/u)$ and $\mu_{12}=O(u^{-2})$ pointwise. This is the shift of the zero $m_0$ under the perturbation.

It cancels in moving coordinates $u\mapsto u-\delta m_0$, $\delta m_0=-H(m_0)/A'(m_0)$. The cancellation requires:
- (i) the base $\mathrm{Dl}$ Lipschitz near $m_0$;
- (ii) the direction slots $H_i'$ Lipschitz near $m_0$.

Conditional-law smoothing gives (ii) in the interior, with constant $\le4\,\mathrm{osc}/L_e$. At a general point of the slope ball, (i) involves $\partial_w^2W_p\Pi$. Our current argument therefore bounds $D^3P$ only on $K_M=\{\|\Pi''\|_\infty\le M\}$. Fixed-coordinate pointwise bounds of the third variation diverge logarithmically.

**Hypothesis (TZ) [Conjecture; Numerical support].** On $B_{r_b}(\Pi_L)$ the through-zero and switch-layer stages contribute $L_{tz}<63652$ at $f=0.4$ ($<767.65$ at $f=0.95$). The finite-difference estimate of the whole $L$ is $6.9$ (central) and $\le10.75$ (one-sided) at $f=0.4$, with the worst row at $p=0.19$, a through-zero prior. At $f=0.95$ it is $\approx7$–$10$ (`b3_num_*.out`).

## 7. What remains conditional

- **(H1)**: $\mathcal D=D_\Pi S$ (`CERT.md` §2). Not proved.
- **(TZ)**: §6.
- **S1** (extends `BOUND2.md` S1): anchored paths are twice Gateaux differentiable in the fields $(\Delta,\mathrm{Dl})$ at every base in the ball. The variations solve the equations of Lemma 3 with $\mu(0)=\mu_{12}(0)=0$. $T$ is twice differentiable into measures with the TV norm.
- **S2, S3**: as in `BOUND2.md` (differentiation under the integral in $p$; continuity of $\mathcal Dh$ and of $\delta\mathcal Dh$ across $p_s$).
- **S4**: floating point accuracy of numpy's `exp`, `log`, `log1p`, `expm1` (widened by $4\times10^{-15}$ relative).
- **S5**: the sliver $A_0\in(0,10^{-12})$ of the anchored side of the switch layer. The bounds are numerically constant to 6 digits down to $A_0=10^{-24}$. A proof would let $A_{0a}\downarrow0$ in Proposition 4, using $\hat f\sim y^4$ at the anchor.
- **S6**: the comparison envelopes, Lemma 2.
- **S7**: symmetry of $D^2P$ and $D^3P$ when the rough slot is a test function, i.e. $p\mapsto DP(\Delta_p)$ is differentiable with $\partial_p\Delta_p=\rho G_{\Pi'}$ only Lipschitz in $w$. Also the mean-value step from $\sup\|\delta\mathcal D\|$ to the Lipschitz constant on the convex ball.
- **S8** (for item 4 only): the regularity bootstrap. $\Pi^*=S(\Pi^*)$ together with $p\mapsto T_p$ continuous into TV gives $\Pi^{*\prime}\in C^0$. A second step to piecewise $C^2$, hence (R), needs $\partial_p\lambda$. At the edges that needs $\Pi^{*\prime}\in C^{0,\alpha}$, $\alpha>\frac12$ (`CERT.md` §7).

**Item 4.**
- The slope norm suffices for existence, local uniqueness and (NL) of the fixed point, given (TZ). The anchored part of $L$ needs no base regularity.
- It does not suffice for the regularity hypothesis (R) of `RESULT.md` Thm 3, nor for D1 stage play at every prior via Theorem N, which assumes (R). For those we need either:
  - S8 with a Hölder estimate $\alpha>\frac12$ on $\Pi^{*\prime}$; or
  - NK run in $W^{2,\infty}$ (on $K_M$), which needs $S(K_M)\subset K_M$, i.e. $\theta_2<1$ and the constant $C_{21}$ of `BOUND2.md` §8.
- The second route is also the natural setting for proving (TZ) with our method.

## 8. Suggested LaTeX (supplement, after Theorem `thm:H2-anch`)

```latex
\begin{lemma}[Second variation of the uninformed block]\label{lem:second-var}
Let $G_\varphi=-(\beta/\kappa)W_p\varphi$ and let $T_p$ be the kernel measure of
Lemma~\ref{lem:anchored-var}, so that $\mathcal U h(p)=-\kappa\langle T_p,G_h\rangle$. Then
\[
|\delta_g(\mathcal U h)'(p)|\le\beta\rho\big[\|\Pi'\|_\infty\,\mathfrak D_2(p)+2\,\mathfrak D_1(p)\big]\,\|h'\|_\infty\|g'\|_\infty,
\]
where $\mathfrak D_k(p)=\sup\|D^kT_p[H_1,\dots,H_k]\|_{TV}$ over $|H_i|\le(\beta/\kappa)\bar P$,
$|H_i'|\le(\beta/\kappa)s\rho$. In particular
$\|\mathcal D(\Pi_1)-\mathcal D(\Pi_2)\|\le L_{\mathcal D}\|\Pi_1-\Pi_2\|$ on any slope-norm ball, with
$L_{\mathcal D}=(1-q)\beta\rho\sup_{p,\Pi}[\|\Pi'\|_\infty\mathfrak D_2+2\mathfrak D_1]$.
\end{lemma}

\begin{theorem}[Fixed point near the spline, calibration $B$, $f=0.4$]\label{thm:nk}
At $(s,\rho,a)=(0.8,0.5,1)$, $n=5$, $f=0.4$, $q=q_N$, on $\|\Pi-\hat\psi p\|_X\le2\cdot10^{-5}$ the anchored
priors satisfy $\mathfrak D_1\le459.3$, $\mathfrak D_2\le3.544\cdot10^5$, hence contribute at most $5425$ to
$L_{\mathcal D}$ (computer-assisted). If the through-zero priors contribute less than $6.36\cdot10^4$, then
$\|(I-\mathcal D(\hat\Pi))^{-1}\|\le2.522$ and $S_q$ has a unique fixed point $\Pi^*$ with
$\|\Pi^{*\prime}-\hat\Pi'\|_\infty\le1.05\cdot10^{-6}$; on that ball $0<\Pi'<\psi_s$ and $G'>0$.
\end{theorem}
```

## 9. Reproduction

```
cd gap-eq/code
timeout 1800 python3 b3_anch.py 0.4     # ~90 s, writes b3_anch_0.4.out
timeout 1800 python3 b3_anch.py 0.95    # ~140 s, writes b3_anch_0.95.out
timeout 600  python3 b3_nk2.py          # reads b3_anch_*.out, writes b3_nk2.out
```
