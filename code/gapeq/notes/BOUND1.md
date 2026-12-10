# CERT.md Section 4, item 1: the defect $\|S(\hat\Pi)-\hat\Pi\|$ of the continuous model at every prior

Code: `gap-eq/code/b1_core.py` (exact data, interval fields), `b1_run.py` (the certificate), `b1_selftest.py` (cross-checks against floating-point references). Each writes a `.out` next to it, and `b1_run.py` also writes a `.json`. We use numpy, scipy and mpmath, plus the outward-rounded interval class `c_vendor/r13_ia.IA` and, only for the float comparisons, `c_vendor/gapmodel`. We edited no existing file.

Status labels, as in `CERT.md`: **[Proved]** proof given here (here these are proof sketches; see Section 6); **[Certified]** outward-rounded interval arithmetic, with reproduction steps in Section 8; **[Numerical]** floating point, not enclosed; **[Conjecture]** not proved.

Units: paper units, $z\in[-2,2]$, $\bar P=\frac85$. Values in the scaled units of `RESULT.md` are half as large; slopes are the same in both. Calibration $B=(s,\rho,a)=(\frac45,\frac12,1)$, $n=5$ ($e$ is a sum of four $U[-0.4,0.4]$, $\nu\sim U[-0.4,0.4]$), with $\beta=0.99$, $\kappa=0.1$, $\sigma=1$ and $\psis=0.050505$.

## Summary

1. **Base point.** $\hat\Pi$ is the odd not-a-knot $C^2$ cubic spline solution of `RESULT.md` (81 knots, spacing $\frac1{25}$ on $[-\frac85,\frac85]$), rebuilt exactly in rationals. We use the rational $q=q_N$ of `CERT.md`. $\hat\Pi\in W^{3,\infty}$, so it is admissible in $C^{1,\alpha}$ for every $\alpha$ and in $W^{2,\infty}$. $\Pi_N$ is not admissible in either.
2. **Sup-norm defect [Certified, given Section 6].** $\sup_{|p|\le\bar P}|S(\hat\Pi)(p)-\hat\Pi(p)|\le1.845\times10^{-8}$ at $f=0.4$ and $\le5.44\times10^{-7}$ at $f=0.95$ (paper units; scaled units $9.22\times10^{-9}$ and $2.72\times10^{-7}$).
3. **Slope-norm defect [Certified, given Section 6].** $\|(S(\hat\Pi)-\hat\Pi)'\|_\infty\le4.07\times10^{-7}=8.1\times10^{-6}\,\psis$ at $f=0.4$, and $\le1.47\times10^{-5}=2.9\times10^{-4}\,\psis$ at $f=0.95$.
4. **Every prior.** We enclose $S(\hat\Pi)$ at the 161 priors $p_k=k/100$. On each of the 160 cells between them we enclose $\partial_pS(\hat\Pi)$, splitting the cell that contains the switch prior $p_s$. Oddness gives $p<0$.
5. **Node values.** The window integrals and the towers $\mathcal A\hat\Pi$, $\mathcal A^2\hat\Pi$ are exact for the spline. The stage paths are enclosed by the paper's two-sided comparison (Lemma P), by the invariant band $[\lambda^*(D_{\min}),\lambda^*(D_{\max})]$ on through-zero paths, and by Lemma N on the first stretch of anchored paths.
6. **Derivative in $p$.** We enclose the variational equations of the paths by two-sided linear comparison. Anchored paths use $w=\partial_p\lambda\cdot|\Delta|$, which solves a linear equation that is regular at the edge. Through-zero paths use the bounded solution at the zero point. $\Dl$, $\partial_p\Dl$, $\partial_m\Dl$ and $-\partial_p\Delta$ are enclosed on $(p,m)$ boxes, including the switch layer and the type edges.
7. **What is not machine-checked [Proved, sketch].** Differentiability of the paths in $p$ and the form of their variational equations; the two linear comparison lemmas; differentiation under the integral; continuity of $S(\hat\Pi)$ at $p_s$. Section 6 states each, with a proof sketch.
8. **Validation.** `b1_selftest.py` passes all checks at both $f$ (0 failures). It checks the spline, the windows, the towers, the box fields, the paths and $\Pi_u'$ against independent float computations. The float model differs from the enclosure midpoint by $2\times10^{-9}$ ($f=0.4$) and $9\times10^{-9}$ ($f=0.95$).
9. **Size [Numerical].** The bounds are dominated by the first-order width of Lemma P, not by the defect itself; they fall like $1/N_m$ in the path step count. Against the indicative Newton–Kantorovich scale of `H1.md` ($\|(I-D)^{-1}\|\le3.8$, $r_{NL}=0.0096$, computed at $(q_M,\Pi_M)$, not at $\hat\Pi$), $3.8\,\eta$ is below $6\times10^{-5}$ in the slope norm, far below $r_{NL}$.
10. **Open (items 2–4).** We give no bound on $\delta''$ or on a Hölder seminorm of $\delta'$, so the defect is not yet in the $C^{1,\alpha}$ or $W^{2,\infty}$ norm that items 2–4 need. Section 7 lists what is missing and what can be reused.

---

## 1. The base point and why

$\hat\Pi$ is the spline solution at key `0.8_0.5_1.0_<f>_5` of `r1_solutions.npz`. That solution is in scaled units; in paper units $\hat\Pi(y)=2\,\Pi_{\rm scaled}(y/2)$. We round its knot values to rationals and rebuild the odd not-a-knot cubic spline exactly in `Fraction`, by banded elimination. We take $q=q_N$, the rational nearest to $q_{\rm float}$ with denominator at most $10^9$ ($72121410/437827309$ at $f=0.4$, $120805681/557894992$ at $f=0.95$). $\psi$ is a rational close to the midpoint of the slope range, and $h=\hat\Pi-\psi y$.

| $f$ | $\psi$ | $\hat\Pi'$ range | $\max\hat\Pi'/\psis$ | $\|h\|_\infty$ |
|---|---|---|---|---|
| 0.4 | $29937281/870009490\approx0.0344103$ | $[0.0344090,0.0344116]$ | $0.6814$ | $1.73\times10^{-6}$ |
| 0.95 | $44964815/919364697\approx0.0489086$ | $[0.0487997,0.0490174]$ | $0.9705$ | $1.14\times10^{-4}$ |

Why this choice, against items 2–4:
- **Item 4 (the space).** The NK argument must run in odd $C^{1,\alpha}$ with $\alpha>\frac12$, or in $W^{2,\infty}$ (`CERT.md` §2.2). $\Pi_N$ is piecewise linear, so its derivative jumps and it lies in neither space. A cubic spline is in $W^{3,\infty}$. Its $\hat\Pi''$ is Lipschitz and its $\hat\Pi'''$ is piecewise constant, with explicit rational bounds. So every norm in question is finite and computable exactly.
- **Items 2–3.** The fields are exact for piecewise-polynomial data, so the same exact windows and towers serve the first and second variations. The spline is the closest computed point to the continuous fixed point we know: `CERT.md` §1 reports $1.1\times10^{-6}$ and $4.1\times10^{-5}$ between $\Pi_N$ and it. A small defect makes the NK ball small, which is what the Lipschitz bound of item 3 needs.
- **NL holds at $\hat\Pi$ [Certified].** The slopes lie strictly inside $(0,\psis)$, so Lemma 2(c) of `RESULT.md` gives $\Dl\in(s,1)$ at every prior and type. The run checks $\frac12<\Dl<1$ on every box. So Theorem N applies, and $S(\hat\Pi)$ is defined at every prior.

## 2. The map

We write $S=q\Pi_c+(1-q)\Pi_u$. Here $\Pi_c$ is the constrained block of the paper,
$$\Pi_c(p)=\kappa p+\psi\big[(1+\beta+\sigma\kappa)\rho-\beta\rho^2\big]p+(1+\beta+\sigma\kappa)\,\mathcal Ah(p)-\beta\,\mathcal A^2h(p),\qquad \mathcal AF(p)=\E F(\rho(p+e)),$$
and $\Pi_u=-\kappa\int\lambda\,\Delta\,f_z\,dm$ is the uninformed block under the stage play of Theorem N, with
$$\Delta(p,m)=c_1m-c_2p-\tfrac\beta\kappa W_0[h](p,m),\qquad c_1=1-s-\tfrac\beta\kappa\psi\rho s,\quad c_2=\tfrac\beta\kappa\psi\rho,\qquad W_0[h](p,m)=\E[h(\rho(p+e))\mid m].$$
This uses $\E[e\mid m]=sm$. The defect is $\delta=S(\hat\Pi)-\hat\Pi$; $\delta$ is odd [Proved: $h$ is odd, $f_e,f_\nu$ are even, and the stage play is odd in $(p,m)$], so we work on $[0,\bar P]$.

## 3. Method (a): $S(\hat\Pi)$ at the nodes

**Towers, exact [Certified].** $e$ has the four-fold B-spline density, so
$$\mathcal AF(p)=\rho^{-4}\sum_{j=0}^4c_jF^{(-4)}(\rho(p+\xi_j)),\qquad c_j=\frac{(-1)^j\binom4j}{0.8^4},\quad \xi_j=-1.6+0.8j,$$
$$\mathcal A^2F(p)=\rho^{-12}\sum_{i,j}c_ic_jF^{(-8)}\big(\rho^2(p+\xi_i)+\rho\xi_j\big).$$
Here $F^{(-k)}$ is the $k$-fold antiderivative of the spline, as an exact piecewise polynomial (degrees up to 11). We evaluate it in interval arithmetic on the rational coefficients. $\mathcal Ah'$ and $\mathcal A^2h'$ use $h^{(-3)}$ and $h^{(-7)}$.

**Windows, exact [Certified].** $W_0[h](p,m)=\int h(\rho(p+x))f_e(x)f_\nu(m-x)\,dx\,/\,f_z(m)$ is the integral of a degree-6 polynomial on each piece. We break the window at every knot of $h$ (that is, at $x=2y_i-p$) and every knot of $f_e$, and integrate each piece by 4-point Gauss–Legendre. That rule is exact at degree 7, and we widen its mpmath nodes and weights outward. The breakpoints are intervals. We sort their lower and upper ends separately (order statistics), so each piece is enclosed even when two breakpoints overlap. A piece of possibly zero length is bounded by $|{\rm len}|\cdot\sup|{\rm integrand}|$. For $|m|>1.2$ we substitute $x=\pm(1.6-Lt)$, $L=2-|m|$. That divides out the edge factor of $f_z$ exactly and removes the $0/0$.

**Monotonicity [Proved].** $\partial_m\Delta=1-\Dl>0$, since $\Dl<1$ is certified. $\partial_p\Delta=-\frac\beta\kappa\rho\,\E[\hat\Pi'(\rho(p+e))\mid m]<0$, since $\hat\Pi'>0$ exactly. So on a $(p,m)$ box the range of $\Delta$ is attained at its corners. We enclose $\Delta$ on the grid $p_k\times m_j$. The $m$ grid has $N_m$ uniform steps on $[-2,2]$, plus a geometric refinement $\varepsilon\cdot1.35^k$ near the edges, with $\varepsilon=10^{-9}$. We enclose the switch prior $p_s$ ($\Delta(p_s,2)=0$) by interval bisection: $p_s\in[0.748282895232955,0.748282895232963]$ at $f=0.4$ and $p_s\in[0.0486593607375476,0.0486593607375525]$ at $f=0.95$.

**Box fields [Certified].** On each grid box $P\times M$:
- **$\Dl$.** It lies in $s+\frac\beta\kappa s\rho(\psi+\mathrm{hull}\,h'(Y_w))$ (Lemma 2(c), `RESULT.md`). Here $Y_w=\rho(P+[\max(-1.6,M_{lo}-0.4),\min(1.6,M_{hi}+0.4)])$ is the reachable window. We intersect this with a centred form, $\Dl(p_c,m_c)+\partial_m\Dl(P\times M)\,(M-m_c)+\frac\beta\kappa s\rho^2\,\mathrm{hull}\,h''\,(P-p_c)$, where $\partial_m\Dl(p_c,m_c)$ comes from the exact window $W_1=\partial_mW_0$ at points.
- **$\partial_p\Dl$.** It lies in $\frac\beta\kappa s\rho^2\,\mathrm{hull}\,h''$.
- **$\partial_m\Dl$.** Near the edge we use $\frac\beta\kappa\frac23\rho^2\,\mathrm{hull}\,h''$. In the interior we use the second-moment formula, with $G$ replaced by $G-g_c x$ to cancel the large part.
- **$A_p=-\partial_p\Delta$.** It lies in $\frac\beta\kappa\rho(\psi+\mathrm{hull}\,h')$, intersected with a centred form built on $W_0[h']$ at the centre.

All hulls come from tables of $h,h',h''$ on cells of $\frac1{200}$, read by sparse-table range queries.

**Paths, values [Certified, given Lemma P and Lemma N of the paper].**
- **Through-zero paths ($p<p_s$).** The share $\lambda$ lies in the band $[\lambda^*(D^-),\lambda^*(D^+)]$, with $D^\pm$ the running min and max of $\Dl$ outward from the zero region (Lemma P, through-zero part). With $\lambda$ in the band, $\int_a^b\lambda\Delta f_z$ is enclosed on each step by the exact moments $I_0=\int f_z$, $I_1=\int(m-a)f_z$ and $J_1=\int(b-m)f_z$, and by $\Delta$ at the step ends. For example, on an upward step $\int\Delta f_z\in\Delta(a)I_0+(1-D)I_1$.
- **Anchored paths ($p>p_s$).** These start at $m=2$, $\lambda=\frac12$. On the first stretch $t=2-m\le\varepsilon$, Lemma N gives $\lambda\in[\frac12,\frac12+\sqrt{\varepsilon/\delta_{\min}}]$, or the cap $\lambda^*(D)$ in the switch boxes. After that, implicit-Euler comparison steps (Lemma P, the `iroot_upper`/`iroot_lower` construction of the paper's `code/project/r14_enc.py`) carry an enclosure $[L,U]$ capped by $\lambda^*(\max D)$.
- **Combination.** $S(\hat\Pi)(p_k)=q\,\Pi_c(p_k)+(1-q)\Pi_u(p_k)$, with the tower terms exact.

## 4. Method (b): the derivative in $p$, cell by cell

On a cell $P=[p_k,p_{k+1}]$ we enclose
$$\delta'(P)\subset q\,\Pi_c'(P)+(1-q)\,\Pi_u'(P)-\hat\Pi'(P).$$
$\Pi_c'$ uses the exact towers of $h'$ on $P$. For $\Pi_u'$ we differentiate under the integral (Lemma 6.3): $\Pi_u'=-\kappa\int(\partial_p\lambda\,\Delta+\lambda\,\partial_p\Delta)f_z$. The work is in $\partial_p\lambda$. We write $x=2\lambda-1$ and $\Phi(\lambda,D)$ for the right side of the stage equation $s(1-D)\Delta\,\lambda'=\Phi$, so that $-\Phi_\lambda=D/x^2+1-D$ and $\Phi_D=(1+x^2)/(2x)$.

**Anchored paths ($p>p_s$).** Put $t=2-m$, $A=|\Delta|$ and $w=A\,\partial_p\lambda$. Then (Lemma 6.1)
$$\frac{dw}{dt}=-\frac{D}{x^2A}\,(w-\xi_w),\qquad w(0)=0,\qquad \xi_w=-A_p\,\phi+A\,D_p\,\frac{(1+x^2)x}{2D},\quad \phi=\frac{\Phi x^2}{D},$$
and $\Pi_u'=\kappa\int(w+\lambda A_p)f_z$. The coefficient $D/(x^2A)$ is positive and unbounded at $t=0$. The equation pulls $w$ towards $\xi_w$, and $\xi_w$ is bounded. So $w$ stays in the hull of $0$ and the running range of $\xi_w$. On each step we use the two-sided comparison (Lemma 6.2):
- away from $\xi_w$, contraction by $1/(1+a_\ell h)$;
- towards it, closing by $\max(0,1-a_hh)$.

Here $[a_\ell,a_h]$ encloses $D/(x^2A)$ on the step, and $\phi$ uses the monotone enclosure of $\Phi$ when $L>\frac12$. Without the closing factor the enclosure collapses to the hull of $\xi_w$, which is as large as $w$. With it, the anchored widths fall to $5.7\times10^{-7}$ ($f=0.4$).

**Through-zero paths ($p<p_s$).** We write $\lambda=\lambda(p,m)$ through the scaled variable $\tilde s$ along the path and split $\partial_p\lambda=\tilde\nu-|\Delta|\mu A_p$:
- **$\tilde\nu$.** This is the derivative at fixed $\Delta$. It solves $s(1-\tilde D)\,\tilde\nu'=\Phi_\lambda(\tilde\nu-\tilde\xi)$, with $\tilde\xi=\tilde D_p\,[r_1+r_2/(1-D)]$, $\tilde D_p=D_p+D_mA_p/(1-D)$, $r_1=x(1+x^2)/(2(D+(1-D)x^2))$ and $r_2=\Phi/(-\Phi_\lambda)$.
- **$\mu$.** This is the derivative in the path variable. It solves $s(1-\tilde D)\,\mu'=-b(\mu-\xi_\mu)$, with $\xi_\mu=\Phi_D\tilde D'/b$, $\tilde D'=\pm D_m/(1-D)$ and $b=-\Phi_\lambda+1-D-s\tilde D'$.

Both start at the zero region from the bounded (Briot–Bouquet) solution. Its value lies in the hull of $\tilde\xi$ (respectively $\pm\xi_\mu$) over the zero-region steps (Lemma 6.1(b)). We then track both outward with the same two-sided comparison. Then $\Pi_u'=-\kappa\int[\tilde\nu\Delta-|\Delta|\mu A_p-\lambda A_p]f_z$, assembled from signed step integrals. The side terms $\kappa(T_1+T_2)$ are at most $1.2\times10^{-8}$ ($f=0.4$) and $3.2\times10^{-6}$ ($f=0.95$).

**Switch cell.** We split the cell that contains $p_s$ into a through-zero box $[p_k,\overline{p_s}]$ and an anchored box $[\underline{p_s},p_{k+1}]$. $S(\hat\Pi)$ is continuous at $p_s$ (Lemma 6.4), so the mean-value combination below holds across the split.

**Combination [Certified].** On each cell,
$$\delta(p)\in\delta(p_k)+[0,p_{k+1}-p_k]\cdot\delta'(P).$$
In the switch cell we use $\delta(p_k)$ on the through-zero side and $\delta(p_{k+1})$ on the anchored side. The sup bound is the largest $|\cdot|$ over cells and nodes. The slope bound is $\max_P|\delta'(P)|$; it is a valid bound on $\|\delta'\|_{L^\infty}$, the Lipschitz constant of $\delta$.

## 5. Results

Grid: 160 cells in $p$ ($p_k=k/100$), so $N_p=161$ nodes; $N_m$ uniform path steps on $[-2,2]$, plus edge refinement.

| $f$ | $N_m$ | $\max_k|\delta(p_k)|$ | $\sup|\delta|$ | $\|\delta'\|_\infty$ | $\|\delta'\|_\infty/\psis$ | cells (tz/an) | runtime |
|---|---|---|---|---|---|---|---|
| 0.4 | 4000 | $1.514\times10^{-8}$ | $\mathbf{1.845\times10^{-8}}$ | $\mathbf{4.072\times10^{-7}}$ | $8.06\times10^{-6}$ | 75 / 86 | 169 s |
| 0.95 | 8000 | $4.032\times10^{-7}$ | $\mathbf{5.438\times10^{-7}}$ | $\mathbf{1.466\times10^{-5}}$ | $2.90\times10^{-4}$ | 5 / 156 | 320 s |
| 0.95 | 2000 | $1.472\times10^{-6}$ | $1.664\times10^{-6}$ | $1.916\times10^{-5}$ | $3.79\times10^{-4}$ | 5 / 156 | 91 s |

All bounds are in paper units; in scaled units the sup values are halved.

Where the bounds come from:
- **Node values.** These are dominated by the enclosure width, not by the midpoint. At $f=0.4$ the widths are at most $2.95\times10^{-8}$, against a midpoint distance of $2\times10^{-9}$ from the float model. At $f=0.95$ they are at most $8.0\times10^{-7}$, against $9\times10^{-9}$. The width is the first-order width of Lemma P on anchored paths: $|\delta(p_k)|$ grows towards $p=\bar P$ ($1.5\times10^{-8}$ at $p=1.6$, $f=0.4$), and it falls by $3.65$ when $N_m$ goes from 2000 to 8000 at $f=0.95$. The through-zero nodes are much tighter, at most $3.8\times10^{-9}$ at $f=0.4$.
- **Slopes.** The largest $|\delta'(P)|$ is on the anchored cells next to $p=\bar P$, for example $[-4.07,2.78]\times10^{-7}$ on $[1.59,1.60]$ at $f=0.4$. The width of $\Pi_u'$ is at most $5.7\times10^{-7}$ on anchored cells ($2.2\times10^{-5}$ at $f=0.95$) and $2.8\times10^{-8}$ on through-zero cells ($7.3\times10^{-6}$). The width of $\Pi_c'$ is at most $8\times10^{-8}$ ($2.6\times10^{-6}$).
- **The true defect [Numerical].** The enclosure midpoints suggest it is about $10^{-9}$ at $f=0.4$ and $10^{-8}$ at $f=0.95$. The bounds above are therefore pessimistic by one to two orders of magnitude, and they improve linearly with $N_m$. Run time is linear in $N_m$.

`b1_run_<f>.out` lists the node enclosures at every $0.16$ and the five worst cells. `b1_run_<f>.json` holds all node and cell enclosures. The third row is from `python3 b1_run.py 0.95 160 2000`, which overwrites the $f=0.95$ output files.

**Validation [Numerical].** `b1_selftest.py` passes with 0 failures at both $f$. It checks:
1. the exact spline against `r1_solutions`;
2. $W_0$ against scipy `quad`;
3. $\mathcal Ah$, $\mathcal Ah'$ and $\mathcal A^2h$ against Gauss–Legendre quadrature split at the knots and against nested quadrature (agreement to $10^{-19}$);
4. the box fields $\Dl$, $\partial_p\Dl$, $\partial_m\Dl$ and $A_p$ against finite differences of $W_0$;
5. the $\lambda$ band and the Lemma P enclosure against float paths of `gapmodel` at $p=0,0.28,0.72,1.0,1.6$;
6. the cell enclosures of $\Pi_u'$ against centred finite differences of the float $\Pi_u$, on anchored, through-zero and both switch boxes.

## 6. What is not machine-checked: the analytic lemmas

The certificate is a correct enclosure **if** the following hold. We state each with a proof sketch. Writing them out in full is the one step between [Certified, given Section 6] and [Certified].

**Lemma 6.1 (differentiability of the paths in $p$) [Proved, sketch].**
- (a) Anchored paths. For $p$ in a closed interval of $(p_s,\bar P]$, $\lambda(p,\cdot)$ is $C^1$ in $p$ on $(-2,2]$. The function $w=|\Delta|\partial_p\lambda$ is continuous up to $t=0$ with $w(0)=0$, and it solves the linear equation of Section 4.
- (b) Through-zero paths. On $[0,p_s)$, $\tilde\nu$ and $\mu$ exist, are continuous, and are the unique bounded solutions of their equations at the zero region.

*Sketch.*
- (a) Near the anchor, $\lambda'=\Phi/(s(1-D)\Delta)$ is singular. Invert it: $t$ as a function of $x=2\lambda-1$ solves $dt/dx=xA/F(x,t,p)$. This is a regular ODE with $F(0,0,p)=D(p,2)/2>0$ and $C^1$ data, since $h\in W^{3,\infty}$ makes $D$, $D_p$, $D_m$ and $A_p$ Lipschitz up to the edge. So $t(x,p)$ is $C^1$; since $|\Delta(p,2)|>0$ for $p>p_s$, $t\approx x^2|\Delta(p,2)|/(2F(0,0,p))$, so $\partial_pt=O(x^2)$ and $\partial_xt\asymp x$. Hence $\partial_p\lambda=-\frac12\partial_pt/\partial_xt=O(x)$ and $w=O(x)\to0$. Differentiating the stage equation in $p$ and multiplying by $A$ gives the $w$ equation.
- (b) At the zero region the stage equation is of Briot–Bouquet type with a negative eigenvalue (Lemma N: $\Phi_\lambda\le-1$). The variational equation inherits a unique bounded solution, which depends continuously on parameters, and its value at the zero point is $\tilde\xi$ there. Its outward continuation stays in the hull of the running $\tilde\xi$ by Lemma 6.2. The same argument applies to $\mu$, with $b>0$ certified on every box.

**Lemma 6.2 (two-sided linear comparison) [Proved].** Let $u'=-a(t)(u-\xi(t))$ on a step of length $k$, with $a\in[a_\ell,a_h]$, $a_\ell>0$ and $\xi\in\Xi$ on the step. Then $u$ at the end of the step lies in $\Xi\cup[\Xi+(u_0-\Xi)\cdot c]$ with $c\in[\max(0,1-a_hk),1/(1+a_\ell k)]$, taken componentwise on the two sides of $\Xi$. Away from $\Xi$, $|u-\Xi|$ decays at least like $e^{-a_\ell k}\le1/(1+a_\ell k)$. Towards $\Xi$, $u$ moves by at most $a_hk|u-\xi|$, and it cannot cross $\Xi$. In $\tilde s$ the factor $s(1-\tilde D)$ is absorbed into $a$, so both through-zero equations are of this form.

**Lemma 6.3 (differentiation under the integral) [Proved, sketch].** $p\mapsto\Pi_u(p)$ is Lipschitz on each closed interval that avoids $p_s$, and $\Pi_u'=-\kappa\int\partial_p(\lambda\Delta)f_z$ a.e. The integrand is bounded uniformly on the cell by Lemma 6.1 (for anchored paths, $|\partial_p\lambda\,\Delta|=|w|$ is bounded). Dominated convergence then applies to the difference quotients. A Lipschitz function is the integral of its a.e. derivative, so the cell enclosure of the integrand bounds the increment, and that is all Section 4 uses.

**Lemma 6.4 (continuity at the switch) [Proved, sketch].** $S(\hat\Pi)$ is continuous at $p_s$. This adapts Case 3 of the Supplement's continuity proof (paths of different kinds near an edge, where $|\Delta(e)|$ is small). As $p\uparrow p_s$, the through-zero zero point goes to the edge. As $p\downarrow p_s$, the anchored path starts at $\Delta(p,2)\to0$. Both converge to the same limiting path, uniformly away from an $O(\sqrt{|p-p_s|})$ layer whose $f_z$-mass vanishes. Only continuity is needed, because each side of the split cell is handled with its own node.

**From the paper and `RESULT.md` (used as proved).**
- Lemma 2(c) of `RESULT.md` (the $\Dl$ window bound).
- Supplement Lemma P (the two-sided implicit-Euler comparison, and the through-zero band).
- Supplement Lemma N (contraction and lift-off, used for the first stretch).
- The interval library `r13_ia` (outward rounding of $+,-,\times,\div,\sqrt{}$).

**Floating-point inputs that need no rigor.** The knot values and $q$ are rounded to rationals once, and from then on the base point is the exact rational spline. The Gauss–Legendre nodes come from mpmath, and we widen them outward before use.

## 7. What remains for items 2–4

1. **The defect in the right norm.** NK in $C^{1,\alpha}$ ($\alpha>\frac12$) or $W^{2,\infty}$ needs $[\delta']_{C^{0,\alpha}}$ or $\|\delta''\|_\infty$. We bound neither. The cheapest route is a cell enclosure of $\delta''$, using second variations of the paths, which is the same machinery as item 3. With $\|\delta'\|_\infty$ and $\|\delta''\|_\infty$ in hand, $[\delta']_\alpha\le2\|\delta'\|_\infty^{1-\alpha}\|\delta''\|_\infty^\alpha$. Near the edges $\delta''$ may blow up like $(\text{edge}-|m|)^{-1/2}$ inside $\Pi_u$ (`CERT.md` §2.2). A Hölder bound may then be possible where a $W^{2,\infty}$ bound is not, which is one more reason to prefer $C^{1,\alpha}$.
2. **Item 2, the inverse $\|(I-D_\Pi S)^{-1}\|$ at $(q_N,\hat\Pi)$.** Section 4 already computes the variation of $\lambda$ in one direction, $\partial_p$. The variation in a direction $k$ has the same structure: $\xi_w$, $\tilde\xi$ and $\xi_\mu$ get $W_0[k]$ and $W_0[k']$ in place of $A_p$ and $D_p$. So the comparison ODEs and box fields carry over. What is new is uniformity over the unit ball of $k$ (a finite basis plus a tail estimate), and a Neumann or Krawczyk-type bound for the inverse. The value $3.80$ in `H1.md` is at $(q_M,\Pi_M)$ and is not a bound at $\hat\Pi$.
3. **Item 3, Lipschitz bound of $D_\Pi S$.** This needs second variations, the variation of $X'$, and the second-derivative bound of $\Pi_u$. These are the seven uniform constants of Supplement app:cap. Our $W^{3,\infty}$ base point gives Lipschitz $D_p$, $D_m$ and $A_p$ up to the edge, which those bounds need.
4. **Item 4, the space.** $\hat\Pi$ is admissible (Section 1). The ball in the NL set must also keep $\Dl\in(\frac12,1)$ and $\Pi'\in(0,\psis)$. At $f=0.95$ the slope margin is $1-0.9705=0.0295$ of $\psis$, about $1.5\times10^{-3}$ in absolute terms. That margin limits the NK radius there more than the defect does.
5. **Indicative closure [Numerical, indicative].** With $K\approx3.8$ and the slope defect $\eta\le1.5\times10^{-5}$, $K\eta\approx6\times10^{-5}$. This is below $r_{NL}\approx0.0096$ and below the $f=0.95$ slope margin. So, once items 2–3 are done at $\hat\Pi$, the defect is not the binding constraint.

## 8. Reproduction

```
cd gap-eq/code
python3 b1_run.py 0.4 160 4000      # ~3 min; writes b1_run_0.4.out, .json
python3 b1_run.py 0.95 160 8000     # ~5.5 min; writes b1_run_0.95.out, .json
python3 b1_selftest.py 0.4          # writes b1_selftest_0.4.out
python3 b1_selftest.py 0.95         # writes b1_selftest_0.95.out
```
The arguments are $f$, the number of $p$ cells and $N_m$. The scripts need `r1_solutions.npz` and `c_vendor/` at the paths of the existing `c_*` scripts.

## 9. Suggested LaTeX

```latex
\begin{proposition}[Defect of the spline solution]\label{prop:defect}
Let $(s,\rho,a)=(\tfrac45,\tfrac12,1)$, $n=5$, and let $q_N$ be the rational of
Theorem~\ref{thm:Egap} at $f\in\{0.4,0.95\}$. Let $\hat\Pi$ be the odd not-a-knot cubic spline
with knots $\{k/25\}_{|k|\le40}$ and the rational knot values of the computed solution, so that
$\hat\Pi\in W^{3,\infty}$ and $0<\hat\Pi'<\psis$. Then $\Dl\in(\tfrac12,1)$ at every prior and
type, the operator $S$ is defined at $\hat\Pi$, and, with $\delta=S(\hat\Pi)-\hat\Pi$,
\[
\sup_{|p|\le\bar P}|\delta(p)|\le
\begin{cases}1.85\times10^{-8},& f=0.4,\\ 5.44\times10^{-7},& f=0.95,\end{cases}
\qquad
\|\delta'\|_{L^\infty}\le
\begin{cases}4.1\times10^{-7}=8.1\times10^{-6}\,\psis,& f=0.4,\\
1.5\times10^{-5}=2.9\times10^{-4}\,\psis,& f=0.95.\end{cases}
\]
\end{proposition}

\noindent\emph{Proof.} The constrained block and the windows $\E[h(\rho(p+e))\mid m]$ are
integrals of piecewise polynomials and are evaluated exactly in outward-rounded interval
arithmetic. At the priors $p_k=k/100$ the stage paths are enclosed by Lemma~\ref{lem:P} and,
on the first stretch of anchored paths, by Lemma~\ref{lem:N}. Between priors, $\partial_p\lambda$
solves a linear equation that pulls it towards a bounded forcing; on anchored paths we write it
for $w=|\Delta|\,\partial_p\lambda$, which is regular at the type edge with $w=0$ there, and on
through-zero paths we take the bounded solution at the zero point. A two-sided comparison then
encloses $\partial_pS(\hat\Pi)$ on every cell, using box enclosures of $\Dl$, $\partial_p\Dl$,
$\partial_m\Dl$ and $\partial_p\Delta$; the cell containing the switch prior is split, and
$S(\hat\Pi)$ is continuous there. The defect is odd. \qed

\begin{remark}
The bounds are set by the first-order width of the implicit-Euler comparison and decrease in
proportion to the number of path steps; in floating point the defect is of order $10^{-9}$
($f=0.4$) and $10^{-8}$ ($f=0.95$). A Newton--Kantorovich argument in $C^{1,\alpha}$,
$\alpha>\tfrac12$, additionally needs a H\"older bound on $\delta'$, an inverse bound for
$I-D_\Pi S$ at $(q_N,\hat\Pi)$, and a Lipschitz bound for $D_\Pi S$ on a ball.
\end{remark}
```
