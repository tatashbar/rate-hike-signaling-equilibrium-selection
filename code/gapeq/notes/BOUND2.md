# CERT.md Section 4, item 2: a bound on $\|(I-D_\Pi S)^{-1}\|$ on the function space

Code: `gap-eq/code/b2_core.py` (interval arithmetic, calibration constants, the anchored profile table, the type density), `b2_cert.py` (the certificate), `b2_check.py` (floating-point cross-checks of every certified component), `b2_num.py` (floating-point finite-difference reference for the whole operator). Each script writes a `.out` next to it. We use numpy and mpmath, and `gapmodel.py` only in `b2_num.py` (float reference). We edited no existing file.

Status labels, as in `CERT.md`: **[Proved]** proof given here; **[Sketched]** a proof outline only (listed in Section 9); **[Certified]** outward-rounded interval arithmetic in `b2_cert.py`; **[Numerical]** floating point, not enclosed; **[Conjecture]** not proved.

Units: scaled units of `RESULT.md`/`H1.md` ($z\in[-1,1]$, $\bar P=0.8$; $e$ is a sum of four $U[-0.2,0.2]$, $\nu\sim U[-0.2,0.2]$). Slopes and the slope norm are the same as in paper units. Calibration $B=(s,\rho,a)=(\frac45,\frac12,1)$, $n=5$, $\beta=0.99$, $\kappa=0.1$, $\sigma=1$.

## Summary

1. **Object.** $\mathcal D(\Pi)$ is the operator given by the first-variation formulas of $S_q$ at $\Pi$: the constrained block $q[(1+\beta+\sigma\kappa)\mathcal A-\beta\mathcal A^2]$ plus $(1-q)\,\mathcal U$, where $\mathcal U$ is the linearized uninformed block. It equals $D_\Pi S$ wherever $S$ is differentiable (H1). Norm: $\|h\|_X=\|h'\|_\infty$ on odd Lipschitz $h$ on $[-\bar P,\bar P]$.
2. **New kernel [Proved, given the sketched Lemma 2(a)].** At anchored priors, $\mathcal Uh(p)=\beta\int k\,F_p\,dw+\beta c_0F_p(1)$, with an explicit kernel $k$ and point mass $c_0$. On a linear base the anchored path is one universal profile $\Lambda(\sigma)$ in $\sigma=\ln\frac{m_0-w}{m_0-1}$, with a closed-form inverse $\sigma(\lambda)$ and the identity $\int_0^\sigma\Lambda'(t)e^{-\int_t^\sigma a}dt=(e^\sigma-1)\Lambda'(\sigma)$.
3. **Kernel bounds [Proved].** $T=\int k+c_0\le R$. The cumulative kernel satisfies $\int|\partial_{m_0}\mathcal K|\,dw\le B^*+t_1$, with $B^*\to\Phi_D/\gamma$ in the stationary limit. This is the anchored analogue of `H1.md` Lemma 3.3(b). We also have an explicit formula for $\partial_{m_0}T\le0$.
4. **Certified at $f=0.4$, base $\Pi_L=\hat\psi p$, $q=q_N$ [Certified].** $\|\mathcal D(\Pi_L)\|_X\le\theta_L=0.59650$, so $\|(I-\mathcal D(\Pi_L))^{-1}\|_X\le\mathbf{2.4783}$. The parts are: constrained $N_c\le0.95994$ (crude $L_c=1.2925$), through-zero $N_{tz}\le0.52189$, anchored $N_{an}\le0.52482$.
5. **At $f=0.95$ [Certified].** $\theta_L\le0.70432$, so $\|(I-\mathcal D(\Pi_L))^{-1}\|_X\le3.3821$.
6. **Against the numerics [Numerical].** Finite differences give $\|\mathcal D\|_X=0.5853$ and $\|(I-\mathcal D)^{-1}\|_X=2.312$ at $\Pi_L$, and $2.309$ at $\hat\Pi$ ($f=0.4$). At $f=0.95$ they give $0.636$, $2.712$ and $2.716$. So the certified bound is within 7% of the truth at $f=0.4$ and within 25% at $f=0.95$. `H1.md`'s bound was $3.80$, at $(q_M,\Pi_M)$.
7. **Transfer to $\hat\Pi$ [Proved, conditional on item 3].** $\|(I-\mathcal D(\hat\Pi))^{-1}\|_X\le K_L/(1-K_L\varepsilon_D)$, where $\varepsilon_D=\|\mathcal D(\hat\Pi)-\mathcal D(\Pi_L)\|_X$. We have $\|\hat\Pi'-\hat\psi\|_\infty\le1.28\times10^{-6}$ and $\|\hat\Pi''\|_\infty\le2.73\times10^{-5}$ at $f=0.4$, so a Lipschitz constant as crude as $L_{\mathcal D}\le10^4$ from item 3 would give $\le2.56$. Numerically $\varepsilon_D\approx2\times10^{-3}$, which is the finite-difference noise level. Equivalently, $(I-\mathcal D(\Pi_L))^{-1}$ serves as the approximate inverse in a radii-polynomial Newton–Kantorovich argument.
8. **Transfer to $W^{2,\infty}$ / $C^{1,\alpha}$ [Proved abstractly; constants open].** The bound transfers if $(\mathcal Dh)''$ splits as a contraction $\theta_2<1$ on $h''$ plus a bounded $C_{21}$ on $h'$. Then $\|(I-\mathcal D)^{-1}\|_Y\le\max\{K_X(1+\mu C_{21}/(1-\theta_2)),\,1/(1-\theta_2)\}$. $\theta_2$ and $C_{21}$ are item 4.
9. **Not machine-checked.** These are only sketched: Gateaux differentiability of the anchored path in the fields (equality $\mathcal D=D_\Pi S$ needs (H1)), differentiation under the integral in $p$, and continuity of $\mathcal Dh$ across the switch prior $p_s$. Numerics also assume that numpy's `exp`/`log`/`log1p` err by at most a few ulp (we widen by about 18 ulp).
10. **Validation.** Every certified component lies above its float value from `b2_check.py`. For example: $N_2$ is $0.05112$ (float) against $0.05332$ (certified); $|\partial T|$ is $7.19\times10^{-4}$ against $7.33\times10^{-4}$; the through-zero norm is $R=0.94310$ against $0.94502$; $N_c$ is $0.95919$ against $0.95994$. `b2_cert.py` runs in 30 s per $f$.

---

## 1. What is bounded, and at which base point

Recall from `H1.md` §1–3: $S_q(\Pi)=q\,\Pi_c+(1-q)\,\Pi_u$, with $\Pi_c=(1+\beta+\sigma\kappa)\mathcal A\Pi-\beta\mathcal A^2\Pi+\kappa p$ and $\Pi_u=-\kappa\int\lambda\,\Delta\,f_z$. Here $\Delta_p(m)=(1-s)m-\frac\beta\kappa W_p\Pi(m)$ and $\Dl_p=1-\Delta_p'$ (Lemma 1.1 there). For a direction $h$ put $F=F_p=W_ph$, so $F_p(w)=\E[h(\rho(p+e))\mid z=w]$. Then $\delta\Delta=-\frac\beta\kappa F$ and $\delta\Dl=\frac\beta\kappa F_w$. With $v=\delta(\lambda\Delta)$, the stage equation $\Delta\lambda'=\Phi(\lambda,\Dl)$ linearizes to
$$v_m=-\frac{\Dl}{x^2\Delta}\,(v-\lambda\,\delta\Delta)+\frac{1-\lambda}{x}\,\delta\Dl,\qquad x=2\lambda-1,\qquad \delta\Pi_u=-\kappa\int v\,f_z .\tag{1.1}$$
This uses $\Phi_\lambda+1-\Dl=-\Dl/x^2$ and $\Phi_D-\lambda=(1-\lambda)/x$. We define $\mathcal D(\Pi)h=q[(1+\beta+\sigma\kappa)\mathcal Ah-\beta\mathcal A^2h]+(1-q)\,\mathcal U h$, with $\mathcal Uh=\delta\Pi_u$ from (1.1). This is the variational operator. If $S_q$ is Gateaux differentiable at $\Pi$ (hypothesis (H1) of `CERT.md` §2), it equals $D_\Pi S_q(\Pi)$.

**Base point.** We certify at the linear profile $\Pi_L=\hat\psi p$, where $\hat\psi$ is the rational slope of `BOUND1.md` §1 ($29937281/870009490$ at $f=0.4$, $44964815/919364697$ at $f=0.95$), at $q=q_N$. We then transfer to the spline $\hat\Pi$ by a perturbation argument (Section 7). The reason is structural. At $\Pi_L$, $W_p\Pi_L(w)=\hat\psi\rho(p+sw)$, so $\Dl\equiv D_L=s+\frac\beta\kappa\hat\psi\rho s$ is constant and $\Delta_p(m)=(1-D_L)(m-m_0)$ is linear, with $m_0=k p$ and $k=(D_L-s)/(s(1-D_L))$. At $\hat\Pi$ the field $\Dl$ varies by $10^{-5}$ ($f=0.4$, `b2_num_0.4.out`), and the operator differs by less than the finite-difference noise (Section 6).

| $f$ | $D_L$ | $R=\lambda^*(D_L)$ | $\gamma$ | $\Phi_D(R)$ | $k$ | switch prior $p_s=1/k$ | $q_N$ |
|---|---|---|---|---|---|---|---|
| 0.4 | 0.9362648 | 0.9431046 | 19.70452 | 1.0073055 | 2.672477 | 0.374185 | 0.1647257 |
| 0.95 | 0.9936779 | 0.9937564 | 162.1766 | 1.0000790 | 38.29412 | 0.026114 | 0.2165384 |

Here $\gamma=-\Phi_\lambda(R,D)/(1-D)=2(R-r_2)/(2R-1)$, where $r_2<\frac12$ is the second root of $2(1-D)\lambda^2+(2D-1)\lambda-D=0$; $R$ is the first root. Priors with $|p|<p_s$ are **through-zero** ($|m_0|<1$; `H1.md` applies verbatim with $D_M\to D_L$). Priors with $p_s<|p|\le\bar P$ are **anchored** at the top type edge $w=1$, where $\lambda=a/(1+a)=\frac12$. There $\Delta<0$ on the whole type range. Write $d_0=m_0-1\in(0,k\bar P-1]$ ($k\bar P-1=1.13798$ at $f=0.4$ and $29.635$ at $f=0.95$). Oddness gives $p<0$.

---

## 2. The anchored profile (closed form)

Let $y=1-w\in[0,2]$ be the distance from the anchor, $d=d_0+y=m_0-w$ and $\sigma=\ln(d/d_0)$. On $\Pi_L$ the path $\lambda(w)$ solves $\lambda_y=\Phi(\lambda,D)/((1-D)d)$ with $\lambda=\frac12$ at $y=0$. So $\lambda=\Lambda(\sigma)$ with
$$\Lambda'=\frac{\Phi(\Lambda,D)}{1-D}=\frac{2(R-\Lambda)(\Lambda-r_2)}{2\Lambda-1},\qquad\Lambda(0)=\tfrac12 ,$$
which is the same for every anchored prior.

**Lemma 1 (profile) [Proved].**
- (a) The inverse is $\sigma(l)=\frac12\big[\alpha_1\ln\frac{R-1/2}{R-l}+\alpha_2\ln\frac{l-r_2}{1/2-r_2}\big]$, with $\alpha_1=\frac{2R-1}{R-r_2}$ and $\alpha_2=\frac{2r_2-1}{R-r_2}$ (partial fractions of $d\sigma/dl=x/(2(R-l)(l-r_2))$). $\Lambda$ increases from $\frac12$ to $R$.
- (b) As functions of $l=\Lambda$, the following are decreasing on $(\frac12,R)$: $a=\frac{D}{(1-D)x^2}$, $b=\frac{1-l}x$, $\Phi_D=l+b$ (since $\partial_l\Phi_D=1-x^{-2}<0$) and $\Lambda'$ (since $(R-l)(l-r_2)$ is decreasing for $l>\frac{R+r_2}2$, and $\frac{R+r_2}2<\frac12$). Also $a\ge a(R)=\gamma-1$. Near $\sigma=0$, $x^2\ge8(R-l_1)(l_1-r_2)\,\sigma$ for $\Lambda\le l_1$, because $\sigma\le x^2/(8\min_{[1/2,l]}(R-u)(u-r_2))$.
- (c) $\Lambda''=-(1+a)\Lambda'$, because $\Phi_\lambda/(1-D)=-a-1$. Put $E(t,\sigma)=\exp(-\int_t^\sigma a)$. Then $V(\sigma):=\int_0^\sigma\Lambda'(t)E(t,\sigma)\,dt=(e^\sigma-1)\Lambda'(\sigma)$, since both sides solve $V'=\Lambda'-aV$ with $V(0)=0$.

The step $\alpha\,d\tau=a\,d\sigma$ converts the path-weight $\alpha=D/(x^2|\Delta|)$ of (1.1) to $\sigma$. So $E$ is the exponential weight of the linearized equation, and it is the same function of $(\sigma,\sigma')$ for every $d_0$.

## 3. The anchored kernel

**Lemma 2 (anchored first variation).** Fix an anchored prior with $d_0>0$. Put $\hat f(y)=f_z(1-y)$ and $Q(y)=\int_y^2E(\sigma(y),\sigma(z))\hat f(z)\,dz$.
- (a) [Sketched: integrating (1.1) along the path; differentiability of the path in the fields is the sketched part]. $\mathcal Uh(p)=\beta\int_{-1}^1k\,F_p\,dw+\beta c_0F_p(1)$, where
$$k=\frac{\lambda\,a\,Q}{D\,d}-b\,\hat f,\qquad c_0=\lim_{y\downarrow0}\Phi_D(\lambda)Q(y)\ (\text{finite: }Q(0)=0,\ \Phi_DE\to\text{finite}).$$
- (b) [Proved]. Tonelli and an integration by parts in the path variable give the cumulative kernel $\mathcal K(w)=\int_{-1}^wk=\int_y^2\hat f(z)\,G(\sigma(y),\sigma(z))\,dz$, where
$$G(\sigma,\sigma')=\Lambda(\sigma')-H(\sigma,\sigma'),\qquad H(\sigma,\sigma')=\Phi_D(\Lambda(\sigma))E(\sigma,\sigma')+\int_\sigma^{\sigma'}\Lambda'(t)E(t,\sigma')dt\ \ (\ge0).$$
- (c) [Proved]. $T:=\int k\,dw+c_0=\int_0^2\hat f(z)\,[\Lambda-V](\sigma(z))\,dz\le R$, since $V\ge0$ and $\Lambda\le R$. Hence $\int|k|+c_0=T+2\int k_-\le R+2\,\mathrm{neg}(k)$.

For comparison, at through-zero priors the corresponding total is $\int(Rf_z+\Phi_D\partial_wK)=R$ (`H1.md` Lemma 3.2).

**Lemma 3 (the $m_0$-derivative of $\mathcal K$) [Proved].** $\partial_\sigma G=-\lambda aE/D$ and $\partial_{\sigma'}G=a(\sigma')H$. Since $\partial_{d_0}\sigma(y)-\partial_{d_0}\sigma(z)=(z-y)/(d_yd_z)$,
$$\partial_{m_0}\mathcal K(y)=\int_y^2\hat f(z)\Big[\partial_{d_0}\sigma(y)\,J(\sigma_y,\sigma_z)-a(\sigma_z)H(\sigma_y,\sigma_z)\frac{z-y}{d_yd_z}\Big]dz,$$
with $J=a(\sigma')H-\lambda(\sigma)a(\sigma)E/D=E\,[(a(\sigma')-a(\sigma))\Phi_D(\sigma)+\Lambda'(\sigma)/x(\sigma)^2]+a(\sigma')\int_\sigma^{\sigma'}\Lambda'E$. This uses $\lambda a/D=a\Phi_D-\Lambda'/x^2$. $J$ vanishes in the stationary regime, because $D\Phi_D(R)=R$. Substituting $u=\sigma_z-\sigma_y$ in the second term, and $|\partial_{d_0}\sigma|\,dy=(e^\sigma-1)\,d\sigma$, $dz=d_z\,d\sigma'$ in the first, gives
$$N_2:=\int|\partial_{m_0}\mathcal K|\,dw\le B^*+t_1,\qquad B^*=\sup_{\sigma'>0}a(\sigma')\!\int_0^{\sigma'}\!H(\sigma'-u,\sigma')(1-e^{-u})\,du,$$
$$t_1\le\int_0^\infty(e^\sigma-1)\!\int_\sigma^\infty\hat f(z(\sigma'))\,d_{z}\,\big[E\,A_1(\sigma)+a(\sigma)\!\int_\sigma^{\sigma'}\!\Lambda'E\big]d\sigma'd\sigma,\qquad A_1=\Phi_D(a-(\gamma-1))+\Lambda'/x^2 .$$
$B^*$ does not depend on $d_0$. In the stationary regime ($a=\gamma-1$, $H=\Phi_D(R)e^{-(\gamma-1)u}$) it equals $\Phi_D(R)/\gamma$. That is the anchored analogue of $\int|\partial_{m_0}K|=1/\gamma$ in `H1.md` Lemma 3.3(b), which carries a factor $\Phi_D$.

**Lemma 4 (slope bound at anchored priors) [Proved, given Lemma 2(a) and the sketched differentiation under the integral].** Use $|\partial_pF_p|\le\rho\|h'\|_\infty$ and $|\partial_wF_p|\le s\rho\|h'\|_\infty$ (`RESULT.md` Lemma 2(c), as in `H1.md` Thm 3.4). Use also $|F_p(1)|=|h(\rho(p+\bar e))|\le\rho(p+\bar e)\|h'\|_\infty$, with $\bar e=0.8$ the top of the support of $e$ and $h$ odd. The identity $\int\partial_{m_0}k\,F+\partial_{m_0}c_0\,F(1)=F(1)\,\partial_{m_0}T-\int\partial_{m_0}\mathcal K\,F_w$ then gives
$$|(\mathcal Uh)'(p)|\le\beta\rho\|h'\|_\infty\,N_{an}(p),\qquad N_{an}=\big[\textstyle\int|k|+c_0\big]+ks\,N_2+(1+d_0+ks)\,|\partial_{m_0}T| .$$

**Lemma 5 [Proved].** $\partial_{m_0}T=-\int_0^\infty(e^\sigma-1)\,a\,V\,\hat f\,d\sigma=-\int_0^\infty(e^\sigma-1)^2\,a\,\Lambda'\,\hat f\big(d_0(e^\sigma-1)\big)\,d\sigma\le0$. This is Lemma 2(c), $\partial_{d_0}\sigma(z)=-(e^{\sigma}-1)/d_z$ and Lemma 1(c).

## 4. The through-zero and constrained blocks with exact kernels

**Lemma 6 (through-zero, combined kernel) [Proved from `H1.md` Lemmas 3.1–3.3].** For $|m_0|<1$, $(\mathcal Uh)'=\beta\int\partial_pF\,[Rf_z+\Phi_D\partial_wK]\,dw-\beta k\Phi_D\int\partial_wF\,\partial_{m_0}K\,dw$. On $w>m_0$, $Rf_z+\Phi_D\partial_wK=\mathsf A-\mathsf B$ with $\mathsf A=\Phi_D(\gamma-1)v^{\gamma-2}J\ge0$ and $\mathsf B=(\Phi_D-R)f_z$, mirrored on $w<m_0$. Since $\int\mathsf A=\Phi_D$ and $\int\mathsf B=c_R=\Phi_D-R$,
$$N_{tz}=\beta\rho\Big[\Phi_D+c_R-2\inf_{m_0}\!\int\min(\mathsf A,\mathsf B)+\frac{\Phi_Dks}\gamma\Big].$$
This replaces `H1.md`'s $\beta\rho[R+\Phi_D(\frac{1+2f_z(0)}{\gamma-2}+\frac{ks}\gamma)]$, which separates $Rf_z$ and $\Phi_D\partial_wK$ by the triangle inequality. Numerically $\min(\mathsf A,\mathsf B)=\mathsf B$ almost everywhere, so $\int|\mathsf A-\mathsf B|=R$ [Numerical, `b2_check`].

**Lemma 7 (constrained block, exact kernel) [Proved].** $(\mathcal A h)'(p)=\rho\int h'(t)f_{\rho e}(t-\rho p)\,dt$ and $(\mathcal A^2h)'(p)=\rho^2\int h'(t)f_{\rho^2e+\rho e'}(t-\rho^2p)\,dt$, with no clipping since $\rho(\bar P+\bar e)=\bar P$. Hence
$$N_c=\sup_p\int\big|(1+\beta+\sigma\kappa)\rho f_{\rho e}(u)-\beta\rho^2f_{\rho^2e+\rho e'}(u+\tfrac p4)\big|du=(1+\beta+\sigma\kappa)\rho+\beta\rho^2-2\inf_p\int\min(\cdot,\cdot).$$
Both densities are symmetric and unimodal (sums of uniforms). So lower bounds on cells are endpoint values, evaluated by inclusion–exclusion with an explicit error bound.

**Assembly.** $|(\mathcal Dh)'(p)|\le\|h'\|_\infty\,[qN_c+(1-q)N_u(p)]$, where $N_u=N_{tz}$ for $|p|<p_s$ and $N_u=\beta\rho N_{an}(p)$ for $|p|>p_s$. With Lemma 8 (continuity at $p_s$, [Sketched]), $\mathcal Dh$ is Lipschitz with
$$\|\mathcal D\|_X\le\theta_L:=qN_c+(1-q)\max\{N_{tz},\ \beta\rho\sup_pN_{an}(p)\}.$$

## 5. Results

**Theorem 1 [Certified, given the sketched Lemmas 2(a), 8 and differentiation under the integral].**

| | $f=0.4$ | $f=0.95$ |
|---|---|---|
| $N_c$ (exact kernel; crude $L_c=1.2925$) | 0.959938 | 0.959938 |
| $N_{tz}$ (Lemma 6; `H1.md` form gives) | 0.521884 (0.633444) | 0.585516 (0.597769) |
| $B^*$ (stationary value $\Phi_D/\gamma$) | 0.0530775 (0.0511205) | 0.00641752 (0.00616660) |
| $\max_{d_0}\mathrm{neg}(k)$, $\max t_1$, $\max|\partial T|$ | $8.6\times10^{-7}$, $2.39\times10^{-4}$, $7.33\times10^{-4}$ | $7.5\times10^{-9}$, $7.42\times10^{-4}$, $1.09\times10^{-3}$ |
| $\beta\rho\sup_pN_{an}$ (attained at $p=\bar P$) | 0.524814 | 0.633668 |
| $\theta_L\ge\|\mathcal D(\Pi_L)\|_X$ | **0.596490** | **0.704318** |
| $\|(I-\mathcal D(\Pi_L))^{-1}\|_X\le1/(1-\theta_L)$ | **2.47826** | **3.38201** |
| numerical $\|\mathcal D\|_X$ / $\|(I-\mathcal D)^{-1}\|_X$ at $\Pi_L$ (`b2_num`) | 0.58531 / 2.3117 | 0.63640 / 2.7122 |

Since $\theta_L<1$, the Neumann series gives invertibility on $X$. If $\mathcal D$ maps odd $C^1$ functions to $C^1$ (Lemma 8), the same bound holds on the closed subspace $X^1$.

**How the certificate works.**
- *Profile.* A table $l_0=\frac12<l_1<\dots<l_N$ ($N=5194$, $\sigma$ up to $4.5\cdot19.7/\gamma$) carries interval enclosures of $\sigma(l_k)$ in closed form. On the cell $[\sigma(l_k),\sigma(l_{k+1})]$, $\Lambda$ runs over exactly $[l_k,l_{k+1}]$, so the monotone functions of Lemma 1(b) are bounded by endpoint values, and $\int_{\rm cell}\Lambda'=l_{k+1}-l_k$.
- *$E$ and $H$.* $E$ is bounded between cells by prefix sums of $\inf a\times$width, and $H$ by sums of cell integrals of $\Lambda'$.
- *Tails.* The first cell ($\sigma\le10^{-12}$) uses the bounds of Lemma 1(b). The region $\sigma\ge\sigma_N$ uses $R-\Lambda(\sigma)\le(R-l_N)e^{-\kappa_1(\sigma-\sigma_N)}$ with $\kappa_1=2(l_N-r_2)/(2R-1)>\gamma-1$. The tail of $B^*$ is exact up to the constant $M_N=\Phi_D(l_N)+c'$.
- *Priors.* The $d_0$-dependent quantities ($t_1$, $\mathrm{neg}(k)$, $|\partial T|$) are computed on 1000 cells covering $d_0\in[0,k\bar P-1]$, including $d_0\downarrow0$ uniformly, since everything is written in $\sigma$. They use $\hat f(z)$ bounded on $z=d_0(e^\sigma-1)$ cells by unimodality. For the negative mass, the stationary region $\sigma\ge\sigma_M$ is handled in $y$ with $Q\ge\int_y^2(y/z)^{a_M}\hat f$.
- *Sums.* All sums are of nonnegative floats, with Higham's $\gamma_n$ bound. The calls to `exp`/`log`/`log1p` are widened by a relative $4\times10^{-15}$, and every other operation is rounded outward by one ulp.

## 6. Comparison with the numerics

- **Whole operator [Numerical].** `b2_num.py` takes finite differences of the discretized continuous-model map on 40 half-grid nodes. At $f=0.4$ it gives $\|\mathcal D\|_X=0.58532$ ($\hat\Pi$) and $0.58531$ ($\Pi_L$), both largest at $p=0.79$ (anchored), and $\|(I-\mathcal D)^{-1}\|_X=2.3086$ and $2.3117$. The certified $\theta_L=0.5965$ is $0.011$ above the true norm; $K_L=2.478$ is 7% above the true inverse norm. At $f=0.95$: $0.6363$ and $0.6364$; $2.7162$ and $2.7122$; certified $0.7043$ and $3.382$.
- **Components [Numerical, `b2_check.py`].**

| quantity | $f=0.4$ | $f=0.95$ |
|---|---|---|
| float $N_2$ | $0.05109$–$0.05112$ | $0.00580$–$0.00617$ |
| float $T$ | $\le R$ throughout ($0.94293$ at $d_0=1.138$) | |
| float $\mathrm{neg}(k)$ | $\le3.5\times10^{-9}$ | |
| float $\vert\partial T\vert$ | $\le7.186\times10^{-4}$ | $\le1.064\times10^{-3}$ |
| float through-zero $\int\vert Rf+\Phi_D\partial_wK\vert$ | $0.943105=R$ | $0.993756=R$ |
| float $N_c(p)$ | $0.799$ ($p=0$) to $0.95919$ ($p=\bar P$) | |

  Each float value is at or below its certified bound.
- **Where the remaining slack is.** About 0.004 of the gap between $\theta_L$ and the true norm is discretization ($B^*$ is 4% above $\Phi_D/\gamma$; the through-zero $\int\min$ is 1.5% below $c_R$). The rest is the triangle inequality between the constrained and uninformed blocks. At $f=0.95$ the anchored terms $ks\,N_2$ and $(1+d_0+ks)|\partial T|$ are large because $k=38$, and the crude bound $|F(1)|\le\rho(p+\bar e)\|h'\|$ costs about $0.03$ in $\beta\rho N_{an}$.

## 7. Transfer to the spline base point $\hat\Pi$

**Corollary 2 [Proved; the hypothesis is item 3].** Let $K_L=1/(1-\theta_L)$ and $\varepsilon_D=\|\mathcal D(\hat\Pi)-\mathcal D(\Pi_L)\|_X$. If $K_L\varepsilon_D<1$, then
$$\|(I-\mathcal D(\hat\Pi))^{-1}\|_X\le\frac{K_L}{1-K_L\varepsilon_D}.$$
Proof: $I-\mathcal D(\hat\Pi)=(I-\mathcal D(\Pi_L))\,[I-(I-\mathcal D(\Pi_L))^{-1}(\mathcal D(\hat\Pi)-\mathcal D(\Pi_L))]$, then a Neumann series.

If item 3 supplies $\|\mathcal D(\Pi_1)-\mathcal D(\Pi_2)\|_X\le L_{\mathcal D}\|\Pi_1-\Pi_2\|_Y$ on a ball around $\Pi_L$, then $\varepsilon_D\le L_{\mathcal D}\|\hat\Pi-\Pi_L\|_Y$. Here $Y$ is the item-4 norm, e.g. $\|h'\|_\infty+\mu\|h''\|_\infty$. From the exact spline (`b1_core.py`, interval ranges [Certified in `BOUND1.md`]): $\|\hat\Pi'-\hat\psi\|_\infty\le1.2808\times10^{-6}$ and $\|\hat\Pi''\|_\infty\le2.73\times10^{-5}$ at $f=0.4$; $1.0883\times10^{-4}$ and $8.82\times10^{-4}$ at $f=0.95$. So even a crude $L_{\mathcal D}\le10^4$ gives $\|(I-\mathcal D(\hat\Pi))^{-1}\|_X\le2.56$ at $f=0.4$; at $f=0.95$, $L_{\mathcal D}\le100$ gives $\le3.52$. Numerically $\varepsilon_D\le2.2\times10^{-3}$ ($f=0.4$) and $7.5\times10^{-4}$ ($f=0.95$), which is the finite-difference noise level of `b2_num`. In a radii-polynomial version of Newton–Kantorovich one takes $A=(I-\mathcal D(\Pi_L))^{-1}$ as the approximate inverse. Then $\|A\|\le K_L$ and the $Z$-bound is $K_L(\varepsilon_D+L_{\mathcal D}r)$, so the same two numbers enter.

The perturbation is not trivial at $\hat\Pi$. $\Dl$ is no longer constant ($\partial_p\Dl\sim\mathrm{osc}(\Pi')/(\text{edge}-|m|)$ near the type edges, `CERT.md` §2.2), $m_0(p)$ is not linear, and the switch prior moves. This is why $L_{\mathcal D}$ has to be estimated in the item-4 norm and not in $X$.

## 8. Transfer to $W^{2,\infty}$ or $C^{1,\alpha}$ (item 4)

**Lemma 9 [Proved, abstract].** Let $Y$ be odd $W^{2,\infty}$ functions with $\|h\|_Y=\|h'\|_\infty+\mu\|h''\|_\infty$. Suppose $\mathcal D$ maps $Y$ to $Y$ with $\|(\mathcal Dh)''\|_\infty\le\theta_2\|h''\|_\infty+C_{21}\|h'\|_\infty$ and $\theta_2<1$. Then, with $K_X=1/(1-\theta_L)$,
$$\|(I-\mathcal D)^{-1}\|_Y\le\max\Big\{K_X\Big(1+\frac{\mu C_{21}}{1-\theta_2}\Big),\ \frac1{1-\theta_2}\Big\}.$$
Proof: solve $(I-\mathcal D)h=g$, bound $\|h'\|\le K_X\|g'\|$, then $\|h''\|\le(\|g''\|+C_{21}K_X\|g'\|)/(1-\theta_2)$. The same holds with $\|h''\|_\infty$ replaced by the Hölder seminorm $[h']_\alpha$.

**What enters $\theta_2$ and $C_{21}$ [not computed].**
- *The pure $h''$ part.* The constrained block gives $q[(1+\beta+\sigma\kappa)\rho^2+\beta\rho^4]$. The uninformed block gives $\beta\rho^2(\int|k|+c_0)$ at anchored priors and $\beta\rho^2\int|Rf+\Phi_D\partial_wK|$ at through-zero priors. The point mass contributes $\beta c_0\rho^2|h''(\rho(p+\bar e))|$ ($c_0$ is small away from $p_s$ and vanishes as $d_0\downarrow0$; not yet enclosed). So $\theta_2\approx\rho\,\theta_L\approx0.3$ [Conjecture].
- *$C_{21}$.* It needs $\partial^2_{m_0}\mathcal K$ and $\partial^2_{m_0}T$, the $p$-derivative of $\partial_wF_p$ (one more derivative of the conditional law, `RESULT.md` Lemma 2), and the behaviour of $(\mathcal Dh)'$ across $p_s$. A jump of $(\mathcal Dh)''$ at $p_s$ is allowed in $W^{2,\infty}$, but its size must be bounded.

## 9. Lemmas that are only sketched

- **(S1) Lemma 2(a).** Anchored paths are Gateaux differentiable in the fields $(\Delta,\Dl)$, and the first variation solves (1.1) with the anchor condition $\delta\lambda=0$ at $w=1$. The kernel form then follows by Duhamel, Tonelli and the integration by parts of Lemma 2(b), all of which are proved. Equality $\mathcal D=D_\Pi S$ additionally needs (H1) (`CERT.md` §2), which is not proved.
- **(S2) Differentiation under the integral in $p$ (Lemma 4).** The integrands $\partial_{m_0}k$, $\partial_{m_0}\mathcal K$ and $\partial_{m_0}c_0$ are dominated uniformly on compact sets of $d_0>0$. Lemma 3 gives an integrable majorant.
- **(S3) Lemma 8, the switch prior.** As $d_0\downarrow0$, $\Lambda(\ln\frac{d_0+y}{d_0})\to R$ for every $y>0$, $c_0\to0$, $\partial_{m_0}T\to0$ (certified $\le3\times10^{-13}$ on the first cell) and $k\to Rf_z+\Phi_D\partial_wK(1,\cdot)$ in $L^1$. So $\mathcal Uh$ is continuous at $p_s$ and Lipschitz across it with the larger of the two one-sided constants. Numerically $T(d_0=10^{-3})=R$ to 8 digits.
- **(S4) Floating point.** numpy's `exp`, `log`, `log1p` and `expm1` are assumed accurate to a few ulp. We widen by $4\times10^{-15}$ relative (about 18 ulp). All arithmetic and summations are rounded outward rigorously; the summations use explicit $\gamma_n$ bounds.

## 10. What remains for items 3–4

1. **Item 3.** We need $L_{\mathcal D}$, or directly $\varepsilon_D=\|\mathcal D(\hat\Pi)-\mathcal D(\Pi_L)\|_X$, together with the Lipschitz constant of $\mathcal D$ on a ball. The machinery here (closed-form profile, cumulative kernels in $\sigma$, cell enclosures) applies to a non-constant $\Dl$ through the variational equation of the profile in the fields. The new terms are $\partial_p\Dl$ (edge singularity) and the moving switch prior. `BOUND1.md`'s box fields and its switch-layer splitting can be reused.
2. **Item 4.** We need $\theta_2$ and $C_{21}$ of Lemma 9 (second $m_0$-derivatives of the kernels of Lemmas 3–6), plus a defect bound for $\hat\Pi$ in $Y$. `BOUND1.md` gives only the $X$ and sup-norm defects ($\|(S(\hat\Pi)-\hat\Pi)'\|_\infty\le4.07\times10^{-7}$ at $f=0.4$).
3. **Assembly [indicative].** With the $X$-norm numbers alone, $K_L\eta\le2.48\times4.07\times10^{-7}\approx1.0\times10^{-6}$ at $f=0.4$, against $r_{NL}=0.0096$ (`H1.md`; computed at $q_M$, indicative only). So the Newton–Kantorovich radius would be small, provided items 3–4 give moderate constants.

## 11. Suggested LaTeX (supplement, after the H1 slope bound)

```latex
\begin{lemma}[Anchored first variation]\label{lem:anchored-var}
Let $\Pi_L=\hat\psi p$ and let $p$ be an anchored prior, $m_0=kp>1$, $d_0=m_0-1$.
Write $\sigma=\ln\frac{m_0-w}{d_0}$, let $\Lambda$ solve $\Lambda'=\Phi(\Lambda,D)/(1-D)$,
$\Lambda(0)=\frac a{1+a}$, and put $a(\sigma)=\frac{D}{(1-D)(2\Lambda-1)^2}$,
$E(\sigma,\sigma')=e^{-\int_\sigma^{\sigma'}a}$. Then
$\mathcal U h(p)=\beta\int k\,F_p\,dw+\beta c_0F_p(1)$, where
$k=\frac{\lambda aQ}{Dd}-\frac{1-\lambda}{2\lambda-1}\hat f$ and
$Q(y)=\int_y^2E(\sigma_y,\sigma_z)\hat f(z)\,dz$. Moreover
$\int k+c_0=\int\hat f\,[\Lambda-(e^\sigma-1)\Lambda']\le R$ and
$\partial_{m_0}\!\int k+c_0=-\int_0^\infty(e^\sigma-1)^2a\Lambda'\hat f\,d\sigma\le0$.
\end{lemma}

\begin{theorem}[Invertibility of $I-\mathcal D$ at calibration $B$]\label{thm:H2-anch}
At $(s,\rho,a)=(0.8,0.5,1)$, $n=5$, $f=0.4$ and $q=q_N$, the variational operator
$\mathcal D(\Pi_L)$ satisfies $\|(\mathcal D h)'\|_\infty\le\theta\|h'\|_\infty$ with
$\theta\le0.5965$, hence $\|(I-\mathcal D(\Pi_L))^{-1}\|\le2.479$ in the slope norm
(computer-assisted; $3.383$ at $f=0.95$). If $\|\mathcal D(\hat\Pi)-\mathcal D(\Pi_L)\|\le\varepsilon$
with $2.479\,\varepsilon<1$, then $\|(I-\mathcal D(\hat\Pi))^{-1}\|\le2.479/(1-2.479\,\varepsilon)$.
\end{theorem}
```

## 12. Reproduction

```
cd gap-eq/code
timeout 1800 python3 b2_cert.py 0.4     # certificate, ~30 s, writes b2_cert_0.4.out (+ _rows.npy)
timeout 1800 python3 b2_cert.py 0.95    # ~33 s
timeout 1800 python3 b2_check.py 0.4    # float cross-checks, ~10 s, writes b2_check_0.4.out
timeout 1800 python3 b2_check.py 0.95
timeout 1800 python3 b2_num.py 0.4      # float finite-difference operator, ~2 min, writes b2_num_0.4.out
timeout 1800 python3 b2_num.py 0.95
```
