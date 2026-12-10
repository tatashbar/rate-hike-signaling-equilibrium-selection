# Closing S4 and S5: the $f=0.4$ existence theorem without the floating-point and sliver hypotheses

## Summary

1. **S4 [Proved + Certified].** We removed every reliance on numpy/libm accuracy. `code/l4_rig.py` encloses $\exp$, $\log$, $\log1p$ and $\operatorname{expm1}$ using only IEEE-754 $+,-,\times,\div$ with outward `nextafter`, exact `frexp`/`ldexp` and exact rational constants. The series carry explicit remainders (Lemma R).
2. The rigorous copies `l4_b1_core`, `l4_b2_core`, `l4_b3_core` and the reruns `l4_b1_run`, `l4_b2_cert`, `l4_b3_anch`, `l4_b3_nk2`, `l4_b4_anch`, `l4_b4_x2` reproduce every certified constant. Examples: $\theta_L\le0.59649022$, $L_{\rm anch}\le5424.73$, $\eta\le4.0719\times10^{-7}$, and all five engine envelopes to 8 digits.
3. While making the copies we found and fixed a one-ulp wrong-direction rounding of $c_\pm$ in the envelope arguments of `b3_core`. Its old EPS_F margin had covered it.
4. `l4_b4_x2_0.4.out`: **PASS**. We get $\theta_{\mathcal B}\le0.6827305$; contraction $r_{\min}=1.28377\times10^{-6}\le r=2.72008\times10^{-6}$; invariance $1.44213\times10^{-3}<M=2\times10^{-3}$; $M_{\min}\le1.17306\times10^{-3}$.
5. **S5 [Proved + Certified].** Lemma L is an analytic layer lemma on $[0,Y]$, $Y=10^{-6}$, uniform in $A_0\in(0,10^{-12}]$. Proposition S is the anchored engine run with lower anchor value $A_{0a}=0$ on $[Y,2]$. Together they bound every engine quantity on the whole sliver (`code/l5_sliver.py`).
6. Sliver bounds: $\mathrm{TV1}(2a,b)\le859.98$, $\mathrm{TV2}(1,b/2a)\le4970.52$, $\mathrm{TV1}(a,b)\le457.02$, $\mathrm{TV1}(\varepsilon_g,bM)\le0.11015$. The budget was $1487.21/8595.8/790.35/0.19066$. They match the certified $A_0\ge10^{-12}$ values, so the slack $K=1.729$ is not used at all ($K=1$ suffices).
7. On the layer, atoms and integrals contribute at most $1.0\times10^{-6}$ (TV2, seg envelope, relative size $8\times10^{-13}$), and less than $10^{-16}$ to TV0 and TV1. The engine part converges. A float bug check of the pointwise claims of Lemma L on explicit paths (`l5_check.out`) is consistent; the worst ratios are $1.052\ge1$, $0.468\le1$ and $0.003\le1$.
8. `l5_b4_x2_0.4.out` (all sups = max of main range and sliver): **PASS**, with the same numbers as item 4. `l5_b3_nk2.out` extends BOUND3's $L_{\rm anch}\le5425$ to the sliver.
9. **Status.** The $f=0.4$ existence theorem (`BOUND4.md` item D) is now **[Certified]**. It rests on the proved lemmas of `LEMMAS.md`, Lemma R, Lemma L and the cited results. The trust base is IEEE-754 binary64 arithmetic and square root, mpmath interval $+,-,\times,\div,\sqrt{\ }$, and Python's exact `Fraction`.
10. Not part of this claim, and unchanged: (H1) proper (for RESULT Thm 7), $C_{21}$ at through-zero priors, the BOUND3 hypothesis (TZ) (needed only for the NK route, not for the X2 bootstrap), and $f=0.95$.

## 1. Final status of the $f=0.4$ existence theorem

**Theorem (BOUND4 item D, $f=0.4$, calibration $B=(0.8,0.5,1)$, $n=5$) [Certified].** The map $S$ has a unique fixed point $\Pi^*$ in
$$\mathcal B=\{P\text{ odd}:\|P-\hat\Pi\|_X\le2.72008\times10^{-6},\ \|P''\|_\infty\le2\times10^{-3}\}.$$
It satisfies $\|\Pi^*-\hat\Pi\|_X\le1.28377\times10^{-6}$ and $\|\Pi^{*\prime\prime}\|_\infty\le1.17306\times10^{-3}$ (scaled units). Hence there is an exact stationary MPBE with D1 stage play.

The proof uses the following, with every remaining condition listed:

| ingredient | status | where |
|---|---|---|
| Lemmas W, PC, TZ1–TZ2, ST, U, SC0/SC1, REF, AN, MV, envelopes S6, kernel form S1, symmetry S7 | [Proved] | `LEMMAS.md` |
| Cited results: RESULT Lemma 2(c), BOUND2 closed forms and Lemma 1(b), BOUND1 Lemma 6.2 | [Proved] (published or earlier) | `RESULT.md`, `BOUND1.md`, `BOUND2.md` |
| S4: elementary functions | **[Proved]** Lemma R; chain rerun [Certified] | §2; `code/l4_*` |
| S5: anchored sliver $0<A_0\le10^{-12}$ | **[Proved]** Lemma L, Prop. S; numbers [Certified] | §3; `code/l5_*` |
| Trust base | IEEE-754 binary64 $+,-,\times,\div,\sqrt{\ }$ (round to nearest, `nextafter`); mpmath `iv` $+,-,\times,\div,\sqrt{\ }$ and `mp.sqrt`; `fractions.Fraction` | — |
| $q=q_N(0.4)=72121410/437827309$, $\hat\psi=29937281/870009490$, the spline $\hat\Pi$ | exact rationals by definition (the floats that chose them play no role) | `BOUND1.md` |

The following are **not** conditions of this theorem: the BOUND3 hypothesis (TZ), which only the NK route `b3_nk2` needs; (H1) proper; $C_{21}$ at through-zero priors (it enters only the optional $X_2$ inverse bound, not existence); and $f=0.95$. All four are **[Still open]** as before.

Remaining floating-point calls that are not enclosed only place grid nodes:
- `np.expm1` for the $y$-grid, `math.log1p` for its extent and `math.log10` for its size (`l4_b3_core`, `l5_sliver`);
- `np.log1p`/`np.log` in `Calib.s_float` for bisection targets (`l4_b2_core`);
- `geomspace` and the `vk` grid in `l4_b2_cert`;
- `gapmodel` floats, which only select the rational $q$.

Every bound is computed at the nodes that result, so they need no accuracy.

## 2. S4: rigorous elementary functions

**Method chosen.** Option (ii) of `LEMMAS.md` §8, in its strongest form. We did not use a library at all: no libm, no mpmath transcendental. `code/l4_rig.py` builds our own enclosures in float64 interval arithmetic. The mpmath comparison in its self-test is only a bug check. The enclosures are vectorized, so run times stay within 1–30 times the originals (table below).

**Lemma R [Proved].** For every float64 $x$ in the stated range, `l4_rig` returns floats $\ell\le f(x)\le h$:
- (exp) $x\in[-700,709]$; below $-700$ it returns $\ell=0$, above $709$ it returns $h=+\infty$.
- (log) $x>0$; at $x=0$ it returns $\ell=h=-\infty$.
- (log1p) $t>-1$.
- (expm1) all $x$.

*Proof.*
1. **Rounding.** A correctly rounded $\circ(a\star b)$ lies within half an ulp of $a\star b$. So $\mathrm{nextafter}(\circ(a\star b),\mp\infty)$ is a lower (upper) bound. Every operation below is followed by the outward step in the direction the bound needs.
2. **Exact steps.** `frexp`/`ldexp` are exact on normal numbers, and all results lie in $[10^{-304},1.3\times10^{308}]$. Constants are floats $c_\pm$ with $c_-\le c\le c_+$, found by exact `Fraction` comparison.
3. **$\ln2$.** We have $\ln2=2\operatorname{atanh}\frac13=2\sum_{k\ge0}3^{-2k-1}/(2k+1)$. Summing $k\le40$ and adding the geometric tail $\frac{3^{-83}}{83}\cdot\frac98$ gives a rational enclosure.
4. **exp.**
   - Choose $k=\mathrm{rint}(x/\ln2)$ with $|k|\le2^{20}$, and split $\ln2=L_A+L_B$, where $L_A$ has 32 significant bits. Then $kL_A$ is exact, and $r=x-kL_A-kL_B$ is enclosed with $|r|\le0.36$ (asserted).
   - $e^r=\sum_{j\le18}r^j/j!+R$, with $|R|\le0.36^{19}e^{0.36}/19!\le4.4\times10^{-26}$, using $e^{0.36}<1.44$.
   - The polynomial has interval coefficients and is evaluated by outward Horner at the two endpoints of the $r$-enclosure; $e^r$ is monotone.
   - Finally $e^x=2^ke^r$ (exact `ldexp`).
5. **log.**
   - Write $x=m2^e$ with $m\in[2^{-1/2},2^{1/2})$; $m-1$ is exact by Sterbenz.
   - $\log m=2\operatorname{atanh}u$ with $u=(m-1)/(m+1)$ enclosed and $|u|\le0.1716$ (asserted).
   - $2\operatorname{atanh}u=2u\big(\sum_{k\le12}w^k/(2k+1)+\varrho\big)$ with $w=u^2$ and $0\le\varrho\le w_{\max}^{13}/(27(1-w_{\max}))\le4.8\times10^{-22}$.
   - Both $\operatorname{atanh}$ and the positive-coefficient polynomial are monotone, so endpoint evaluation encloses. Then add $e\ln2$.
6. **log1p.**
   - For $t\in[-\frac14,\frac38]$: $\log(1+t)=2\operatorname{atanh}(t/(2+t))$ with $|t/(2+t)|\le0.158$.
   - Otherwise: $\log$ of the enclosure $[\downarrow(1+t),\uparrow(1+t)]$.
7. **expm1.**
   - For $|x|\le0.36$: $e^x-1=x\big(\sum_{j\le17}x^j/(j+1)!+\varrho\big)$ with $|\varrho|\le0.36^{18}e^{0.36}/19!$.
   - Otherwise: $\exp$ minus one, rounded outward. $\square$

*Bug check* (`l4_rig.out`): $2\times10^5$ log-uniform samples plus edge points, against 50-digit mpmath, gave 0 violations. The widths are at most 8 ulp for exp outside the clipped range, 20 for log, 26 for log1p and 34 for expm1.

**What changed in the engine copies** (each a new `l4_` file; the originals are untouched):
- `l4_b2_core`:
  - `iexp`, `ilog`, `ilog1p`, `iexpm1` (hence `ipow`) map interval ends through Lemma R, with no `EPS_F`;
  - $t^4$ in `fhat_float` is $(t\cdot t)(t\cdot t)$;
  - $2^{-53}$ comes from `ldexp`.
- `l4_b3_core`:
  - `expu` and the envelope arguments $\sigma_{lo},\sigma_{hi}$ use Lemma R;
  - squares are explicit products.
  - **Rounding fix.** $\sigma_{lo}=\ln(1+c_+y/A_{0b})$ must be a lower bound, so it needs $c_+$ rounded *down*. $\sigma_{hi}=\ln(1+c_-y/A_{0a})$ needs $c_-$ rounded *up*. `b3_core` used the opposite one-ulp roundings, which its `EPS_F` widening absorbed. `l4_b3_core` uses the correct directions and directs each product and quotient.
- `l4_b1_core`: the sparse-table index $\lfloor\log_2n\rfloor$ is now exact (`frexp` exponent $-1$).
- `l4_b2_cert`. Every exp/log/expm1/log1p/`logaddexp`/pow that enters a bound was replaced:
  - $1-e^{-v}$ upper bound via $-\mathrm{expm1}_{lo}(-v)$;
  - $x^{3/2}=x\sqrt x$ with directed rounding;
  - integer powers by repeated products;
  - the $Q_0$ recursion ratios use directed $\exp\circ\log$, with exponent $a_M-1$ handled one-sidedly;
  - `tz_exact` carries $g=\gamma-2\in[g_{lo},g_{hi}]$ as an interval, factor by factor. The suffix log-sum-exp is replaced by a rigorous lower bound: shift by the max, enclose $\exp$, use an outward suffix sum, then enclose $\log$. The old "$|g-g_{lo}|\le10^{-11}$ absorbed in the margin" step is gone.
- `l4_b3_nk2` reads $\theta,\eta,p_{\min},p_{\max},\hat\psi$ from the rigorous outputs instead of hard-coding them, and computes $\varepsilon_0=\max(p_{\max}-\hat\psi,\hat\psi-p_{\min})$.

**Rerun (each run under 30 min; 4 cores).**

| script | time | result vs original |
|---|---|---|
| `l4_rig.py` | 5 s | self-test 0 violations |
| `l4_b1_run.py 0.4 160 4000` | 177 s | identical: $\eta\le4.0719\times10^{-7}$, slopes $[0.034409012553,0.0344115723811]$, sup $\le1.8446\times10^{-8}$ |
| `l4_b2_cert.py 0.4` | 945 s | identical: $\theta(\Pi_L)\le0.59649022$, $N_c\le0.95993769$, $\inf\int\min(A,B)\ge0.06324532$; $I_0$ $10^{-10}$ smaller |
| `l4_b3_anch.py 0.4` | 85 s | identical: TV1 $\le459.278$, TV2 $\le354390$, $L_{\rm anch}\le5424.73$ |
| `l4_b3_nk2.py` | <1 s | NK OK; $\varepsilon_0\le1.279915\times10^{-6}$ (derived; was the looser $1.2808\times10^{-6}$), $L_{\max}=63665.8$ |
| `l4_b4_anch.py 0.4` | 436 s | identical sups for std, seg, mix, gt, gp |
| `l4_b4_x2.py 0.4` | 1 s | **PASS**; $r=2.720084\times10^{-6}$, $r_{\min}=1.2837666\times10^{-6}$, $\theta_{\mathcal B}\le0.6827305$, invariance $1.44213\times10^{-3}$ |

Audit: `grep` over the `l4_`/`l5_` chain finds no `np.exp|log|expm1|log1p|log2|logaddexp|power`, no fractional `**`, and no `iv.exp/log` outside the grid-placement calls listed in §1.

## 3. S5: the anchored sliver $0<A_0\le A_{0b}=10^{-12}$

**Setting.** Take $\Pi$ in the $\delta$-ball of BOUND4 (or the $r_b$-ball of BOUND3), so $\Dl\in[D_-,D_+]$ and $A'=1-\Dl\in[c_-,c_+]$. Take an anchored prior with anchor value $A_0\in(0,A_{0b}]$, and directions with $|H_i|\le a$, $|H_i'|\le b$. Fix $Y=10^{-6}$. Define:
- $u(y)=A_0+c_+y$, so $\kappa u\le A\le u$ with $\kappa=c_-/c_+$;
- $U=u(Y)\in[c_+Y,A_{0b}+c_+Y]$;
- $\gamma_1=1/c_+\ge15.686$ and $\gamma_2=D_-/c_+\ge14.686$;
- $x_\pm=2\lambda^*(D_\pm)-1$, $\rho_x=x_+/x_-\le1.0000574$;
- $M=(Ub+a/2)/D_-$.

**Lemma L (layer) [Proved].** On $0<y\le Y$:
- (a) $\hat E_1(y,z)\le(u(y)/u(z))^{\gamma_1}$, and the $\mu$-propagator satisfies $e^{-\int_t^y\Dl/(x^2A)}\le(u(t)/u(y))^{\gamma_2}$.
- (b) $x^2\ge K_xc_+y/u$ with $K_x=\min(8m^*,(2l^*-1)^2)\ge0.746496$, where $l^*=0.932$ and $m^*=\min_{[1/2,l^*]}(R-v)(v-r_2)$ at $D_-$.
- (c) $|\mu|\le\rho_x xM/(\kappa u)$, so $|\mu|/x\le\rho_xM/(\kappa u)$ and $N(Y):=|\mu|xA(Y)\le\rho_xx_+^2M$.
- (d) $A|\mu_{12}|\le2\sqrt y(S_2u^{-3/2}+S_1u^{-1/2})+S_0yu^{-2}$ and $|\mu_{12}|/x\le R_{12}/u^2$, with
  $$S_2=\tfrac{4D_+\rho_x^2M^2+2aD_+\rho_xM+a^2}{\kappa^2\sqrt{K_xc_+}},\quad S_1=\tfrac{2\rho_xMb+2ab}{\kappa\sqrt{K_xc_+}},\quad S_0=\tfrac{2\rho_xMac_+}{\kappa^2},\quad R_{12}=\tfrac{2S_2+2S_1U+S_0c_+^{-1/2}}{\kappa\sqrt{K_xc_+}}.$$
- (e) $J(y):=\int_y^Y|\varepsilon_1|\le J_cu(y)^{-5/4}$ and $J_{12}(y):=\int_y^Y|\varepsilon_{12}|\le J_{12,c}u(y)^{-9/4}$, with $F=4c_+^{-1/4}Y^{1/4}$ and
  $$J_c=\tfrac{(2\rho_xM+a)F}{\kappa^2\sqrt{K_xc_+}}+\Big(\tfrac{bY}{\kappa}+\tfrac a{\kappa^2}\Big)U^{1/4},\quad J_{12,c}=E_5F+\tfrac{2ab}{\kappa^2c_+}U^{5/4}+\tfrac{a^2}{\kappa^3}U^{1/4},$$
  $$E_5=\Big(\tfrac{2R_{12}}\kappa+\tfrac{8\rho_x^2M^2+4a\rho_xM+2a^2}{\kappa^3}\Big)\Big/\sqrt{K_xc_+}.$$
- (f) With $L_0=C_4c_+^{-4}I_X$, $I_X=2\sqrt{UY/(K_xc_+)}$, $C_4=(5/2)^5/24$, $\Psi_1=2\rho_xM/\kappa$, $\Psi_{12}=2R_{12}+4\rho_x^2M^2/\kappa^2$, and $V_1,U_1,W_1$ bounds of $\mathfrak q,|\delta\mathfrak q|,|\delta_{12}\mathfrak q|$ at $Y$:
  $$\mathfrak q\le L_0u^4+(u/U)^{\gamma_1}V_1,$$
  $$|\delta\mathfrak q|\le L_0u^4(J_cu^{-5/4}+\Psi_1u^{-1})+(u/U)^{\gamma_1}(U_1+J_cu^{-5/4}V_1),$$
  $$|\delta_{12}\mathfrak q|\le L_0u^4\big[(J_cu^{-5/4}+\Psi_1u^{-1})^2+J_{12,c}u^{-9/4}+\Psi_{12}u^{-2}\big]+(u/U)^{\gamma_1}\big[W_1+2J_cu^{-5/4}U_1+(J_c^2u^{-5/2}+J_{12,c}u^{-9/4})V_1\big].$$

*Proof.*

(a) We have $\tilde c\ge1$, $x\le1$ (since $\lambda\le\lambda^*(D_+)<1$) and $A\le u$. So $\int_y^z\tilde c/(xA)\ge\int_y^z dt/u=\gamma_1\ln(u(z)/u(y))$. The same argument with $\Dl\ge D_-$ gives the second bound.

(b) Apply S6 with $A_{0a}=A_{0b}=A_0$: $\lambda\ge\Lambda_{D_-}(\sigma)$ with $\sigma=\ln(u/A_0)\ge(u-A_0)/u=c_+y/u$. On the profile, $d(x^2)/d\sigma=8(R-\Lambda)(\Lambda-r_2)$, because $x\Phi=2(1-D)(R-\lambda)(\lambda-r_2)$. So $x^2\ge\min(8m^*\sigma,(2l^*-1)^2)\ge K_x\sigma$, using $\sigma\le1$ in the second step.

(c) By Lemma U, $N=A|\mu|$ obeys $N'\le-\frac{\Dl}{x^2A}(N-Q)$ with $Q=x(Ab+a/2)/D_-$, and $N(0^+)=0$. Hence $N(y)\le\sup_{t\le y}Q(t)\le M\sup_{t\le y}x(t)$. Below the band $[\lambda^*(D_-),\lambda^*(D_+)]$, $\Phi>0$ for every $\Dl\in[D_-,D_+]$, so $x$ is increasing. Once in the band the path stays there. Hence $\sup_{t\le y}x\le\rho_xx(y)$. Divide by $A\ge\kappa u$.

(d) By the normalization identity, $(A\mu_{12})'=-\frac{\Dl}{x^2}\mu_{12}+As_{12}$. So $A|\mu_{12}|(y)\le\int_0^y(u(t)/u(y))^{\gamma_2}|As_{12}|(t)\,dt$. Bound each term of $As_{12}$ (BOUND3 Lemma 3) using:
- $|\Phi_{\lambda\lambda}|\le4D_+/x^3$, $|\Phi_{\lambda D}|\le x^{-2}$, $|\Phi_\lambda|\le D_+/x^2+c_+$, $\Phi_D\le1/x$, $|\Phi|\le1/(2x)$;
- $|\mu_i|$ from (c), and $x\le1$.

The result is $|As_{12}|\le S_2u^{-3/2}t^{-1/2}+S_1u^{-1/2}t^{-1/2}+S_0u^{-2}$, by (b). Since $\gamma_2>2$, $(u(t)/u(y))^{\gamma_2}u(t)^{-p}\le u(y)^{-p}$; integrate $t^{-1/2}$. Finally divide by $Ax\ge\kappa u\sqrt{K_xc_+y/u}$, and use $u\le U$ and $\sqrt y\le(u/c_+)^{1/2}$.

(e) Insert (b)–(d) into $|\varepsilon_1|\le2|\mu|/(x^2A)+a/(xA^2)+b/A+c_+a/A^2$, and into the six terms of $\varepsilon_{12}$. Then use:
- $\int_y^Yu^{-p}t^{-1/2}\le F\,u(y)^{1/4-p}$ for $p\ge\frac14$, since $u(t)^{-p}\le u(t)^{-1/4}u(y)^{1/4-p}$ and $u(t)\ge c_+t$;
- $\int_y^Yc_+u^{-k}\le u(y)^{1-k}/(k-1)$;
- $u^{-1}\le U^{1/4}u^{-5/4}$ and $u^{-1}\le U^{5/4}u^{-9/4}$.

(f) Split each integral at $Y$. For $z>Y$, $L(y,z)=L(y,Y)+L(Y,z)$ and $\hat E_1(y,z)=\hat E_1(y,Y)\hat E_1(Y,z)$. So the far part is $\hat E_1(y,Y)$ times $V_1$, $U_1+|L(y,Y)|V_1$, and $W_1+2|L|U_1+(L^2+|L_{12}|)V_1$ respectively, with $|L|\le J$ and $|L_{12}|\le J_{12}$.

For the near part, $f(z)=C_4z^4\le C_4(u(z)/c_+)^4$ (exact polynomial for $z\le0.4$). With $\gamma_1>4$, $\hat E_1(y,z)f(z)\le C_4c_+^{-4}u(y)^4$, and $\int_y^Y1/x\le I_X$ by (b). Also $|\psi|\le\Psi_1/u$ and $|\psi_{12}|\le\Psi_{12}/u^2$ are decreasing in $z$, and $|L(y,z)|\le J(y)$. $\square$

**Consequences on the layer (atoms and integrals) [Proved].**
- $1/(xA)\le Pu^{-1/2}y^{-1/2}$ with $P=1/(\kappa\sqrt{K_xc_+})$.
- $|\gamma|\le G_{1c}/u$ with $G_{1c}=(4\rho_xM+a)/\kappa$.
- $|\delta\gamma|$-type terms satisfy $G_2\le G_{2c}/u^2$ with $G_{2c}=G_{1c}^2+4R_{12}+(8\rho_x^2M^2+a^2)/\kappa^2$.

Hence every term of $c_0,\delta c_0,\delta^2c_0$ (at $y=0$, $u=A_0\le U$) and of $\int_0^Y|k|,|\delta k|,|\delta^2k|$ is a constant times $U^{j/4}$ (times $2\sqrt Y$, $Y^4/4$ or $Y^3/3$ for the integrals). The reduction uses:
- $(u/U)^{\gamma_1}u^{-p}\le U^{-p}$ for $p\le3<\gamma_1$, and $u^p\le U^p$ for $p\ge0$;
- $f/x\le C_4y^{7/2}u^{1/2}/\sqrt{K_xc_+}$.

The explicit sums are in `l5_sliver.layer_tv`. They are evaluated in mpmath `iv` with $U$ as the interval $[c_+Y,A_{0b}+c_+Y]$ and $U^{1/4}=\sqrt{\sqrt U}$, so no exp/log is used. They also give the engine's initial data $N(Y)$ from (c) and $N_{12}(Y)\le x_+A|\mu_{12}|(Y)$ from (d) at $u\ge c_+Y$.

**Proposition S (sliver engine) [Proved; numbers Certified].** Run `anchored_cell`'s recursions (BOUND3 Prop. 4) on the cells of $[Y,2]$ with the following per-cell enclosures:
- $A\ge c_-y_a$ and $A\le A_{0b}+c_+y_b$;
- $\lambda\ge\Lambda_{D_-}(\ln(1+c_+y_a/A_{0b}))$;
- $\lambda\le\lambda^*(D_+)$.

Start the forward recursions from $N(Y),N_{12}(Y)$ of Lemma L. Every per-cell enclosure then holds for every $A_0\in(0,A_{0b}]$: S6 is monotone in $A_0$, and the band holds. So the engine's suffix values $V_1,U_1,W_1$ at $Y$ and its kernel sums over $[Y,2]$ are uniform in $A_0$. The total is TV = (atoms) + (layer integrals) + (engine sums). The grid is that of $A_0=A_{0b}$ restricted to $y>Y$ (1453 cells), and it needs $x_{lo}>0$ on every cell, which is asserted. $\square$

**Certified numbers** (`l5_sliver_0.4.out`, 2 s):

| envelope (A,B) | TV0 | TV1 | TV2 | main range $A_0\ge10^{-12}$ (`l4_b4_anch`) |
|---|---|---|---|---|
| std $(7.92,3.96)$ | 1.3898536 | 457.02212 | 351589.08 | 1.3904829 / 457.02212 / 351589.08 |
| seg $(15.84,3.96)$ | 1.3898536 | 859.97738 | 1247132.1 | — / 859.97738 / 1247132.1 |
| mix $(1,0.25)$ | 1.3898536 | 54.291501 | 4970.5232 | — / 54.291501 / 4970.5232 |
| gt $(3.96\times10^{-5},0.00792)$ | 1.3898536 | 0.11014852 | 0.0176776 | — / 0.11025212 / 0.0177047 |
| gp $(0.340701,0.00792)$ | 1.3898536 | 17.442409 | 513.54142 | — / 17.442409 / 513.54142 |
| BOUND3 ball $r_b=2\times10^{-5}$, std | 1.3928058 | 459.27762 | 354389.7 | $\le$ 1.39343 / 459.278 / 354390 |

On the layer, the largest contribution is $1.3\times10^{-8}$ (atom) plus $9.8\times10^{-7}$ (integral), for TV2 seg; for TV2 std it is $3.2\times10^{-9}+2.4\times10^{-7}$. $N(Y)\le3.322$ for std. The results are stable in $Y$. For $Y=10^{-9}$ the std values are identical to 8 digits. For $Y=10^{-4}$, TV0 and TV1 are identical and TV2 std moves by $7\times10^{-7}$ relative. At $Y=10^{-2}$ the layer TV2 grows roughly as $Y^3$, as predicted. The sliver values agree with the main-range values to 8 significant digits; the only excess is in the 8th digit of $L_{\rm anch}$ (BOUND3 ball). So the maximum over $(0,A_{0\max}]$ equals the certified main-range sups at the printed precision. `l5_b4_x2_0.4.out` takes the max explicitly and passes with the numbers of §2. `l5_b3_nk2.out` gives $L_{\rm anch}\le5424.728$ over $(0,A_{0\max}]$.

**Bug check [Numerical].** `l5_check.out` integrates $(\lambda,A\mu,A^2\mu_{12})$ in $\tau=\ln(1+cy/A_0)$ for constant $\Dl=D_\pm$, $A_0\in\{10^{-12},10^{-16},10^{-20}\}$ and $H=-a+by$. Worst ratios: $x^2/(K_xc_+y/u)\ge1.052$, $(|\mu|/x)/\text{bound}\le0.468$, $(|\mu_{12}|/x)/\text{bound}\le0.0029$. All are consistent with Lemma L, and (b) is nearly sharp.

## 4. LaTeX (supplement, after Lemma U of `LEMMAS.md` §10)

```latex
\begin{lemma}[Rigorous elementary functions]\label{lem:R}
There are maps $x\mapsto(\ell(x),h(x))$ on binary64 floats, built only from IEEE-754 $+,-,\times,\div$ with one-step
outward rounding, exact scaling by powers of two and rational constants, such that $\ell\le f(x)\le h$ for
$f\in\{\exp,\log,\log(1+\cdot),\exp(\cdot)-1\}$ on their domains. They use Cody--Waite reduction and
$e^r=\sum_{j\le18}r^j/j!+R$, $|R|\le0.36^{19}e^{0.36}/19!$ for $|r|\le0.36$; $\log m=2\operatorname{atanh}\frac{m-1}{m+1}$
for $m\in[2^{-1/2},2^{1/2})$ with remainder $\le w^{13}/(27(1-w))$, $w=0.1716^2$; and $\ln2=2\operatorname{atanh}\frac13$.
\end{lemma}
\begin{proof}
Each correctly rounded operation is within half an ulp, so one outward step gives a bound; the truncation errors are
bounded by the stated Taylor and geometric tails; all polynomial evaluations are monotone in the argument.
\end{proof}

\begin{lemma}[Switch layer, uniform in the anchor value]\label{lem:L}
Let $\Pi\in\mathcal B$, let $p$ be anchored with $A_0=|\Delta_p(\text{edge})|\in(0,10^{-12}]$, $|H_i|\le a$, $|H_i'|\le b$,
$u=A_0+c_+y$, $\kappa=c_-/c_+$, $x_\pm=2\lambda^*(D_\pm)-1$, $\rho_x=x_+/x_-$, $Y=10^{-6}$, $U=u(Y)$, $M=(Ub+a/2)/D_-$.
On $(0,Y]$: (a) $\hat E_1(y,z)\le(u(y)/u(z))^{1/c_+}$; (b) $x^2\ge K_xc_+y/u$ with $K_x=\min(8m^*,(2l^*-1)^2)$;
(c) $|\delta\lambda|\le\rho_x\,x\,M/(\kappa u)$; (d) $|\delta^2\lambda|\le x\,R_{12}/u^2$;
(e) $\int_y^Y|\varepsilon_1|\le J_c\,u^{-5/4}$ and $\int_y^Y|\varepsilon_{12}|\le J_{12,c}\,u^{-9/4}$,
with the constants of Table~\ref{tab:layer}. Consequently the atom and the kernel of $T$, $DT[H]$, $D^2T[H_1,H_2]$
restricted to $[0,Y]$ are bounded, uniformly in $A_0$, by sums of terms $c_j\,U^{j/4}$ and the values of
$\mathfrak q,\delta\mathfrak q,\delta_{12}\mathfrak q$ at $Y$.
\end{lemma}
\begin{proof}
(a) $\tilde c\ge1$, $x\le1$, $A\le u$. (b) Lemma~\ref{lem:env} with $A_{0a}=A_{0b}=A_0$, $\ln(u/A_0)\ge c_+y/u$ and
$d(x^2)/d\sigma=8(R-\Lambda)(\Lambda-r_2)$. (c) Lemma U and monotonicity of $x$ below the band.
(d) $(A\delta^2\lambda)'=-\Dl\,\delta^2\lambda/x^2+As_{12}$, the decay $(u(t)/u(y))^{D_-/c_+}$ and (b), (c).
(e) Termwise integration with $\int_y^Yu^{-p}t^{-1/2}dt\le4c_+^{-1/4}Y^{1/4}u(y)^{1/4-p}$.
The consequences follow from $\hat f(z)=C_4z^4$ $(z\le0.4)$, $\hat E_1\hat f\le C_4c_+^{-4}u(y)^4$, and the splitting of
$\mathfrak q,\delta\mathfrak q,\delta_{12}\mathfrak q$ at $Y$.
\end{proof}

\begin{proposition}[Anchored sliver]\label{prop:sliver}
For every anchored prior with $A_0\in(0,10^{-12}]$ at every $\Pi\in\mathcal B$,
$\mathrm{TV1}(a,b)\le457.03$, $\mathrm{TV1}(2a,b)\le859.98$, $\mathrm{TV2}(1,b/2a)\le4970.53$,
$\mathrm{TV1}(\varepsilon_g,bM)\le0.1102$, $\mathrm{TV1}(|c|+\varepsilon_g,bM)\le17.443$ and $\|T\|_{\TV}\le1.3899$.
\end{proposition}
\begin{proof}
Lemma~\ref{lem:L} on $[0,10^{-6}]$ and Proposition~4 on $[10^{-6},2]$ with lower anchor value $0$, whose per-cell
enclosures hold for all $A_0\in(0,10^{-12}]$; interval arithmetic with Lemma~\ref{lem:R} (\texttt{l5\_sliver.py}).
\end{proof}

\begin{theorem}[Existence at $f=0.4$]\label{thm:exist-f04-final}
At calibration $B$, $n=5$, $f=0.4$, the map $S$ has a unique fixed point in
$\{P:\|P-\hat\Pi\|_X\le2.72008\times10^{-6},\ \|P''\|_\infty\le2\times10^{-3}\}$; it lies within $1.28377\times10^{-6}$ of
$\hat\Pi$ in $\|\cdot\|_X$ and has $\|\Pi^{*\prime\prime}\|_\infty\le1.17306\times10^{-3}$ (scaled units). Hence an exact
stationary MPBE with D1 stage play exists. The proof is complete given Lemmas~\ref{lem:W}--\ref{lem:L}, the cited
results, and computations in IEEE-754 binary64 and interval arithmetic (Lemma~\ref{lem:R}).
\end{theorem}
```

Table `tab:layer` (std envelope, $\delta$-ball):
- $K_x\ge0.746496$, $\rho_x\le1.0000574$, $\kappa\ge0.9995031$;
- $1/c_+\ge15.686$, $D_-/c_+\ge14.686$;
- $M\le4.22964$, $R_{12}\le8178.25$.

The other constants are formulas in these (§3).

## 5. Reproduction (in `code/`; run without `-I`, which drops the script directory from `sys.path`)

```
python3 -B l4_rig.py                    #    5 s  l4_rig.out           [bug check of Lemma R]
python3 -B l4_b1_run.py 0.4 160 4000    #  177 s  l4_b1_run_0.4.out/.json
python3 -B l4_b2_cert.py 0.4            #  945 s  l4_b2_cert_0.4.out (+ _rows.npy)
python3 -B l4_b3_anch.py 0.4            #   85 s  l4_b3_anch_0.4.out
python3 -B l4_b3_nk2.py                 #   <1 s  l4_b3_nk2.out
python3 -B l4_b4_anch.py 0.4            #  436 s  l4_b4_anch_0.4.out/.json
python3 -B l4_b4_x2.py 0.4              #    1 s  l4_b4_x2_0.4.out     PASS  [S4 closed]
python3 -B l5_sliver.py 0.4             #    2 s  l5_sliver_0.4.out/.json   [S5]
python3 -B l5_b3_nk2.py                 #   <1 s  l5_b3_nk2.out
python3 -B l5_b4_x2.py 0.4              #    1 s  l5_b4_x2_0.4.out     PASS  [S4 and S5 closed]
python3 -B l5_check.py                  #    3 s  l5_check.out         [Numerical bug check of Lemma L]
```
`l4_b4_x2` also reads `b4_cw.out`, which is pure interval arithmetic and is reused unchanged.
