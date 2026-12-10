# LEMMAS.md: proofs of the sketched lemmas behind the $f=0.4$ existence result

> Remark. The proof of the through-zero path calculus in this note (Lemma PC-T: approximants started at a fixed point) is replaced by the proof of Lemma lem:PC(b) in the appendix of the companion paper, which works in a frame that moves with the zero and assumes that the field is jointly C^2 near the zero. The three-derivative version, Lemma PC-T3 of C21.md, repeats the replaced argument and is NOT proved; the label [Proved] on it, and on the statements that use it at through-zero priors (the Lipschitz form of (1.1), Lemma TZ3 as far as its a priori growth is taken from PC-T3, Lemma DIFF and the K_3 invariance in H1PROPER.md), should read [Proved given PC-T3]. Where a status in this note differs from the companion, the companion holds.

Status labels are those of `BOUND3.md`/`BOUND4.md`: **[Proved]**, **[Certified]** (outward-rounded `mpmath.iv`, given the lemmas it rests on), **[Numerical]**, **[Still sketched]**, **[False, corrected]**. Units are the scaled units of `BOUND2.md`: $z\in[-1,1]$, $e$ a sum of four $U[-0.2,0.2]$ (so $e\in[-0.8,0.8]$), $\nu\sim U[-0.2,0.2]$, $z=e+\nu$, $\bar P=0.8$, $s=0.8$, $\rho=0.5$, $\beta=0.99$, $\kappa=0.1$, $\sigma=1$, $a=(\beta/\kappa)\bar P=7.92$, $b=(\beta/\kappa)s\rho=3.96$. Calibration $B=(0.8,0.5,1)$, $n=5$, $f=0.4$, $q=q_N$. Paper units are twice the scaled ones. All numbers quoted from `b4_x2_0.4.out`, `b4_cw.out`, `b4_anch_0.4.out` and `b2_cert_0.4.out` are already outward rounded there. The scripts of this note are `l_tz.py`, `l_libm.py` and `l_slack.py` (the last two are not in the archive).

## Summary

1. **S1\* [Proved, in the form used].** The bootstrap of `BOUND4.md` §1 uses S1\* only through the mean-value inequality $\operatorname{Lip}(S(P_1)-S(P_0))\le\theta_{\mathcal B}\|P_1-P_0\|_X$ on $\mathcal B$. We prove that inequality (Theorem MV, §7) by a value route, which needs only first variations in $t$ and second variations in $p$, together with C^∞ approximation inside $\mathcal B$. The literal pointwise statement S1\* is proved for $C^\infty$ endpoints.
2. **Path calculus [Proved].** Lemmas PC-A and PC-T (§2) say that anchored paths are $C^3$, and through-zero paths $C^2$, in finitely many field parameters, with derivatives given by the bounded or anchor-normalized solutions of the variational equations. This proves `BOUND3.md` S1, S2 and S7 (symmetry via Schwarz), `BOUND2.md` S1–S2 and `BOUND1.md` Lemmas 6.1 and 6.3, in the finite-dimensional form in which they are used.
3. **Lemma W [Proved; constant Certified].** The edge regime $|m|\ge0.6$ has constant exactly $2/3$, and $E[e\mid z]=sz$ holds exactly by exchangeability. The interior closed form is proved, so $C_W\le6.92736$ stands and $\partial_mW_pF$ is globally Lipschitz.
4. **TZ1–TZ2 [Proved].** We prove band invariance, existence and uniqueness of the through-zero path for Lipschitz $\Dl$, $|\lambda'|\le\ell_1$, the kernel identity (TZ.6), $\|T\|_{TV}\le T_{tz}$, $|\mu|\le m(A,B)$ and the bound $V_{12}$. Every constant in `b4_x2.py` matches the proofs. A float check (`l_tz.out`) gives $\sup|\lambda'|=0.02618\le\ell_1=0.02657$, $\|T\|=0.944\le1.139$ and $|D^2|=1.69\le2.49$ [Numerical].
5. **REF, AN [Proved].** REF holds with $|H_\delta|\le a\delta$ (the code's $2a\delta$ is conservative). AN follows from REF, the $C^3$ path calculus, the symmetry S7 and `BOUND2.md` Lemma 4's identity.
6. **Switch and envelopes [Proved].** Lemma ST (stability of paths under uniform field convergence, all type changes) and Lemma U (an $A_0$-uniform bound $|\Delta\mu|\le N_{\max}$) give SC0/SC1, which are `BOUND2.md` S3 and `BOUND1.md` 6.4. The envelopes `BOUND3.md` S6 follow by one-sided comparison through the singular start.
7. **No constant is wrong.** No lemma is false and no script needed rerunning. $\theta_{\mathcal B}\le0.68273$, $r_{\min}=1.2835\times10^{-6}\le r$ and $\sup\|S(P)''\|\le1.443\times10^{-3}<M$ are unchanged; the verdict is PASS.
8. **Still sketched: S5.** This is the anchored sliver $A_0\in(0,10^{-12})$, where Proposition 4's first cell scales like $1/A_0$. By `l_slack_0.4.out` [Certified arithmetic], bounds 1.729 times weaker than the certified $A_0\ge10^{-12}$ values would suffice there; invariance is the binding constraint.
9. **Still sketched: S4.** This is the accuracy of numpy's exp/log/log1p/expm1. On $7.35\times10^5$ samples over the engine's ranges the worst error is $0.72$ ulp, against a widening of 18 ulp (`l_libm.out`, [Numerical]).
10. **Net status.** The $f=0.4$ existence of an exact stationary MPBE with D1 stage play, `BOUND4.md` item D, is now [Certified, given S4 and S5]. The cited published or earlier-proved results are RESULT Lemma 2(c), the BOUND2 closed forms and Lemma 1(b), and BOUND1 Lemma 6.2. (H1) proper, $C_{21}$ at through-zero priors and $f=0.95$ remain open as before.

## Status table

| Lemma (where stated) | Status | Where it enters the certificate |
|---|---|---|
| S1\* (`BOUND4.md` §6) | **[Proved]** as S1\*′ = Theorem MV (§7); literal S1\* for $C^\infty$ endpoints | bootstrap step (ii), `BOUND4.md` §1; contraction test of `b4_x2` |
| S-W, edge regime of Lemma W (`BOUND4.md` §2) | **[Proved]** (§1) | $L_D=(\beta/\kappa)\rho^2C_WM$ → $\ell_1$, $T_{tz}$, $V_{12}$; (R) in item D |
| Lemma W interior closed form | **[Proved]** (§1); $C_W\le6.92736$ [Certified, `b4_cw`] | same |
| TZ1 (a) band, (b) $\ell_1$, (c) $T_{tz}$ | **[Proved]** (§3) | through-zero row $0.68273$ (binding), $\theta_2$, invariance |
| TZ2 ($m(A,B)$, $V_{12}$) | **[Proved]** (§3) | through-zero row terms $0.05072+0.00287$; invariance $8.32\times10^{-4}$ |
| REF (`BOUND4.md` §4) | **[Proved]** with $a\delta$ in place of $2a\delta$ (§6) | $T_{an}$, $e_1$ |
| AN (`BOUND4.md` §4) | **[Proved]** (§6) | anchored row $0.63416$; $C_0=7.91\times10^{-4}$ in invariance |
| `BOUND3.md` S1 (twice/thrice differentiable anchored paths) | **[Proved]** in finite-dimensional form, Lemma PC-A (§2) | Proposition 4 (engine), AN |
| `BOUND3.md` S2, S3 | **[Proved]** (§2, §5) | engine, slope formula, Lipschitz across $p_s$ |
| `BOUND3.md` S4 (libm accuracy) | **[Still sketched]**; [Numerical] support `l_libm.out` | all float-based enclosures (`b2_core`, `b3_core`) |
| `BOUND3.md` S5 (sliver $A_0<10^{-12}$) | **[Still sketched]**; gap isolated, slack $K\ge1.729$ (`l_slack_0.4.out`) | anchored rows for $p\in(p_s,p_s+O(10^{-12}))$ |
| `BOUND3.md` S6 (envelopes) | **[Proved]** (§4) | Proposition 4 (engine) |
| `BOUND3.md` S7 (symmetry, mean-value step) | **[Proved]** (§2, §7) | AN; slope formula |
| `BOUND2.md` S1, S2, S3 | **[Proved]** (§2, §5) | $N_2,N_3,N_c$ inputs, AN closed forms |
| `BOUND1.md` 6.1, 6.3, 6.4 (6.2 was already proved) | **[Proved]** (§2, §5) | $\varepsilon_0$, $\eta$ |
| Paper Lemma P band (used in TZ1, engine) | proved in the paper; re-proved here as TZ1(a) and S6 | TZ constants, engine first cell |
| New: Lemma ST, Lemma U, Lemma C, Lemma PC-A, PC-T | **[Proved]** | used in §5, §7 |

---

## 0. Conventions and standing facts

**Fields.** For a forecast $P$ (odd, on $[-\bar P,\bar P]$) and a prior $p$,
$$\Delta_p(m)=(1-s)m-\tfrac\beta\kappa W_pP(m),\qquad \Dl_p=1-\partial_m\Delta_p=s+\tfrac\beta\kappa\partial_mW_pP,\qquad W_pF(m)=\E[F(\rho(p+e))\mid z=m].$$
We write $G_\varphi=-(\beta/\kappa)W_p\varphi$, so that $\partial_p\Delta_p=\rho G_{P'}$ and $\partial_pG_{h,p}=\rho G_{h',p}$. Then $\Pi_u(P)(p)=-\kappa\int_{-1}^1\lambda_p\Delta_pf_z$, $S(P)=q\Pi_c(P)+(1-q)\Pi_u(P)$, and $\Pi_c$ is affine in $P$.

**Path classes.** A field is a pair $(\Delta,\Dl)$ with $\Delta\in C^1[-1,1]$, $\Dl=1-\Delta'$ Lipschitz and $\Dl\in[D_-,D_+]=[0.9362489182,0.9362805982]$. We write $c_\mp=1-D_\pm$, so that $\Delta'\in[c_-,c_+]$ and $c_-=0.0637194$, $c_+=0.0637511$.
- Through-zero class $\mathcal T$: $\Delta(-1)\le0\le\Delta(1)$, with zero $m_0\in[-1,1]$. Since $\Delta'\ge c_->0$, the zero is unique, and it is at an edge exactly at a switch prior.
- Anchored class $\mathcal A$: $\Delta>0$ on $[-1,1]$, with anchor $m=-1$, anchor value $A_0=\Delta(-1)>0$ and anchor distance $y=m+1$. The case $\Delta<0$ is the mirror image.
- Through-zero class $\mathcal T_M$: $\mathcal T$ with, in addition, $|\Dl'|\le L_D=0.0342904$.
- Every $P\in\mathcal B$ gives fields in $\mathcal T_M\cup\mathcal A$ at every $p$, by `b3_core.Ball` and Lemma W.

The path $\lambda$ solves the stage equation $\Delta\lambda'=\Phi(\lambda,\Dl)$ with $x=2\lambda-1$.
- On $\mathcal T$, $\lambda$ is the bounded solution on each side of $m_0$, continuous at $m_0$ with $\lambda(m_0)=\lambda^*(\Dl(m_0))$; see TZ1(a′).
- On $\mathcal A$, $\lambda(-1)=\frac12$ and $\lambda>\frac12$ after; see PC-A.
- In $\mathcal T$ we write $u=|m-m_0|$ and $\Delta=uA$, where $A$ is the mean of $\Delta'$ between $m_0$ and $m$, so $A\in[c_-,c_+]$. In $\mathcal A$ we write $A(y)=\Delta(-1+y)$, so $A_0+c_-y\le A\le A_0+c_+y$.

**(F1) Algebra of $\Phi$.** On $\lambda\in(\frac12,1)$, with $b=(1-\lambda)/x$:
$$\Phi=\Dl\,\Phi_D-\lambda,\quad\Phi_D=\lambda+b,\quad\Phi_\lambda=-\tfrac{\Dl}{x^2}-(1-\Dl)\le-1,\quad\Phi_{\lambda\lambda}=\tfrac{4\Dl}{x^3},\quad\Phi_{\lambda D}=\partial_\lambda\Phi_D=1-\tfrac1{x^2}<0,\quad\Phi_{DD}=0 .$$
- $\Phi=2(1-\Dl)(\lambda^*-\lambda)(\lambda-r_2)/x$ with $r_2<\frac12$, so $\operatorname{sign}\Phi=\operatorname{sign}(\lambda^*(\Dl)-\lambda)$.
- $\lambda^*$ is increasing in $\Dl$, and $\lambda^{*\prime}=\Phi_D/(-\Phi_\lambda)>0$.
- $\Phi_D>0$, so $\Phi$ is increasing in $\Dl$.
- The identity $|\Phi_\lambda|-(1-\Dl)=\Dl/x^2$ holds.
- $x\Phi_D=1-\lambda(1-x)\le1$ and $|x\Phi|\le\frac12$.
- $\Psi:=\lambda\Delta$ satisfies $\Psi'=\Dl\,b(\lambda)$, with $b'(\lambda)=-1/x^2$ and $b''=4/x^3$.

**(F2) $\E[e\mid z=m]=sm$ exactly**, for every $m\in[-1,1]$. Indeed $z$ is the sum of five i.i.d. $U[-0.2,0.2]$ and $e$ is the sum of four of them, so by exchangeability $\E[e\mid z]=\frac45z$. A float check at seven points agrees to $10^{-15}$.

**(F3) `RESULT.md` Lemma 2(c)** (used as proved): $|\partial_m\E[\varphi(e)\mid z=m]|\le s\|\varphi'\|_\infty$. Hence $|\partial_mW_p\varphi|\le s\rho\|\varphi'\|$ and, for odd $h$, $|G_h|\le a\|h'\|$ and $|G_h'|\le b\|h'\|$.

**(F4) One-sided comparison.** Let $N\ge0$ be absolutely continuous on $(y_0,y_1]$, with $N'\le-r(y)(N-Q(y))$ a.e., $r>0$ and $Q\ge0$. Then $N(y)\le\max(\limsup_{y_0^+}N,\ \sup_{(y_0,y]}Q)$.
- *Proof.* Let $K$ be the right side and suppose $N(y)>K$. Let $y_2=\sup\{t<y:N(t)\le K\}$, with $y_2=y_0$ if the set is empty. On $(y_2,y]$ we have $N>K\ge Q$, so $N'<0$ a.e. and $N$ is decreasing. Hence $N(y)<\lim_{y_2^+}N\le K$, a contradiction. $\square$
- The same argument with $Q\equiv0$ and $r\ge\gamma/u$ shows that a bounded solution of $N'\le-(\gamma/u)N+R$ obeys the backward-growth alternative used below: if $N(u_1)>K$ then $N(u)\ge(N(u_1)-K)(u_1/u)^\gamma\to\infty$ as $u\downarrow0$.

**(F5) Classical parameter dependence** (Hartman, *ODEs*, Thm V.4.1). If $y'=G(t,y,\omega)$ with $G$ continuous and with continuous partial derivatives in $(y,\omega)$ up to order $K$, then the solution with fixed initial data at $t_0$ is $C^K$ in $\omega$. Its derivatives solve the variational equations and are continuous in $(t,\omega)$. Only continuity in $t$ is required.

## 1. Lemma W

**Lemma W.** For $F\in W^{2,\infty}([-0.8,0.8])$ let $E(m)=\E[F(e)\mid z=m]$. Then $E\in C^1[-1,1]$, and $E'$ is Lipschitz with constant $C_W\|F''\|_\infty$, where $C_W=\max(C_{\rm int},\frac23)\le6.92736$.
- The interior constant is $C_{\rm int}=\sup_{|m|\le0.6}C(m)\le6.92736129795$ [Certified, `b4_cw.out`].
- Consequently, on $K_M$ we have $|\partial_m^2W_pP|\le\rho^2C_WM$ a.e. and $|\Dl'|\le L_D=(\beta/\kappa)\rho^2C_WM$.

**Proof. Edge regime [Proved].** Let $0.6\le m\le1$ and $L=1-m$ (the case $m\le-0.6$ follows by reflection).
- The conditional density of $e$ given $z=m$ is proportional to $f_e(e)\mathbf 1\{|m-e|\le0.2\}$. On $[m-0.2,0.8]\subset[0.4,0.8]$, $f_e$ is the top Irwin–Hall piece, proportional to $(0.8-e)^3$.
- With $e=0.8-Lt$ this gives $E(m)=\int_0^1F(0.8-Lt)\,4t^3dt$.
- For $F\in C^1$, differentiation under the integral gives $E'(m)=-\partial_LE=\int_0^1F'(0.8-Lt)\,4t^4dt$.
- Therefore, for $0.6\le m,\tilde m\le1$,
$$|E'(m)-E'(\tilde m)|\le\int_0^1\|F''\|\,|L-\tilde L|\,t\cdot4t^4dt=\tfrac23\|F''\|\,|m-\tilde m| .$$
- No a.e. second derivative is needed. The constant $2/3$ is attained for $F''$ constant, so it cannot be improved in this regime.

**Interior regime [Proved].** Let $|m|\le0.6$. The window is $[a,b]=[m-0.2,m+0.2]\subset[-0.8,0.8]$, with $a'=b'=1$.
- Write $N=\int_a^bFf_e$ and $Z=\int_a^bf_e$, so $E=N/Z$. Since $f_e\in C^2$ and $F\in C^1$:
$$E'=\frac{(F_b-E)f_b-(F_a-E)f_a}Z\in C^1,\qquad E''=\frac{F_b'f_b-F_a'f_a+(F_b-E)f_b'-(F_a-E)f_a'-2E'(f_b-f_a)}Z .$$
- Fix $m^*$ and let $\ell$ be affine with slope equal to the midpoint of $F'([a^*,b^*])$. By (F2), $\E[\ell(e)\mid z=m]$ is affine in $m$, so $E''[F]=E''[G]$ with $G=F-\ell$, evaluated at $m^*$.
- The width of $F'$ on the window is $w=\operatorname{osc}F'\le0.4\|F''\|$, so $|G'|\le w/2$ on the window.
- Also $|G_b-\E[G\mid m]|=|\E[G(b)-G(e)\mid m]|\le\frac w2\E[b-e\mid m]=\frac w2(b-sm)$, using (F2) and $e\le b$. Similarly $|G_a-\E[G\mid m]|\le\frac w2(sm-a)$.
- By (F3), $|E'[G]|\le s\,w/2$.
- Putting these together, $|E''(m^*)|\le\frac w2\,[f_a+f_b+(b-sm)|f_b'|+(sm-a)|f_a'|+2s|f_b-f_a|]/Z=\frac w2\cdot5C(m^*)\le C(m^*)\|F''\|$ (since $\frac w2\le\frac15\|F''\|$), where
$$C(m)=\tfrac15\big[f_a+f_b+(b-sm)|f_b'|+(sm-a)|f_a'|+2s|f_b-f_a|\big]/Z .$$
- This is the expression enclosed cell by cell in `b4_cw.py`. Since $E\in C^2$ on $[-0.6,0.6]$, $E'$ is $C_{\rm int}\|F''\|$-Lipschitz there.

**Junction.** $E'$ is continuous at $\pm0.6$, because both representations are valid there. A continuous function that is Lipschitz with constant $K_i$ on each of finitely many adjacent closed intervals is Lipschitz with constant $\max K_i$ on their union. $\square$

**Remarks.**
- Applying the lemma to $F(e)=P(\rho(p+e))$ gives $|\partial_m^2W_pP|\le\rho^2C_W\|P''\|$ a.e., and $W_pP\in C^{1,1}[-1,1]$. This is the (R) statement of `BOUND4.md` item D.
- **Effect on the certificate: none.** $C_W$, $L_D$, $\ell_1$ and $T_{tz}$ are as in `b4_x2_0.4.out`.
- The interior enclosure is loose near $|m|=0.6$, where $Z\approx P(e\ge0.4)$ is small. The finite-difference ratio in `b4_cw.out` is $0.667$. A sharper $C_{\rm int}$ would reduce only the term $2\ell_1/x^2=0.068$ inside $T_{tz}=1.139$.

## 2. Path calculus (`BOUND3.md` S1, S2, S7; `BOUND2.md` S1–S2; `BOUND1.md` 6.1, 6.3)

Let $\Omega\subset\mathbb R^k$ be open, and let $\omega\mapsto(\Delta_\omega,\Dl_\omega)$ be a family of fields. Write $F_i=\partial_{\omega_i}\Delta_\omega$, $F_{ij}=\partial^2_{\omega_i\omega_j}\Delta_\omega$, and so on, so that $\partial_i\Dl=-F_i'$. All the families we use are of the form
$$\Delta_\omega=\Delta_{p,t}+\textstyle\sum\sigma_iH_i,\qquad \omega=(p,t,\sigma_1,\dots),$$
with $P_t=P_0+th$ smooth, $p$ the prior and $H_i$ fixed smooth directions. For these, $F_i$ and $F_{ij}$ are explicit: $F_p=\rho G_{P_t'}$, $F_{pp}=\rho^2G_{P_t''}$, $F_t=G_h$ and $F_{pt}=\rho G_{h'}$.

**Lemma PC-A (anchored, $K=3$) [Proved].** Suppose that for $\omega\in\Omega$ the field lies in $\mathcal A$; that $\Delta_\omega(m)$, $\Dl_\omega(m)$ and their $\omega$-derivatives up to order 3 are continuous on $[-1,1]\times\Omega$; and that on $[-1,-0.6]$ they are $C^3$ jointly in $(m,\omega)$. Then:
- $\Psi_\omega(m)=\lambda_\omega(m)\Delta_\omega(m)$ has $\omega$-derivatives up to order 3 that are continuous and bounded on $[-1,1]\times\Omega'$ for every $\Omega'\Subset\Omega$;
- $V(\omega)=\int\Psi_\omega f_z$ is $C^3$ and is differentiated under the integral;
- the first derivatives $\mu=\partial\lambda$ satisfy `BOUND3.md` Lemma 3 with $\mu(0)=0$, and the second and third derivatives satisfy the same lemma with $\mu_{12}(0)=\mu_{123}(0)=0$.

The joint smoothness near the anchor holds for $C^\infty$ forecasts. In the edge regime, $W_pP(m)=\int_0^1P(\rho(p+0.8-(1-|m|)t))4t^3dt$ is $C^\infty$ in $(m,p)$ for $C^\infty$ $P$ (§1). For the spline $\hat\Pi$ it is $C^3$, which gives $K=2$; that is enough for `BOUND1.md` 6.1.

*Proof.*
1. *Hodograph near the anchor.* With $y=m+1$ and $\lambda=(1+x)/2$, the stage equation reads $x_y=2\tilde\Psi(x,\Dl)/(xA)$, where $\tilde\Psi=x\Phi=\frac\Dl2-\frac x2-\frac{(1-\Dl)x^2}2$.
   - Fix $\bar\omega$ and choose $x_1>0$ with $\tilde\Psi\ge\frac{D_-}4$ on $[0,x_1]$. We use $y$ as a function of $x$:
   $$\frac{dy}{dx}=\frac{x\,A_\omega(y)}{2\tilde\Psi(x,\Dl_\omega(y))}=x\,g(x,y,\omega),\qquad y(0)=0 .$$
   - $g$ is $C^3$ in $(x,y,\omega)$ near $(0,0,\bar\omega)$. Shrinking $x_1$ and $\Omega'$, we may assume $y_\omega(x)\le0.4$ on $[0,x_1]$.
   - By (F5), $y_\omega(x)$ is $C^3$ in $(x,\omega)$, and $y_\omega(x)=x^2c_\omega(x)$ with $c_\omega(x)=\int_0^1\tau g(x\tau,y_\omega(x\tau),\omega)d\tau$. Here $c$ is $C^3$ and $c_\omega(0)=A_\omega(0)/(2\Dl_\omega(0))>0$.
   - The map $\xi=x\sqrt{c_\omega(x)}$ has $\partial_x\xi(0)>0$, so by the inverse function theorem $x=X(\xi,\omega)$ with $X\in C^3$ and $X(0,\omega)=0$.
   - Since $\xi^2=y$, we get $x_\omega(y)=X(\sqrt y,\omega)$. All its $\omega$-derivatives up to order 3 are continuous on $[0,y_\omega(x_1)]\times\Omega'$, and they vanish at $y=0$.
   - Hence $\mu=\partial\lambda$, $\mu_{12}$ and $\mu_{123}$ vanish at $y=0$. These are the anchor conditions. Uniqueness of the anchored path also follows, because the hodograph ODE is regular.
2. *Regular part.* Fix $y_2<\inf_{\Omega'}y_\omega(x_1)$. On $[y_2,2]$, $\lambda$ solves $\lambda_y=\Phi(\lambda,\Dl_\omega(y))/A_\omega(y)$.
   - The right side is $C^\infty$ in $(\lambda,\omega)$ for $\lambda\in(\frac12,1)$ and continuous in $y$.
   - The solution stays in $[\lambda(y_2),\lambda^*(D_+)]$, by $\Phi(\cdot,\Dl)\ge0$ below $\lambda^*$ (F1) and S6.
   - Its initial value $\lambda_\omega(y_2)$ is $C^3$ in $\omega$ by step 1. By (F5), $\lambda_\omega(y)$ is $C^3$ in $\omega$, with derivatives continuous on $[y_2,2]\times\Omega'$.
3. Steps 1 and 2 overlap on $[y_2,y_\omega(x_1)]$, where they agree by uniqueness. So $\Psi=\lambda\Delta$ has $\omega$-derivatives up to order 3 that are continuous, hence bounded, on the compact set $[0,2]\times\overline{\Omega'}$.
4. Dominated convergence applied to the difference quotients gives $V\in C^3$ and differentiation under $\int\cdot f_z$.
5. Differentiating the stage equation in $\omega$, which is legitimate on $y>0$ by step 2, gives the equations of `BOUND3.md` Lemma 3. $\square$

**Lemma PC-T (through-zero, $K=2$) [Proved].** Suppose the fields lie in $\mathcal T_M$, and that $\Delta,\Dl$ and their $\omega$-derivatives up to order 2 are continuous on $[-1,1]\times\Omega$. Then:
- $\lambda_\omega(m)$ is $C^2$ in $\omega$ for every $m\ne m_0(\omega)$, and $V(\omega)=\int\Psi_\omega f_z$ is $C^2$;
- $\partial_iV=\int v_if_z$ and $\partial_{ij}V=\int v_{ij}f_z$, where
$$v_i=\lambda F_i+\Delta\mu_i,\qquad v_{ij}=\mu_iF_j+\mu_jF_i+\lambda F_{ij}+\Delta\mu_{ij},$$
- $\mu_i$ is the unique bounded solution of (TZ.3), and $\mu_{ij}$ is the unique solution of (TZ.7) with $u\mu_{ij}$ bounded;
- equivalently, $v_i$ and $v_{ij}$ are the bounded solutions of (TZ.4) and (TZ.8).

Here
$$\Delta\mu_i'=\Phi_\lambda\mu_i+S_i,\qquad S_i=-\Phi_DF_i'-\lambda'F_i,\tag{TZ.3}$$
$$\Delta\mu_{ij}'=\Phi_\lambda\mu_{ij}+\Phi_{\lambda\lambda}\mu_i\mu_j+\Phi_{\lambda D}(\mu_i\partial_j\Dl+\mu_j\partial_i\Dl)-F_i\mu_j'-F_j\mu_i'+S_{ij},\qquad S_{ij}=-\Phi_DF_{ij}'-\lambda'F_{ij}.\tag{TZ.7}$$

*Proof.* We treat the right branch; the left branch is the mirror image (§3, remark after (TZ.6)). Fix $\bar\omega$ and $\varepsilon>0$, set $m_1=m_0(\bar\omega)+\varepsilon$, and restrict to $\omega\in\Omega'$, where $m_0(\omega)<m_1-\varepsilon/2$. The zero $m_0$ is continuous in $\omega$ because $\Delta'\ge c_-$; no further regularity of $m_0$ is used.
1. *Approximants.* Let $\lambda^\varepsilon_\omega$ solve the stage equation on $[m_1,1]$ with $\lambda^\varepsilon_\omega(m_1)=\lambda^*(\Dl_\omega(m_1))$.
   - The right side $\Phi(\lambda,\Dl_\omega(m))/\Delta_\omega(m)$ is smooth in $(\lambda,\omega)$ and continuous in $m$. The initial value is $C^2$ in $\omega$. So by (F5), $\lambda^\varepsilon$ is $C^2$ in $\omega$, with derivatives $\mu^\varepsilon_i,\mu^\varepsilon_{ij}$ solving (TZ.3) and (TZ.7).
   - The approximants obey the TZ1 bounds of §3: they stay in the band, and with $\eta^\varepsilon(m_1)=0$ the proof of TZ1(b) gives $|(\lambda^\varepsilon)'|\le\ell_1$.
   - (F4) applied to (TZ.3) gives $|\mu^\varepsilon_i|\le\max(\Lambda_1B_i,\,m(A_i,B_i))$, uniformly in $\varepsilon$.
2. *Cauchy property.* Let $\varepsilon'<\varepsilon$ and $u_1=m_1-m_0$.
   - The difference $d=\lambda^{\varepsilon}-\lambda^{\varepsilon'}$ satisfies $\Delta d'=\Phi_\lambda(\xi)d$ with $-\Phi_\lambda\ge B_{lo}$. Hence $|d(u)|\le w_\lambda(u_1/u)^{g}$, where $w_\lambda$ is the band width and $g=B_{lo}/c_+=19.698$.
   - For $d_i=\mu_i^{\varepsilon}-\mu_i^{\varepsilon'}$:
   $$\Delta d_i'=\Phi_\lambda(\lambda^{\varepsilon})d_i+r_i,\qquad |r_i|\le C\big(|d|+|(\lambda^\varepsilon)'-(\lambda^{\varepsilon'})'|\big)\le C'w_\lambda(u_1/u)^g/u,$$
   because $(\lambda^\varepsilon)'-(\lambda^{\varepsilon'})'=[\Phi(\lambda^\varepsilon)-\Phi(\lambda^{\varepsilon'})]/\Delta$.
   - Comparison in $u$ gives
   $$|d_i(u)|\le\Big(|d_i(u_1)|+\frac{C''}{u_1}\Big)\Big(\frac{u_1}u\Big)^g\le C'''\,u_1^{g-1}u^{-g}\to0 .$$
   - In the same way, with the weight $u$ and $|\mu^\varepsilon_i{}'|=O(1/u)$, the second derivatives $u\,\mu^\varepsilon_{ij}$ are Cauchy, and uniformly bounded by the argument after (TZ.7).
   - So $\lambda^\varepsilon,\mu^\varepsilon_i,\mu^\varepsilon_{ij}$ converge uniformly on $\{m\ge m_0(\bar\omega)+\eta\}\times\Omega'$ for every $\eta>0$.
3. *Limit.* By the uniform convergence of derivatives, the limit $\lambda_\omega$ is $C^2$ in $\omega$ there, with derivatives $\mu_i=\lim\mu_i^\varepsilon$ (bounded) and $\mu_{ij}$ (with $u\mu_{ij}$ bounded).
   - The limit is the through-zero path, because it is bounded and solves the stage equation, and TZ1(a′) gives uniqueness.
   - The $\mu$'s solve (TZ.3) and (TZ.7). They are the unique solutions with the stated growth, because homogeneous solutions grow like $u^{-g}$ as $u\downarrow0$ (F4).
4. *Integration.* $v_i$ and $v_{ij}$ are bounded uniformly on $[-1,1]\times\Omega'$, since $|\Delta\mu_{ij}|\le c_+u|\mu_{ij}|$. They are continuous in $\omega$ at every $m\ne m_0(\bar\omega)$.
   - Dominated convergence gives $V\in C^2$ with the stated formulas.
   - The algebraic check that $v_i$ and $v_{ij}$ solve (TZ.4) and (TZ.8) is in §3. $\square$

*Bound for (TZ.7).* Since $\mu_i'=(\Phi_\lambda\mu_i+S_i)/(uA)=O(1/u)$, the source of (TZ.7) is $O(1/u)$. Put $W=u|\mu_{ij}|$. Then $W'\le-(g-1)W/u+K/(c_-u)$, and the backward-growth argument of (F4) gives $W\le K/(c_-(g-1))$ for the solution with $W$ bounded. Note that $g>1$.

**Consequences.**
- *Symmetry (`BOUND3.md` S7) [Proved].* For smooth $P$ we have $D^2P[F_1,F_2]=\partial_{\sigma_1\sigma_2}V(\Delta+\sigma_1F_1+\sigma_2F_2)|_0$, and Schwarz's theorem makes it symmetric. The same holds for $D^3P$ on anchored fields.
- *Differentiation under the integral in $p$ (`BOUND2.md` S2, `BOUND1.md` 6.3, `BOUND3.md` S2) [Proved].* Take $\omega=p$ or $\omega=(p,\sigma)$. PC-A and PC-T give $C^2$ (anchored: $C^3$) dependence on $p$ on each open type interval, with derivatives under the integral and integrands that are continuous, hence dominated, on compact sets of $d_0>0$. At $\Pi_L$ the fields are affine in $m$ and $C^\infty$. At $\hat\Pi$ they are $C^3$ near the edges, which gives $K=2$ in PC-A and covers `BOUND1.md` 6.1(a). `BOUND1.md` 6.1(b) is PC-T.
- *First variation (`BOUND2.md` S1, `BOUND3.md` S1) [Proved].* This is PC-A, in the form in which it is used: derivatives along finitely many affine directions, tested against fixed $F$. The kernel representation (Duhamel, Tonelli, integration by parts) was already proved in `BOUND2.md` Lemma 2(b) and `BOUND3.md` Lemma 3. We do not need, and do not claim, Fréchet differentiability into measures with the TV norm.

## 3. Lemmas TZ1 and TZ2

Numbers from `b4_x2_0.4.out`:
- $\lambda\in[l_{lo},l_{hi}]=[\lambda^*(D_-),\lambda^*(D_+)]=[0.9430919038,0.9431173136]$ and $x\in[x_{lo},x_{hi}]=[0.8861838076,0.8862346272]$;
- $B_{lo/hi}=1+D_\mp(x_{hi/lo}^{-2}-1)=1.2557995/1.2559449$ (bounds on $-\Phi_\lambda$), $g=B_{lo}/c_+=19.698482$, $g'=D_-/(x_{hi}^2c_+)=18.698482$;
- $\Phi_{D,hi}=l_{lo}+(1-l_{lo})/x_{lo}=1.007308938$, $b_{hi}=(1-l_{lo})/x_{lo}=0.064217035$, $\Lambda_1=\sup_{[D_-,D_+]}|\lambda^{*\prime}|=0.81361543$, $L_D=0.0342904$.

**Lemma TZ1 [Proved].** Let $(\Delta,\Dl)\in\mathcal T_M$.
- (a′) There is exactly one solution of $\Delta\lambda'=\Phi(\lambda,\Dl)$ on each side of $m_0$ that is bounded and continuous at $m_0$. It satisfies $\lambda(m_0)=\lambda^*(\Dl(m_0))$.
- (a) It stays in the band $[l_{lo},l_{hi}]$.
- (b) $|\lambda-\lambda^*(\Dl)|\le\Lambda_1L_Du/(1+g)$ and $|\lambda'|\le\ell_1=B_{hi}\Lambda_1L_D/((1+g)c_-)=0.0265676$.
- (c) The first variation of $V=\int\Psi f_z$ in a direction $F\in C^1$ (with $\delta\Dl=-F'$) is $\langle T,F\rangle$, where $T$ is the measure in (TZ.6), and $\|T\|_{TV}\le T_{tz}=b_{hi}+\Phi_{D,hi}+2\ell_1/x_{lo}^2=1.1391864$.

*Proof.* Right branch, $u=m-m_0$, $\Delta=uA$.

*(a) Barrier.* Suppose $\lambda(m)>l_{hi}$ for some $m$, and let $m_2<m$ be the last point with $\lambda=l_{hi}$; it exists because $\lambda(m_0)=\lambda^*(\Dl(m_0))\le l_{hi}$. On $(m_2,m]$, $\lambda>l_{hi}\ge\lambda^*(\Dl)$, so $\Phi<0$ by (F1) and $\lambda'<0$. Then $\lambda(m)<\lambda(m_2)$, a contradiction. The lower barrier is symmetric. The left branch is the same in the outward variable.

*(b) and existence.* Write $\eta=\lambda-\lambda^*(\Dl(m))$.
- By the mean value theorem in $\lambda$, $\Phi(\lambda,\Dl)=\Phi_\lambda(\xi,\Dl)\eta$ with $\xi$ in the band, so
$$\eta'=-\frac{B(m)}{uA}\eta-\lambda^{*\prime}(\Dl)\Dl',\qquad B=-\Phi_\lambda(\xi)\in[B_{lo},B_{hi}] .\tag{TZ.1}$$
- Since $A\le c_+$ and $|\Dl'|\le L_D$ a.e., we get $\frac{d}{du}|\eta|\le-\frac gu|\eta|+\Lambda_1L_D$ a.e. Hence $(u^g|\eta|)'\le u^g\Lambda_1L_D$.
- For the approximants started at $u_1$ with $\eta(u_1)=0$ this integrates to $|\eta|\le\Lambda_1L_Du/(1+g)$. These approximants converge (PC-T step 2), and the limit is continuous at $m_0$ with value $\lambda^*(\Dl(m_0))$, which proves existence.
- Then $|\lambda'|=|\Phi|/(uA)=B|\eta|/(uA)\le B_{hi}\Lambda_1L_D/((1+g)c_-)=\ell_1$.
- *Uniqueness.* The difference of two bounded solutions satisfies $|d|'\le-(g/u)|d|$. If $d(u_1)\ne0$, backward growth gives $|d(u)|\ge|d(u_1)|(u_1/u)^g\to\infty$, which contradicts boundedness.

*(c) Kernel.* For $F\in C^1$, PC-T gives $\delta V=\int vf_z$, with $v=\delta\Psi=\lambda F+\Delta\mu$. From $\Psi'=\Dl\,b(\lambda)$, $b'=-1/x^2$ and $\mu=(v-\lambda F)/\Delta$:
$$v'=-\alpha(v-\lambda F)+b\,\delta\Dl,\qquad\alpha=\frac{\Dl}{x^2\Delta}\ge\frac{g'}u .\tag{TZ.4}$$
- Since $\alpha\ge g'/u$ is not integrable at $u=0$, every bounded solution has the representation
$$v(m)=\lambda F(m)-\int_{m_0}^mQ(t,m)\big[\lambda'F+\Phi_DF'\big](t)\,dt,\qquad Q(t,m)=e^{-\int_t^m\alpha}\le(t-m_0)^{g'}(m-m_0)^{-g'} .\tag{TZ.5}$$
  This uses $(\lambda F)'-b\,\delta\Dl=\lambda'F+(\lambda+b)F'=\lambda'F+\Phi_DF'$.
- Let $E(t)=\int_t^1Q(t,m)f_z(m)dm$. Then $E(m_0)=0$, $E(1)=0$ and $E'=-f_z+\alpha E$.
- Fubini and one integration by parts of the $F'$ term (no boundary terms, since $E(m_0)=E(1)=0$) give, using $\lambda-\Phi_D=-b$ and $\Phi_D'-\lambda'=(1-x^{-2})\lambda'-\lambda'=-\lambda'/x^2$:
$$\langle T,F\rangle_{\rm right}=\int_{m_0}^1F(t)\Big[-b\,f_z+\Big(-\frac{\lambda'}{x^2}\Big)E+\Phi_D\,\alpha\,E\Big](t)\,dt .\tag{TZ.6}$$
- $\int_{m_0}^1\alpha E=\int f_z(m)[1-Q(m_0,m)]dm=\int_{m_0}^1f_z$, because $\partial_tQ=\alpha Q$ and $Q(m_0,m)=0$.
- $\int_{m_0}^1E\le\int f_z(m)(m-m_0)dm$, because $Q\le1$.
- Hence the right branch contributes at most $(b_{hi}+\Phi_{D,hi})\int_{\rm right}f_z+(\ell_1/x_{lo}^2)\int_{\rm right}f_z|m-m_0|$.
- The left branch, written in the outward variable $u=m_0-m$ with $\tilde\Delta=-\Delta(m_0-u)>0$, satisfies the same equations, with $\tilde\Psi=-\Psi$ and $\tilde F=-F$, so (TZ.6) holds verbatim there.
- Summing both branches and using $|z-m_0|\le2$: $\|T\|_{TV}\le b_{hi}+\Phi_{D,hi}+2\ell_1/x_{lo}^2$. $\square$

Formula (TZ.6) extends by density from $C^1$ to continuous $F$, which is how it is applied to $G_{h'}$.

**Lemma TZ2 [Proved].** Let $|F_i|\le A_i$ and $|F_i'|\le B_i$.
- (i) The bounded solution of (TZ.3) satisfies $|\mu_i|\le\sup|S_i|/B_{lo}\le m(A_i,B_i)=(\Phi_{D,hi}B_i+\ell_1A_i)/(c_-g)$.
- (ii) For an affine family ($F_{12}=0$), $v_{12}=\partial^2\Psi$ is the bounded solution of
$$v_{12}'=-\alpha v_{12}+\alpha(\mu_2F_1+\mu_1F_2)-\frac{\mu_1\delta_2\Dl+\mu_2\delta_1\Dl}{x^2}+\frac{4\Dl\mu_1\mu_2}{x^3},\tag{TZ.8}$$
  and
$$\kappa\Big|\int v_{12}f_z\Big|\le V_{12}=\kappa\Big[\frac{2\sigma_r}{g'+1}+\frac{\sigma_s}{g'}\Big],\quad\sigma_r=\frac{m_1B_2+m_2B_1}{x_{lo}^2}+\frac{4D_+m_1m_2}{x_{lo}^3},\quad\sigma_s=\frac{D_+(m_1A_2+m_2A_1)}{x_{lo}^2c_-}.$$
- (iii) With $F_{12}\ne0$, add $\langle T,F_{12}\rangle$ to $\int v_{12}f_z$.

*Proof.*
- (i) $|S_i|\le\Phi_{D,hi}B_i+\ell_1A_i$ by TZ1(b). On $\{|\mu_i|>K\}$ with $K=\sup|S_i|/B_{lo}$, (TZ.3) gives $\frac d{du}|\mu_i|<0$. By backward growth, a bounded solution cannot exceed $K$. Finally $c_-g=c_-B_{lo}/c_+\le B_{lo}$, so $K\le m(A_i,B_i)$.
- (ii) *Equation.* Differentiate $v_1'=\Dl\,b(\lambda)$ varied once, that is, $v_1'=b\,\delta_1\Dl+\Dl\,b'(\lambda)\mu_1$, in direction 2. This gives $v_{12}'=b'(\mu_2\delta_1\Dl+\mu_1\delta_2\Dl)+\Dl\,b''\mu_1\mu_2+\Dl\,b'\mu_{12}$. Then substitute $\Delta\mu_{12}=v_{12}-\mu_2F_1-\mu_1F_2$, $b'=-1/x^2$ and $b''=4/x^3$.
- (ii) *Bound.* $v_{12}$ is bounded (PC-T), so $v_{12}(m)=\int_{m_0}^mQ(t,m)\,s_{12}(t)\,dt$. The source satisfies $|s_{12}|\le\sigma_s/u+\sigma_r$, using $\alpha\le D_+/(x_{lo}^2c_-u)$. With $Q\le(t/u)^{g'}$:
$$|v_{12}(u)|\le\frac{\sigma_s}{g'}+\frac{\sigma_ru}{g'+1} .$$
  Integrating against $f_z$ and using $\int|z-m_0|f_z\le2$ gives the claim.
- (iii) This is the linear response to the second-order direction. $\square$

**Check against the code.** `b4_x2.py` lines `g = Blo / cp`, `gp_ = Dm / (xhi**2 * cp)`, `ell1`, `mfun`, `V12` and `Ttz` implement exactly these formulas. The through-zero row
$$N_{tz}=qN_c+(1-q)\big[\beta\rho T_{tz}+\rho(|c|V_{12}(a,b;1,0)+V_{12}(a,b;\varepsilon_g,bM))\big]=0.68273$$
then follows from the slope formula of §7:
- $|G_h|\le a$ and $|G_h'|\le b$;
- $G_{P'}=c+\tilde g$, with $|\tilde g|\le\varepsilon_g$ and $|\tilde g'|\le bM$;
- $V_{12}$ is bilinear with nonnegative coefficients;
- $|G_{h'}|\le\beta/\kappa$.

**[Numerical] cross-check (`code/l_tz.py`, `l_tz.out`).** We use oscillating $\Dl$ that fills the band with $|\Dl'|=L_D$ at its peaks, three zeros $m_0$, and the true $f_z$. The results:
- $\sup|\lambda'|=0.026176\le\ell_1=0.026568$, so (b) is 98.5% sharp;
- $\|T\|_{TV}\le0.9442\le T_{tz}$;
- (TZ.6) agrees with a central difference of $V$ to $6\times10^{-4}$, the quadrature level;
- $|D^2V[\cos(3m+1),1]|\le1.69\le V_{12}/\kappa=2.49$.

## 4. Envelopes (`BOUND3.md` S6) and the uniform first-variation bound

**Lemma S6 [Proved].** For an anchored field with $A_0\in[A_{0a},A_{0b}]$ and $\Dl\in[D_-,D_+]$:
$$\Lambda_{D_-}\big(\ln(1+c_+y/A_{0b})\big)\le\lambda(y)\le\Lambda_{D_+}\big(\ln(1+c_-y/A_{0a})\big)<\lambda^*(D_+).$$
Here $\Lambda_D$ solves $d\Lambda/ds=\Phi(\Lambda,D)/(1-D)$ with $\Lambda(0)=\frac12$. It increases to $\lambda^*(D)$.

*Proof.*
- Let $U(y)=\Lambda_{D_+}(s_{hi}(y))$ with $s_{hi}=\ln(1+c_-y/A_{0a})$. Then
$$U'=\frac{\Phi(U,D_+)}{A_{0a}+c_-y}\ge\frac{\Phi(U,D_+)}{A(y)}\ge\frac{\Phi(U,\Dl(y))}{A(y)} .$$
  The first inequality uses $\Phi(U,D_+)\ge0$ and $A\ge A_0+c_-y\ge A_{0a}+c_-y$. The second uses that $\Phi$ is increasing in $D$ (F1).
- Suppose $\lambda(y_1)>U(y_1)$, and let $y_0=\sup\{y<y_1:\lambda\le U\}$, which is $\ge0$ because $\lambda(0)=U(0)=\frac12$.
- On $(y_0,y_1]$ both functions are absolutely continuous and $(\lambda-U)'\le[\Phi(\lambda,\Dl)-\Phi(U,\Dl)]/A<0$, because $\Phi$ is decreasing in $\lambda$. So $\lambda-U$ is decreasing there, while $\lim_{y_0^+}(\lambda-U)=0$. Contradiction.
- The singular start plays no role: we only use continuity at $y_0$ and monotonicity in $\lambda$.
- The lower envelope is symmetric: $L'=\Phi(L,D_-)/(A_{0b}+c_+y)\le\Phi(L,\Dl)/A$. $\square$

The same argument, with $\Dl$ frozen at its extremes, gives the anchored half of the paper's Lemma P.

**Lemma U (first variation, uniform in $A_0$) [Proved].** Let $(\Delta,\Dl)\in\mathcal A$ be smooth near the anchor, and let $F\in C^1$ with $|F|\le A_F$ and $|F'|\le B_F$. Then $N=\Delta|\mu|$ satisfies
$$N\le\frac{x\,(\Delta_{\max}B_F+A_F/2)}{D_-}\le\frac{\Delta_{\max}B_F+A_F/2}{D_-}=:N_{\max}\quad\text{on }[0,2],$$
and so $|v|\le A_F+N_{\max}$.
- On $\mathcal T$ the same bound holds with $|\Delta|\,(\Phi_{D,hi}B_F+\ell_1A_F)/D_-$, and also $|v|\le A_F+2c_+m(A_F,B_F)$.
- None of these bounds depends on $A_0$ or on $m_0$.

*Proof.*
- From $A\mu'=\Phi_\lambda\mu+S$, with $A'=1-\Dl$ and (F1) $|\Phi_\lambda|-A'=\Dl/x^2$, we get $N'\le-\frac{\Dl}{x^2A}N+|S|=-\frac{\Dl}{x^2A}(N-Q)$, where $Q=x^2A|S|/\Dl$.
- Next, $|S|\le\Phi_DB_F+|\Phi|A_F/A\le(B_F+A_F/(2A))/x$, using $x\Phi_D\le1$ and $|x\Phi|\le\frac12$.
- So $Q\le x(AB_F+A_F/2)/D_-$.
- $N(0^+)=A_0\cdot\mu(0)=0$ by PC-A, and (F4) gives the claim.
- Through-zero: $N(m_0)=0$ because $\mu$ is bounded and $\Delta(m_0)=0$. $\square$

## 5. Stability and switch continuity (`BOUND2.md` S3, `BOUND1.md` 6.4, `BOUND3.md` S3)

**Lemma ST (values) [Proved].** Let $(\Delta_n,\Dl_n)\to(\Delta,\Dl)$, with $\Delta_n\to\Delta$ in $C^1$ and $\Dl_n\to\Dl$ uniformly, all in $\mathcal T\cup\mathcal A$ with the band. Then $\lambda_n\to\lambda$ at every $m$ other than the start of the limit path, and $\int\lambda_n\Delta_nf_z\to\int\lambda\Delta f_z$. Here the limit is either anchored with $A_0>0$, or in $\mathcal T$, where an anchored sequence with $A_{0,n}\downarrow0$ converges to the switch field ($m_0=-1$).

*Proof.* The integrand is bounded by $\|\Delta\|_\infty$, so pointwise convergence suffices for the integrals. In every case, on $[y_1,2]$ (distance from the start of the limit path) the difference $d=\lambda_n-\lambda$ satisfies
$$A_n\,\tfrac{d}{dy}|d|\le-|d|+o_n(1)\quad\text{a.e.},$$
by (F1) $\Phi_\lambda\le-1$ and the uniform convergence of $\Phi(\lambda,\Dl_n)/A_n$ on $[y_1,2]$, where $A_n\ge c_-y_1$.
- *Anchored → anchored ($A_0>0$).* $|d(y_1)|\le2\big(\Lambda_{D_+}(\ln(1+c_-y_1/(A_0/2)))-\frac12\big)\to0$ as $y_1\to0$, uniformly in $n$, by S6. The decay factor on $[y_1,y]$ is at most 1. So $\limsup_n|d(y)|\le2(\Lambda_{D_+}(\cdot)-\frac12)$, which tends to 0 as $y_1\to0$.
- *Anchored with $A_{0,n}\to0$, or $\mathcal T$ → $\mathcal T$.* $|d(y_1)|\le\frac12$, and the decay factor is $\exp(-\int_{y_1}^ydt/A_n)\le\big((A_{0,n}+c_+y_1)/(A_{0,n}+c_+y)\big)^{1/c_+}$.
  - In the anchored case this gives $\limsup_n|d(y)|\le\frac12(y_1/y)^{1/c_+}\to0$ as $y_1\to0$; note $1/c_+\approx15.7$.
  - For $\mathcal T\to\mathcal T$ use the exponent $g$ and $u$ in place of $y$, together with TZ1(b): $|\lambda_n-\lambda^*(\Dl_n)|$ and $|\lambda-\lambda^*(\Dl)|$ are both $\le\Lambda_1L_Du/(1+g)$ near the start. Where $|\Dl'|\le L_D$ is not available, the barrier (a) and the exponent $g$ suffice. $\square$

**Lemma SC1 (first variations at the switch) [Proved].** In the setting of Lemma ST, with directions $F_n\to F$ in $C^1$, we have $\int v_nf_z\to\int vf_z$.

*Proof.*
- Lemma U gives the majorant $|v_n|\le A_F+N_{\max}+1$, uniform in $n$.
- Pointwise convergence of $\mu_n(y)$ for $y>0$ follows as in Lemma ST. The equation $A_nd'=\Phi_\lambda(\lambda_n)d+e_n$ has $e_n\to0$ uniformly on $[y_1,2]$, by Lemma ST and the convergence of $\lambda_n'$ there. The starting value satisfies $|d(y_1)|\le2N_{\max}/(c_-y_1)$.
- Hence $\limsup_n|d(y)|\le\frac{2N_{\max}}{c_-y_1}\big(\frac{y_1}{y}\big)^{1/c_+}$, which tends to 0 as $y_1\to0$, since $1/c_+>1$.
- So $v_n\to v$ pointwise, and dominated convergence finishes the proof. The left branch of $\mathcal T$ near an edge has vanishing $f_z$-mass. $\square$

**Corollary (SC0/SC1 at $p_s$).** For smooth $P\in\mathcal B$ and smooth $h$, the maps $p\mapsto\Pi_u(P)(p)$, $p\mapsto\mathcal Uh(p)=-\kappa\langle T_p,G_{h,p}\rangle$ and $p\mapsto\Pi_u(P)'(p)=-\kappa\rho\langle T_p,G_{P',p}\rangle$ are continuous at $\pm p_s$.
- The fields and directions converge in $C^1$ as $p\to p_s$.
- At $p_s$ the field is the switch field: $\mathcal T$ with $m_0$ at the edge.
- Combined with $C^1$ on each side (§2), each map is Lipschitz across $p_s$ with the larger one-sided constant. This is `BOUND2.md` S3 in the form used.

**Lemma C (continuity of $S$) [Proved].** If $P_n\to P$ in $X$ within the $\delta$-ball, then $S(P_n)(p)\to S(P)(p)$ for every $p$.
- $\Pi_c$ is affine and bounded.
- The fields converge in $C^1\times C^0$ by (F3), and Lemma ST applies.

## 6. Lemmas REF and AN

**Lemma REF [Proved].** Let $P$ satisfy $\|P-\Pi_L\|_X\le\delta$, and let $p$ be anchored with anchor value $A_0$. Choose the reference as follows.
- *Shifted linear reference*, if $A_0\le(1-D_L)d_{0,\max}=0.072522$: $\mathrm{ref}=(1-D_L)(m+1)+A_0$. This is $\Delta_{\Pi_L,p'}$ for some prior $p'\in(p_s,\bar P]$, because on the linear base $\Delta_{\Pi_L,p}(m)=(1-D_L)m-\frac\beta\kappa\hat\psi\rho p$ by (F2).
- *Segment reference*, otherwise: $\mathrm{ref}=\Delta_{\Pi_L,p}$.

In both cases $H_\delta=\Delta_{P,p}-\mathrm{ref}$ satisfies $|H_\delta'|\le b\delta$ and $|H_\delta|\le a\delta$. This is sharper than the $2a\delta$ used in `b4_x2.py`, so the code is conservative.

*Proof.*
- $\Delta_{P,p}-\Delta_{\Pi_L,p}=-\frac\beta\kappa W_p(P-\Pi_L)$. Since $P-\Pi_L$ is odd with $\|(P-\Pi_L)'\|\le\delta$, we have $|P-\Pi_L|(y)\le\delta|y|\le\bar P\delta$. So the segment case has $|H_\delta|\le\frac\beta\kappa\bar P\delta=a\delta$, and by (F3) $|H_\delta'|\le\frac\beta\kappa s\rho\delta=b\delta$.
- Shifted case: $H_\delta(-1)=A_0-A_0=0$ and $H_\delta'=\Dl_L-\Dl_P$ with $|\Dl_P-\Dl_L|\le b\delta$ (F3). So $|H_\delta|\le2b\delta=a\delta$, because $b=a\,s\rho/\bar P=a/2$. $\square$

**Lemma AN [Proved].** Let $|F|\le A$ and $|F'|\le B$. For anchored $p$ and smooth $P$ in the $\delta$-ball,
$$|\langle DT_{\Delta}[1],F\rangle|\le e_1(A,B)=\frac{AN_3+BN_2}{1-D_L}+2a\delta\,\mathrm{TV2}(1,b/2a)\,A,$$
and $\langle DT_\Delta[F],1\rangle=\langle DT_\Delta[1],F\rangle$.

*Proof.*
- *Symmetry.* This is PC-A on the two-parameter family $\Delta+\sigma_1F+\sigma_2$, together with Schwarz.
- *Mean value.* PC-A on the three-parameter family $\mathrm{ref}+\tau H_\delta+\sigma_1+\sigma_2F$ gives
$$\langle DT_\Delta[1],F\rangle=\langle DT_{\rm ref}[1],F\rangle+\int_0^1\langle D^2T_{{\rm ref}+\tau H_\delta}[1,H_\delta],F\rangle d\tau .$$
  The intermediate fields are anchored, with $\Dl$ in the band and $A'\in[c_-,c_+]$ (convex combinations), so `BOUND3.md` Proposition 4 applies to them.
  By bilinearity, $D^2T[1,H_\delta]=2a\delta\,D^2T[1,H_\delta/(2a\delta)]$. Both slots lie in the envelope $(1,b/2a)$: $|H_\delta/(2a\delta)|\le\frac12$ and $|(H_\delta/(2a\delta))'|\le b/2a$. This bounds the integral by $2a\delta\,\mathrm{TV2}(1,b/2a)A$.
- *Reference term.* On the linear base, $\mathrm{ref}+\sigma=(1-D_L)(m-m_0(\sigma))$ with $m_0(\sigma)=m_0-\sigma/(1-D_L)$. So
$$\langle DT_{\rm ref}[1],F\rangle=-\frac{\langle\partial_{m_0}T,F\rangle}{1-D_L},$$
  where differentiation under the integral in $m_0$ is justified by §2.
- `BOUND2.md` Lemma 4's identity $\langle\partial_{m_0}T,F\rangle=F(1)\,\partial_{m_0}T-\int\partial_{m_0}\mathcal K\,F_w$ gives $|\langle\partial_{m_0}T,F\rangle|\le AN_3+BN_2$. The constants $N_3=\sup|\partial_{m_0}T|\le7.34\times10^{-4}$ and $N_2\le0.053318$ come from `b2_cert_0.4.out`, which covers $d_0\in[0,1.138]$, including the reference priors of the sliver.
- The segment case is the same, with $\mathrm{ref}=\Delta_{\Pi_L,p}$. $\square$

**Assembly of the anchored row.** For $C^1$ test $F$,
$$\|T_\Delta\|_{TV}\le\|T_{\rm ref}\|_{TV}+\sup_\tau\|DT_{{\rm ref}+\tau H_\delta}[H_\delta]\|_{TV}\le N_{1,\rm ref}+\delta\,\mathrm{TV1}(2a,b),$$
because $\|\cdot\|_{TV}=\sup_{F\in C^1,|F|\le1}$, $H_\delta/\delta$ lies in the envelope $(2a,b)$ (and in fact in $(a,b)$), and the mean value is taken along $\tau$. With AN for the $c$-slot and $\mathrm{TV1}(a,b)$ for the $\tilde g$-slot, this gives $N_{an}=0.63416$ exactly as in `b4_x2_0.4.out`.

## 7. S1\*: the mean-value inequality on $\mathcal B$, and the passage to $K_M$

The bootstrap (`BOUND4.md` §1) needs, for $P_0,P_1\in\mathcal B$:
$$\textbf{(S1*}'\textbf{)}\qquad\operatorname{Lip}\big(S(P_1)-S(P_0)\big)\le\theta_{\mathcal B}\,\|P_1-P_0\|_X .$$
Here $\theta_{\mathcal B}=0.6827305$ is the certified bound on $\sup_p|q(\mathcal D_ch)'+(1-q)(\mathcal Uh)'|/\|h'\|$, and $(\mathcal Uh)'$ is given by the slope formula
$$(\mathcal Uh)'(p)=-\kappa\rho\big[\langle DT_p[G_h],G_{P'}\rangle+\langle T_p,G_{h'}\rangle\big]\tag{SF}$$
at every prior of every $P\in\mathcal B$, with the sliver handled as in §8.

**Theorem MV [Proved, given the certified bounds; these rest on S4 and S5].** (S1\*′) holds for all $P_0,P_1\in\mathcal B$.

*Proof.*
1. *Smooth endpoints.* Let $P_0,P_1\in\mathcal B\cap C^\infty$, $h=P_1-P_0$ and $P_t=P_0+th$, so that $P_t\in\mathcal B$ by convexity. Write $Y(t,p)=S(P_t)(p)$.
   - The fields $\Delta_{t,p}=\Delta_{0,p}+tG_{h,p}$ are affine in $t$. The type of $p$ changes along $t$ only where $\Delta_{t,p}(\pm1)=0$. This happens at no more than two values of $t$, unless $\Delta_{0,p}(\pm1)=G_{h,p}(\pm1)=0$, which happens only at $p=\pm p_s(P_0)$, because $\partial_p\Delta_p(1)=\rho G_{P'}(1)<0$.
   - (V1) For every other $p$, by PC-A/PC-T and Lemma ST, $t\mapsto Y(t,p)$ is continuous on $[0,1]$ and $C^1$ off at most two points. Its derivative $Z(t,p):=\partial_tY=q\mathcal D_ch(p)+(1-q)\mathcal U_{P_t}h(p)$ is bounded. So $Y(1,p)-Y(0,p)=\int_0^1Z(t,p)\,dt$.
   - (V2) For fixed $t$, $p\mapsto Z(t,p)$ is $C^1$ on each open type interval. This is PC-A/PC-T with $\omega=(p,\sigma)$ on the family $\Delta_{t,p}+\sigma G_{h,p}$, together with Schwarz: $\partial_p\partial_\sigma=\partial_\sigma\partial_p$ gives (SF), the second-order direction $\partial_p\partial_\sigma=\rho G_{h'}$ giving the $\langle T,G_{h'}\rangle$ term.
   - The slope $|\partial_pZ|$ is at most $\theta_{\mathcal B}\|h'\|$ by the certified bounds (§3, §6; for anchor values below $10^{-12}$ this is S5). $Z$ is continuous at $\pm p_s(P_t)$ by SC1. So $Z(t,\cdot)$ is $\theta_{\mathcal B}\|h'\|$-Lipschitz on $[-\bar P,\bar P]$.
   - For $p_1,p_2\ne\pm p_s(P_0)$:
   $$\big|[Y(1,p_2)-Y(0,p_2)]-[Y(1,p_1)-Y(0,p_1)]\big|\le\int_0^1|Z(t,p_2)-Z(t,p_1)|\,dt\le\theta_{\mathcal B}\|h\|_X|p_2-p_1| .$$
   - Both $S(P_i)$ are continuous, so the inequality extends to all $p_1,p_2$.
2. *Approximation inside $\mathcal B$.* For general $P\in\mathcal B$ and $\tau_n\downarrow1$, let $P_{\rm m}=(P(\cdot/\tau_n))*\varphi_n$, with $\varphi_n$ an even mollifier of radius below $(\tau_n-1)\bar P$, and let $\hat\Pi_n$ be the same construction applied to $\hat\Pi$.
   - Then $\|P_{\rm m}''\|\le\|P''\|\le M$ and $\|\hat\Pi_n''\|\le\|\hat\Pi''\|=2.73\times10^{-5}\le M$, oddness is preserved, $P_{\rm m}\to P$ and $\hat\Pi_n\to\hat\Pi$ in $X$ (uniform continuity of $P'$).
   - Set $P^n=\hat\Pi_n+(1-\epsilon_n)(P_{\rm m}-\hat\Pi_n)$, with $\epsilon_n r\ge2\|\hat\Pi_n-\hat\Pi\|_X+\|P_{\rm m}-P\|_X$ and $\epsilon_n\to0$.
   - Then $P^n\in C^\infty$, $\|P^{n\prime\prime}\|\le M$ (a convex combination), $\|P^n-\hat\Pi\|_X\le r$, and $P^n\to P$ in $X$.
3. *Limit.* Apply step 1 to $P_0^n,P_1^n$.
   - By Lemma C, $S(P_i^n)\to S(P_i)$ pointwise.
   - Lipschitz constants are lower semicontinuous under pointwise convergence, and $\|P_1^n-P_0^n\|_X\to\|P_1-P_0\|_X$. $\square$

**Literal S1\* [Proved for $C^\infty$ endpoints].** For smooth $P_0,P_1$, $Y$ is $C^2$ in $(t,p)$ on each region of constant type (PC with $\omega=(t,p)$). Hence $t\mapsto S(P_t)'(p)=\partial_pY$ is differentiable, with derivative $\partial_t\partial_pY=(\mathcal D(P_t)h)'(p)$, except at the at most two $t$ where $p$ is a switch prior of $P_t$. At those $t$ it is continuous by SC1 with direction $\rho G_{P_t'}$. For general endpoints in $\mathcal B$ we prove S1\*′, which is all that §1 of `BOUND4.md` uses.

**Corollary K ($K_M$ invariance, item D) [Proved, given the certified bounds].**
- For smooth $P\in\mathcal B$: PC with $\omega=p$ gives, on each type interval,
$$S(P)''=q\Pi_c''+(1-q)(-\kappa)\rho^2\big[D^2V[G_{P'},G_{P'}]+DV[G_{P''}]\big].$$
  $S(P)'$ is continuous at $\pm p_s$ (SC1 with direction $G_{P'}$). So $\operatorname{Lip}S(P)'\le$ the certified bound $1.443\times10^{-3}$.
- For general $P$: with $P^n$ as above, Theorem MV gives $\|S(P^n)-S(P)\|_X\le\theta_{\mathcal B}\|P^n-P\|_X\to0$. So $S(P^n)'\to S(P)'$ uniformly, and $\operatorname{Lip}S(P)'\le1.443\times10^{-3}<M$.
- The bisection for $M_{\min}$ uses the same bounds, so $\|\Pi^{*\prime\prime}\|\le1.1731\times10^{-3}$. Hypotheses (i)–(iv) of `BOUND4.md` §1 then hold, given §8.

## 8. What remains: S4 and S5

**S4 (floating-point accuracy) [Still sketched; Numerical support].**
- *Statement.* numpy's `exp`, `log`, `log1p` and `expm1` return results within relative error $4\times10^{-15}$ (about 18 ulp) of the true value on the arguments used by `b2_core`/`b3_core`.
- *Status.* This is a property of the numpy build (its SIMD kernels or the platform libm), not something a proof here can supply. `code/l_libm.py` compares numpy 2.5.3 with 60-digit mpmath on $7.35\times10^5$ log-uniform samples over the engine's ranges (7 ranges, $10^5$ array and $5\times10^3$ scalar evaluations each). The worst error is $0.719$ ulp (`l_libm.out`), a factor of 25 below the widening.
- *How to close it.* Either (i) cite the accuracy guarantee of the numpy/glibc kernels in use, or (ii) replace the four calls by `mpmath.iv` or by a correctly rounded library (CRlibm, CORE-MATH) in `b2_core`/`b3_core` and rerun the engine. Option (ii) is mechanical, at roughly 30–100 times the run time.

**S5 (the sliver $0<A_0<10^{-12}$) [Still sketched; gap isolated].**
- *Statement needed.* For anchored priors with anchor value $A_0\in(0,10^{-12})$, at bases in the $\delta$-ball, the four engine quantities that enter the anchored rows must satisfy
$$\mathrm{TV1}(2a,b)\le1487.2,\quad\mathrm{TV2}(1,b/2a)\le8595.8,\quad\mathrm{TV1}(a,b)\le790.35,\quad\mathrm{TV1}(\varepsilon_g,bM)\le0.19066 .$$
  These are $K=1.729$ times the certified values for $A_0\ge10^{-12}$ (`code/l_slack.py`, `l_slack_0.4.out`, [Certified arithmetic]). With such bounds the anchored row is $\le0.6616$, which is below the contraction cap $1-\eta/r=0.8502$, and the anchored invariance bound is $\le M$. The binding constraint is invariance.
- *What fails in the engine.* `b3_core.anchored_cell` builds its $y$-grid as $y=(A_{0a}/c_L)(e^s-1)$, and its analytic first cell has bounds proportional to $1/A_0$ and $1/A_0^2$ (variables `m1h`, `K12`), with $y_1\propto A_0$. So it needs $A_{0a}>0$, and covering $(0,10^{-12})$ would take infinitely many cells.
- *What is proved.* Lemma U gives an $A_0$-uniform bound on the first variation, $|\Delta\mu|\le N_{\max}$, and SC1 gives convergence of first variations as $A_0\downarrow0$. But the needed quantities are TV norms (test functions only bounded), and second and third variations. Uniform versions of these need two further estimates:
  - (i) a layer lemma: in the rescaled variable $\eta=y/A_0$, the variations of $(\lambda,\mu,\mu_{12})$ converge as $A_0\to0$ to those of a frozen-$\Dl$ problem, with explicit $O(A_0^{1/2})$ errors;
  - (ii) the cancellation, visible in the normalization identity of `BOUND3.md` Lemma 3, between $-\lambda'E/x^2$ and $\Phi_D\alpha E$ in the anchored analogue of (TZ.6). Each term is separately $\asymp\sqrt{A_0}/t$ as $t\to0$, and only their sum is integrable.
- *Evidence.* The certified sups are identical to 6 digits at $A_0=10^{-12},10^{-18},10^{-24}$ (`b4_anch_0.4.out`). The slack factor 1.73 is therefore large compared with the observed variation, which is zero to 6 digits.
- *Effect on the certificate.* None, if S5 holds with any $K\le1.729$. If it failed, only priors $p\in(p_s,p_s+O(10^{-12}))$ would be affected.

**Nothing else remains for item D.** (H1) proper (for `RESULT.md` Thm 7), $C_{21}$ at through-zero priors, and $f=0.95$ are outside this claim and unchanged.

## 9. Effect on the certificate

- No constant is wrong and no lemma is false. In particular, $C_W$, $\ell_1$, $T_{tz}$, $V_{12}$, $m(A,B)$, $e_1$ and the REF bounds used in `b4_x2.py` are all valid; REF's $2a\delta$ is conservative by a factor of 2.
- No `b*_` script needed rerunning. `b4_x2_0.4.out` stands: $\theta_{\mathcal B}\le0.6827305$; contraction $r_{\min}=1.2834514\times10^{-6}\le r=2.7191\times10^{-6}$; invariance $1.44213\times10^{-3}<2\times10^{-3}$; $M_{\min}\le1.17306\times10^{-3}$; verdict PASS.
- Status of `BOUND4.md` item D, previously [Certified, given §8], is now **[Certified, given S4 and S5]**.
- Results used as proved elsewhere:
  - `RESULT.md` Lemma 2(c) (F3) and Thm 3;
  - `BOUND2.md` Lemmas 1–5 (closed forms on the linear base) and its certificate;
  - `BOUND3.md` Lemma 3 and Proposition 4 (the engine);
  - `BOUND1.md` Lemma 6.2 and its certificate;
  - the interval library.

## 10. LaTeX for a supplement appendix

Paper notation: $\Dl$ as in the supplement, scaled units as in `BOUND4.md` §9 (the paper's $z,e,\Pi$ are twice these). The block assumes `\TV`, `\Lip`, `\E`, `\Dl` from the supplement preamble, and refers to `thm:exist-f04` of `BOUND4.md` §9.

```latex
\section{Analytic lemmas behind Theorem~\ref{thm:exist-f04}}\label{app:lemmas-f04}

Throughout, units are scaled ($z\in[-1,1]$), $x=2\lambda-1$, $b(\lambda)=(1-\lambda)/x$,
$\Phi=\Dl\,\Phi_D-\lambda$ with $\Phi_D=\lambda+b$, and $\Psi=\lambda\Delta$, so that $\Psi'=\Dl\,b(\lambda)$.
For $\Pi\in\mathcal B$ every prior has $\Dl\in[D_-,D_+]=[0.9362489,0.9362806]$ and $\Delta'\in[c_-,c_+]=[1-D_+,1-D_-]$.
We use: $\Phi_\lambda=-\Dl/x^2-(1-\Dl)\le-1$, $|\Phi_\lambda|-\Delta'=\Dl/x^2$, $\Phi_{\lambda D}=1-x^{-2}<0$,
$\Phi_{\lambda\lambda}=4\Dl/x^3$, $\operatorname{sign}\Phi=\operatorname{sign}(\lambda^*(\Dl)-\lambda)$, $x\Phi_D\le1$, $|x\Phi|\le\tfrac12$,
and $\E[e\mid z]=\tfrac45z$ (exchangeability of the five uniforms).

\begin{lemma}[Window operator]\label{lem:W}
For $F\in W^{2,\infty}$, $m\mapsto\E[F(e)\mid z=m]$ is $C^1$ on $[-1,1]$ and its derivative is Lipschitz with constant
$C_W\|F''\|_\infty$, $C_W=\max(C_{\rm int},\tfrac23)\le6.93$. For $|m|\ge0.6$ the constant is $\tfrac23$.
\end{lemma}
\begin{proof}
For $|m|\ge0.6$ the conditional law of $0.8-e$ (resp.\ $e+0.8$) is $4t^3dt$ scaled to $[0,1-|m|]$, so
$\partial_m\E[F\mid m]=\int_0^1F'(0.8-(1-m)t)4t^4dt$ for $m\ge0.6$, which is $\tfrac23\|F''\|$-Lipschitz. For $|m|\le0.6$,
$E=N/Z$ over the window $[m-0.2,m+0.2]$ gives the closed form of $E''$; subtracting from $F$ the affine function whose
slope is the midpoint of $F'$ on the window leaves $E''$ unchanged (since $\E[e\mid z]$ is affine) and gives
$|E''|\le C(m)\|F''\|$, enclosed by interval arithmetic. $E'$ is continuous at $|m|=0.6$, so the constants combine.
\end{proof}

\begin{lemma}[Path calculus]\label{lem:PC}
Let $\omega\mapsto(\Delta_\omega,\Dl_\omega)$ be a finite-dimensional family of fields whose $\omega$-derivatives up to
order $K$ are continuous in $(m,\omega)$. (a) If the fields are anchored and $C^K$ jointly near the anchor, $K=3$, then
$V(\omega)=\int\lambda_\omega\Delta_\omega f_z$ is $C^3$, differentiable under the integral, and the derivatives of
$\lambda$ vanish at the anchor. (b) If the fields are through-zero with $|\Dl'|\le L_D$, $K=2$, then $V$ is $C^2$, and
$\partial V$, $\partial^2V$ are given by the bounded solutions of the first and second variational equations.
In particular $D^2V$ and $D^3V$ are symmetric.
\end{lemma}
\begin{proof}
(a) Near the anchor, $y$ as a function of $x$ solves the regular equation $dy/dx=xA/(2x\Phi)$ with $x\Phi=\Dl/2+O(x)>0$,
so $y=x^2c_\omega(x)$ with $c\in C^K$, $c>0$; inverting $\xi=x\sqrt{c}$ gives $x=X(\sqrt y,\omega)$ with $X\in C^K$,
$X(0,\omega)=0$. Beyond, $\lambda_y=\Phi(\lambda,\Dl_\omega)/A_\omega$ is smooth in $(\lambda,\omega)$ and continuous in $y$;
classical parameter dependence applies. Derivatives of $\Psi$ are continuous on a compact set, so bounded.
(b) Approximate by solutions started at $m_0+\varepsilon$ from $\lambda^*(\Dl)$. Differences of solutions and of their
first and second $\omega$-derivatives decay like $(u_1/u)^g$, $g=\min(-\Phi_\lambda)/c_+>1$, so they converge uniformly away
from $m_0$; the limits are the bounded solutions. Symmetry follows from Schwarz's theorem.
\end{proof}

\begin{lemma}[Through-zero paths]\label{lem:TZ}
Let $\Dl\in[D_-,D_+]$, $|\Dl'|\le L_D$, $\Delta(m_0)=0$, and let $g,g',B_{lo},B_{hi},\Lambda_1$ be as in Table~\ref{tab:tz}.
(a) The through-zero path is the unique bounded solution, and $\lambda\in[\lambda^*(D_-),\lambda^*(D_+)]$.
(b) $|\lambda-\lambda^*(\Dl)|\le\Lambda_1L_D|m-m_0|/(1+g)$ and $|\lambda'|\le\ell_1=B_{hi}\Lambda_1L_D/((1+g)c_-)$.
(c) For $F\in C^1$, $\delta V[F]=\int F\,[-b f_z-(\lambda'/x^2)E+\Phi_D\alpha E]$, where $\alpha=\Dl/(x^2|\Delta|)$,
$E(t)=\int_t Q(t,m)f_z(m)\,dm$ and $Q=e^{-\int_t^m\alpha}$, both sides of $m_0$ in outward variables;
hence $\|T\|_{\TV}\le b_{hi}+\Phi_{D,hi}+2\ell_1/x_{lo}^2$.
(d) The bounded first variation satisfies $|\delta\lambda|\le m(A,B)=(\Phi_{D,hi}B+\ell_1A)/(c_-g)$ for $|F|\le A$, $|F'|\le B$,
and the second variation of $V$ is bounded by $V_{12}/\kappa$ with
$V_{12}=\kappa[2\sigma_r/(g'+1)+\sigma_s/g']$.
\end{lemma}
\begin{proof}
(a) Barriers at $\lambda^*(D_\pm)$ and $\operatorname{sign}\Phi=\operatorname{sign}(\lambda^*-\lambda)$; uniqueness by backward growth
$(u_1/u)^g$. (b) $\eta=\lambda-\lambda^*(\Dl)$ solves $\eta'=-B\eta/(uA)-\lambda^{*\prime}\Dl'$ with $B\ge B_{lo}$, $A\le c_+$,
so $(u^g|\eta|)'\le u^g\Lambda_1L_D$; then $\lambda'=-B\eta/(uA)$. (c) $v=\delta\Psi$ solves $v'=-\alpha(v-\lambda F)+b\,\delta\Dl$;
the bounded solution is $v=\lambda F-\int Q(\lambda'F+\Phi_DF')$; Fubini and one integration by parts ($E=0$ at $m_0$ since
$\int\alpha=\infty$) give the density, and $\int\alpha E=\int f_z$, $\int E\le\int|m-m_0|f_z\le2$.
(d) Comparison for $\Delta\mu'=\Phi_\lambda\mu-\Phi_DF'-\lambda'F$; the second variation $v_{12}$ solves
$v_{12}'=-\alpha v_{12}+\alpha(\mu_1F_2+\mu_2F_1)-(\mu_1\delta_2\Dl+\mu_2\delta_1\Dl)/x^2+4\Dl\mu_1\mu_2/x^3$ and
$Q\le(t/u)^{g'}$ integrates the $1/u$ source.
\end{proof}

\begin{lemma}[Envelopes, uniform first variation, switch]\label{lem:ENV}
(a) On anchored paths with $A_0\in[A_{0a},A_{0b}]$,
$\Lambda_{D_-}(\ln(1+c_+y/A_{0b}))\le\lambda(y)\le\Lambda_{D_+}(\ln(1+c_-y/A_{0a}))$.
(b) For $|F|\le A_F$, $|F'|\le B_F$: $|\Delta\,\delta\lambda|\le(\Delta_{\max}B_F+A_F/2)/D_-$, uniformly in $A_0$.
(c) $p\mapsto\Pi_u(p)$, $\mathcal U h(p)$ and $\Pi_u'(p)$ are continuous at the switch priors $\pm p_s$.
\end{lemma}
\begin{proof}
(a) The envelopes are super/sub-solutions because $\Phi$ increases in $D$ and $A_0+c_-y\le A\le A_0+c_+y$; since $\Phi$
decreases in $\lambda$, $\lambda-U$ is decreasing wherever positive, and both start at $\tfrac12$.
(b) $N=\Delta|\delta\lambda|$ satisfies $N'\le-\frac{\Dl}{x^2\Delta}(N-Q)$ with $Q\le x(\Delta B_F+A_F/2)/D_-$, $N(0)=0$.
(c) On $[y_1,2]$ differences of paths and of first variations contract at rate $1/\Delta$; their size at $y_1$ is
bounded by (a)--(b), and the factor $(y_1/y)^{1/c_+}$ with $1/c_+>1$ removes the initial layer as $y_1\to0$;
dominated convergence with the majorant (b).
\end{proof}

\begin{lemma}[Anchored rows]\label{lem:AN}
For $\|\Pi-\Pi_L\|_X\le\delta$, $H_\delta=\Delta_\Pi-\mathrm{ref}$ obeys $|H_\delta|\le a\delta$, $|H_\delta'|\le b\delta$, and
$|\langle DT_\Delta[1],F\rangle|\le\frac{AN_3+BN_2}{1-D_L}+2a\delta\,\mathrm{TV2}(1,\tfrac{b}{2a})A$.
\end{lemma}
\begin{proof}
$W_p$ maps odd $\varphi$ with $\|\varphi'\|\le\delta$ to $|W_p\varphi|\le\bar P\delta$, $|\partial_mW_p\varphi|\le s\rho\delta$;
in the shifted case $H_\delta(\mathrm{anchor})=0$ and $b=a/2$. Then the mean value along
$\mathrm{ref}+\tau H_\delta$ (Lemma~\ref{lem:PC}), symmetry, and $DT_{\rm ref}[1]=-\partial_{m_0}T/(1-D_L)$ with the
identity $\langle\partial_{m_0}T,F\rangle=F(1)\partial_{m_0}T-\int\partial_{m_0}\mathcal K\,F_w$.
\end{proof}

\begin{theorem}[Mean-value inequality on $\mathcal B$]\label{thm:MV}
For $\Pi_0,\Pi_1\in\mathcal B$, $\Lip\big(S_q(\Pi_1)-S_q(\Pi_0)\big)\le\theta_{\mathcal B}\|\Pi_1'-\Pi_0'\|_\infty$, where
$\theta_{\mathcal B}\le0.683$ bounds the slope formula at every prior of every $\Pi\in\mathcal B$. Moreover
$\Lip S_q(\Pi)'\le1.45\cdot10^{-3}$ on $\mathcal B$.
\end{theorem}
\begin{proof}
For smooth endpoints, $Y(t,p)=S_q(\Pi_t)(p)$ is continuous in $t$ and $C^1$ off at most two $t$ with
$\partial_tY=(\mathcal D(\Pi_t)h)(p)$; for each $t$, $p\mapsto\partial_tY$ is $C^1$ off $\pm p_s$, continuous there, with slope
at most $\theta_{\mathcal B}\|h'\|$ (Lemmas~\ref{lem:PC}--\ref{lem:AN}). Integrate in $t$, then in $p$. General
endpoints: $\Pi^n=\hat\Pi_n+(1-\epsilon_n)(\Pi_{\rm m}-\hat\Pi_n)\in\mathcal B\cap C^\infty$ (dilation and mollification)
converges to $\Pi$ in $X$, $S_q$ is continuous pointwise, and Lipschitz constants are lower semicontinuous.
\end{proof}

\begin{remark}
Two inputs are not proved here: the accuracy of the floating-point \texttt{exp}, \texttt{log}, \texttt{log1p},
\texttt{expm1} (widened by $4\cdot10^{-15}$; observed error $\le0.72$ ulp), and the anchored bounds for anchor values
$A_0\in(0,10^{-12})$, which are needed only within a factor $1.73$ of their certified values for $A_0\ge10^{-12}$ and are
numerically constant down to $A_0=10^{-24}$.
\end{remark}
```

Table `tab:tz` (to accompany Lemma `lem:TZ`): $g=19.698$, $g'=18.698$, $B_{lo}=1.25580$, $B_{hi}=1.25595$, $\Lambda_1=0.81362$, $\Phi_{D,hi}=1.00731$, $b_{hi}=0.064217$, $x_{lo}=0.886184$, $L_D=0.034290$, $\ell_1=0.026568$, $T_{tz}=1.13919$.

## 11. Reproduction

```
cd gap-eq/code
python3 -I l_tz.py              # ~6 s,  writes l_tz.out       [Numerical] TZ1(b), (TZ.6), T_tz, V12 checks
python3 -I l_libm.py 100000     # ~16 s, writes l_libm.out     [Numerical] S4 support (pass N = samples)
python3 -I l_slack.py 0.4       # ~1 s,  writes l_slack_0.4.out [Certified arithmetic] S5 budget; executes the
                                #        assembly part of b4_x2.py read-only (it writes nothing of b4_x2's)
```
The certified inputs are unchanged: `b4_cw.out`, `b4_anch_0.4.out/.json`, `b4_x2_0.4.out`, `b2_cert_0.4.out` and `b3_nk2.out`.
