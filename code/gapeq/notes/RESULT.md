# The gap problem: stationary equilibria with D1 stage play at every prior for $q\in[q_M,\bar q)$

> Conjecture 1 of this note is settled at f = 0.4, at f = 0.6 and on the branch from q_M by the companion (`prop:gapB`, `prop:gapB06`, `prop:gapBqM`); elsewhere it is open.

Code: `gap-eq/code/` (numpy/scipy/sympy only; every script writes a `.out` file next to it). The paper files and `gauss-limit/` were read, not edited. "Proved" means a complete proof is given here; "conditional" means proved given hypotheses that are stated and not proved; "numerical" means computed in floating point, not certified.

## Summary

1. **Construction.** The unknown is the odd expected-inflation function $\Pi(p)$; $X$ is eliminated by the Phillips-curve identity. At every prior the stage game is the non-linear game of Theorem N with fields $\Delta_p,\Dl_p$ computed from $\Pi$. Stage play is the through-zero $c_+$ curve, or the boundary-anchored Riley branch where $\Delta_p$ has no zero on the type interval. The fixed-point map is $S(\Pi)=q\Pi_c[\Pi]+(1-q)\Pi_u[\Pi]$.
2. **Reduction [Proved].** With prior-dependent continuation, the period game is *not* $G(B,C,a)$ with prior-dependent constants: $H_p,G_p$ are affine in $m$ only where $\Pi$ and $X$ are affine on the window $\rho(p+[-s,s])$. The code never forms $B$ or $C$. It works with $\Delta_p$ and $\Dl_p$ directly, and on the linear branch these reduce to $(1-D)(m-\delta)$ and $D$.
3. **Verification theorem [Proved].** Every fixed point of $S$ at which Assumption NL holds at every reachable prior is an exact stationary MPBE with D1 stage play at every prior, and no hike in it backfires. The slope test of Corollary D3 extends to any number of uniform components: $-s\psis/(1-s)<\Pi'<\psis$ and $(1+\sigma\kappa)\Pi'\ge\beta\rho\,\E\Pi'(\rho(p+e))$. NL is open around the linear branch, with an explicit Lipschitz radius.
4. **One step of $S$ at the linear profile ("Lemma 4") [Proved, closed form].** $S(\psi p)=\psi p$ exactly at good priors. At bad priors, D1 inflation is strictly below linear-play inflation at every type, through an explicit share $\lambda=\Lambda(\ln\frac{\delta-z}{\delta-1})$. The defect $S(\psi p)-\psi p<0$ has a closed form, an explicit bound $O(\ell^{\gamma_0})$, a sup norm and a slope that both $\to0$ as $q\downarrow q_M$, and a non-zero $n\to\infty$ limit in scaled units.
5. **A D1-everywhere profile [Proved].** Playing Theorem N against the linear forecasts gives exact D1 stage play at every prior. The public's forecasts are then exact at good priors and too high at bad priors, which have stationary mass $\le2e^{-c(D)n}$. This is the counterpart of the prior note's Prop. 4, which is forecast-consistent but fails D1 there.
6. **Local existence above $q_M$ [Conditional].** If $S$ is $C^1$ near $(q_M,\psi_Mp)$ in $C^1$ and $1\notin\sigma(D_\Pi S)$ there, then for some $\varepsilon>0$ an exact MPBE with D1 stage play at every prior exists for every $q\in[q_M,q_M+\varepsilon)$. We do not prove the $C^1$ hypothesis. The discretized map supports the second hypothesis: at $q_M$, the leading eigenvalue of its Jacobian is the linear-direction value $g'(\psi_M)$ ($0.667$ and $0.528$), and $\|(I-J)^{-1}\|_\infty\approx4.4$–$4.7$.
7. **Numerical existence across the gap.** We solve at $(s,\rho,a)=(0.5,0.8,1)$ and $(0.8,0.5,1)$, at $f\in\{0.1,0.4,0.7,0.95\}$ (with $f$ measured to $\bar q$), for $n=2$–$200$ and the formal $n=\infty$ limit. Residuals are $\le10^{-11}$ at the nodes and $\le1.6\times10^{-8}$ between nodes, and grid refinement moves the solution by $\le2.6\times10^{-7}$. NL holds at every tested prior and type with margins: $\max\Dl\le0.9941$, $\min G'\ge0.036$. A brute-force test of IC and D1 at 72 priors finds gains $\le3\times10^{-15}$, apart from an $n=2$ kink artifact ($1.8\times10^{-5}\to2.7\times10^{-6}$ under refinement).
8. **Structure [Numerical].** Picard iteration from $\psi p$ converges monotonically (ratio $0.63$–$0.89$). The spectral radius of the discretized Jacobian is $0.63$–$0.90$, and the float Kantorovich number is $h\le2.7\times10^{-9}$. The Jacobian has about 30% negative entries, so an order-preserving (Tarski) argument in the pointwise order is not available.
9. **Above $\bar q$.** At finite $n$, D1 fixed points with NL continue past the top of the folded branch. The limit is $f=1.1$ at $n=2$, $1.05$ at $n=10$ and $n=50$, and $f\in[1.02,1.05)$ at $n=100$ and $n=200$; this is not a hard failure at $f>1$. In the $n=\infty$ limit model the linearization at $p=0$ is the linear fixed-point equation. So no $C^1$ solution there can satisfy NL above $\bar q$, and the apparent limit-model solutions at $f=1.01$–$1.02$ disappear under grid refinement. The finite-$n$ solutions at $f=1.02$ ($n=50,200$) do not change under the same refinement.
10. **Open.** An exact equilibrium of the continuous model at any $q\in(q_M,\bar q)$ is numerical only. A certificate is feasible for a piecewise-linear discretization $M_N$ with $n$ components (mpmath `iv`, as in the paper's `code/project/r13_*`). For the continuous model it needs interval enclosures of the first and second variations of the $\lambda$ paths, which neither the paper nor this note has.

---

## 0. Setup, units and notation

We use Assumption LRb with $n_1=sn$ and $n_2=(1-s)n$ components $wU[-1,1]$. The model is homogeneous of degree one, so we work in **scaled units** $M=n_1w/s=1$. Types are $z\in I=[-1,1]$, $e\in[-s,s]$, $\nu\in[-(1-s),1-s]$, and reachable priors satisfy $|p|<\bar P=\rho s/(1-\rho)$; slopes are unchanged. We write $f_z$ for the type density. The *window operator* is $W_pF(m)=\E[F(\rho(p+e))\mid z=m]$, and $(\mathcal AF)(p)=\E F(\rho(p+e))$, so that $\Pib=\mathcal A\Pi$.

Throughout, $\beta=0.99$, $\kappa=0.1$, $\sigma=1$ and $\psis=\kappa(1-s)/(s\beta\rho)$.

On the linear branch, $D\in(s,1)$ is a zero of $\cG(q,\cdot)$ on the conventional root, with $\psi=\kappa(D/s-1)/(\beta\rho)$, $R=(u_+-D)/(1-D)$, $k=(D-s)/(s(1-D))$, $\delta(p)=kp$, $p_{\rm bad}=(1-D)s/(D-s)$, and $\lambda_{\max}:=\delta(\bar P)=\rho(D-s)/((1-\rho)(1-D))$. We have $\lambda_{\max}\le1$ iff $D\le D_M$.

We measure position in the gap by $q=q_M+f(\bar q-q_M)$. Here $\bar q=\max_{[s,1)}q(D)$ is the top of the conventional branch. The paper instead uses $f$ relative to $q^*$. At $(0.8,0.5,1)$ the two agree ($\bar q=q^*$). At $(0.5,0.8,1)$ the branch folds ($q^*=0.20031<\bar q=0.21147$), and our $f=0.95$ ($q=0.2055$) lies in the folded part $(q^*,\bar q)$; it is $f=1.048$ in the paper's units.

---

## 1. The construction

### 1.1 Stage game at a prior with non-linear continuation

Fix continuation functions $(\Pi,X)$. The period problem is static: publication makes $p_{t+1}$ independent of $i_t$ (Theorem A, Step 1). With $r=\sigma i-p$, the unconstrained loss is \eqref{eq:NLloss}, $L=(H_p(m)-r)^2+a(z+G_p(m)-r)^2$, where by Assumption LR
$$H_p(m)=sm+G_p(m)+\tfrac\beta\kappa W_p\Pi(m),\qquad G_p(m)=W_p(X+\sigma\Pi)(m).$$
Hence
$$\Delta_p(m)=m+G_p-H_p=(1-s)m-\tfrac\beta\kappa W_p\Pi(m),\qquad \Dl_p(m)=H_p'-G_p'=s+\tfrac\beta\kappa\,\partial_mW_p\Pi(m).$$
$\Delta_p$ and $\Dl_p$ depend on $\Pi$ only; $X$ enters only through $G_p'$, that is, through the sign condition $G'\ge0$ of Assumption NL.

**Stage play (Theorem N).** Assume NL at $p$. Then $\Delta_p$ is strictly increasing, and there are three cases.
- If $\Delta_p\ge0$ on $I$, play is anchored at $\mathrm{lo}$ (Riley branch from $(\mathrm{lo},\rFI(\mathrm{lo}))$, that is $\lambda(\mathrm{lo})=a/(1+a)$).
- If $\Delta_p\le0$ on $I$, play is anchored at $\mathrm{hi}$ ("anchored-hi").
- Otherwise play is through-zero at $m_0$, on the two $c_+$ curves with $\lambda(m_0)=\lambda^*(\Dl(m_0))$.

Along each path, $\Delta\lambda'=\Phi(\lambda,\Dl)$ (S-Prop. Lambda). Inflation is $P=-\lambda\Delta$ (Prop. P), and the target gap is $Q=(1-\lambda)\Delta$.

**Switch point.** On the linear branch $m_0=\delta(p)$, and play is anchored iff $|p|\ge p_{\rm bad}$. In the computed fixed points the switch $p_s$ lies just above $p_{\rm bad}$:

| point | $p_s$ | $p_{\rm bad}$ |
|---|---|---|
| $(0.5,0.8,1)$, $f=0.95$ | $0.2175$ | $0.2103$ |
| $(0.5,0.8,1)$, $f=0.7$ | $0.5125$ | $0.5108$ |
| $(0.8,0.5,1)$, $f=0.95$ | $0.0250$ | $0.0243$ |

(`r2_refine_n.out`)

### 1.2 The fixed-point map

$$S(\Pi)=q\,\Pi_c[\Pi]+(1-q)\,\Pi_u[\Pi],\qquad \Pi_c=(1+\beta+\sigma\kappa)\mathcal A\Pi-\beta\mathcal A^2\Pi+\kappa p,\qquad \Pi_u(p)=-\kappa\!\int_I\lambda_p\Delta_p\,f_z .$$
$\Pi_c$ is the constrained block with $X=(\Pi-\beta\mathcal A\Pi)/\kappa$ substituted (Prop. PC). $S$ commutes with $\Pi\mapsto-\Pi(-\cdot)$ (S-Lemma Reflection), so we work on odd $\Pi$.

### 1.3 Does the reduction to $G(B,C,a)$ survive prior-dependent coefficients?

**Proposition 1 [Proved].**
(a) At prior $p$ the stage game is $G(B,C,a)$ up to a shift of $(z,m,r)$ iff $H_p$ and $G_p$ are affine in $m$ on $I$. This holds when $\Pi$ and $X$ are affine on the window $J_p=\rho(p+[-s,s])$. Then $B,C$ are given by \eqref{eq:coeffs} with $(\psi,\chi)$ replaced by the slopes of $(\Pi,X)$ on $J_p$, and the zero $m_0$ of $\Delta_p$ is the shift $\delta$ of Prop. reduction.
(b) For a non-linear $\Pi$ there are in general no constant coefficients. The local coefficients are $B_\ell=H_p'(m)$, $C_\ell=G_p'(m)$ and $\Dl=B_\ell-C_\ell$, and they vary with the type. Assumption NL is the requirement that the local coefficients satisfy, at every type, the conditions $C\ge0$ and $0<D<1$ under which the linear theory selects $c_+$.
(c) On the linear branch ($\Pi=\psi p$), $\Delta_p(m)=(1-D)(m-\delta(p))$ and $\Dl\equiv D$.

*Proof.* By Assumption LR, $W_p$ maps affine functions to affine functions: $W_p(\alpha y+\gamma)(m)=\alpha\rho(p+sm)+\gamma$. This gives (a) and (c); the identification of $B,C$ is the computation in the proof of Prop. reduction with $\psi,\chi$ local. For (b), $H_p'$ and $G_p'$ are the slopes that enter the local IC equation in place of $B,C$ (Section nonlinear). $\square$

**How the code handles it** (`gapmodel.py`).
- It never forms $B$ or $C$, and does not shift coordinates.
- At each prior it evaluates $W_p\Pi$ and $\partial_mW_p\Pi$ on an 801-point $m$-grid. It uses composite Gauss–Legendre quadrature on the support of $e\mid z=m$, split at the knots of both B-spline densities, with an *analytic* $m$-derivative (density derivative plus moving-endpoint terms for $n_2=1$) and the point-mass limit at $m=\pm1$. `r0_lemmas.out` (2) checks $\E[e\mid m]=sm$ and $\partial_m\E[e\mid m]=s$ to $\le2\times10^{-12}$.
- $m_0$ is found by linear interpolation, and the kind of path (through-zero or anchored) by the signs of $\Delta_p(\pm1)$.
- The $\lambda$ equation is integrated by the implicit midpoint rule in arc length, with a geometric grid near the start; this handles the $\sqrt t$ lift-off from $a/(1+a)$.
- $\Pi_u$ is a trapezoid sum of $-\kappa\lambda\Delta f_z$ along both paths, $\mathcal A$ is Gauss–Legendre on $e$'s density, and $\Pi$ is an odd cubic spline on 41 nodes of $[0,\bar P]$.
- NL is checked with $G'=\partial_mW_p(X+\sigma\Pi)$ and $X$ from Prop. PC.
- One detail is not exact: when $\Dl$ jumps at $m_0$ (only $n=2$, $m_0=0$, $p\neq0$), the code uses the interpolated $\Dl(m_0)$ rather than the two one-sided slopes $c_+^\pm$ of Theorem N(c). This affects a null set of priors.

---

## 2. Proved results

### 2.1 Conditional laws

**Lemma 2 [Proved].** For sums of uniforms (indeed for independent $e,\nu$ with log-concave densities):
(a) $\E[e\mid z=m]=sm$;
(b) $m\mapsto\Pr(e>x\mid z=m)$ is nondecreasing for every $x$;
(c) for Lipschitz $F$ and every $m$, using one-sided derivatives at the finitely many kinks,
$$s\inf F'\le\partial_m\E[F(e)\mid z=m]\le s\sup F'.$$

*Proof.* (a) holds by exchangeability (prior note, Thm 1(a)). (b) is Efron's theorem: if $e$ and $\nu$ are independent with log-concave densities, the law of $e$ given $e+\nu=m$ increases in $m$ in the likelihood-ratio order, hence stochastically. Sums of uniforms have log-concave (B-spline) densities.

(c) Write $\E[F(e)\mid m]=F(-s)+\int_{-s}^{s}F'(x)\Pr(e>x\mid m)\,dx$. The map $m\mapsto\Pr(e>x\mid m)$ is piecewise smooth, so
$$\partial_m\E[F\mid m]=\int F'(x)\,w_m(x)\,dx,\qquad w_m=\partial_m\Pr(e>\cdot\mid m)\ge0 \text{ by (b)},\qquad \int w_m=\partial_m\E[e\mid m]=s \text{ by (a)}.\ \square$$

Numerically (`r0_lemmas.out` (3)): $\min\partial_m\Pr(e>x\mid m)\ge-4\times10^{-13}$, and the bound in (c) holds for 20 random piecewise-linear $F$ at six values of $(s,n_1,n_2)$ up to $3\times10^{-13}$.

**Corollary 2' (Condition D3 for $n$ components) [Proved].** Since $\beta\rho s/\kappa=(1-s)/\psis$, Lemma 2(c) with $F=\Pi(\rho(p+\cdot))$ gives
$$\Dl_p(m)\in\Big[s+(1-s)\tfrac{\inf_{J_p}\Pi'}{\psis},\ s+(1-s)\tfrac{\sup_{J_p}\Pi'}{\psis}\Big].$$
So (S1) holds at every prior and type if $-s\psis/(1-s)<\Pi'<\psis$ on $[-\bar P,\bar P]$. At $s=\frac12$ this is Corollary D3(i)–(ii).

By Lemma 2(b), $W_p$ maps nondecreasing $F$ to nondecreasing functions. With $(X+\sigma\Pi)'=((1+\sigma\kappa)\Pi'-\beta\rho\,\E\Pi'(\rho(p+e)))/\kappa$, this gives (S2) under D3(iii). So the paper's open item 5 ("Corollary D3 uses uniform components") is settled for sums of any number of uniform components, and for any log-concave component law.

### 2.2 Verification

**Theorem 3 (verification) [Proved].** Let $\Pi$ be odd and Lipschitz on $[-\bar P,\bar P]$, and let $X:=(\Pi-\beta\mathcal A\Pi)/\kappa$. Suppose:
- (R) for every reachable $p$, $H_p$ and $G_p$ are continuous on $I$ and $C^1$ on the pieces of a finite partition;
- (NL) at every reachable $p$, Assumption NL holds;
- (FP) $\Pi=S(\Pi)$.

Let $\Sigma$ be the stationary Markov profile that plays, in every unconstrained period with prior $p$, the D1 play of Theorem N(b)/(c) for $(H_p,G_p)$, with D1 beliefs off path; constrained periods pass through. Then:
1. $\Sigma$ is a stationary MPBE.
2. Its stage play satisfies D1 at every reachable prior and is the unique D1 play among continuous increasing separating profiles.
3. $\E[\pi\mid p]=\Pi(p)$ and $\E[x\mid p]=X(p)$.
4. In every unconstrained period every policy shock lowers inflation.

*Proof.*
- Step 1 (static period problem): as in Theorem A, Step 1.
- Step 2 (stage play): given $(\Pi,X)$, the period game is \eqref{eq:NLloss} with $(H_p,G_p)$ (Section 1.1). Under (R) and (NL), Theorem N(b)–(d) gives a PBE satisfying D1, unique in the stated class, that never backfires.
- Step 3 (consistency of inflation): Prop. P gives $P=-\lambda\Delta$, so $\Pi_u=\kappa\E[P]=-\kappa\E[\lambda\Delta]$, which is the second term of $S$. Prop. PC gives $\Pi_c=\beta\mathcal A\Pi+\kappa X_c$ with $X_c=\mathcal AX+\sigma\mathcal A\Pi+p$, and inserting $X$ gives the first term. So (FP) says $\E[\pi\mid p]=\Pi(p)$.
- Step 4 (consistency of output): $X_u=\E[Q-\nu]=\E[(1-\lambda)\Delta]$, so $\Pi_u-\kappa X_u=-\kappa\E[\Delta_p(z)]=\beta\,\E[W_p\Pi(z)]=\beta\mathcal A\Pi$, using $\E z=0$ and iterated expectations. Also $\Pi_c-\kappa X_c=\beta\mathcal A\Pi$. Mixing gives $qX_c+(1-q)X_u=(\Pi-\beta\mathcal A\Pi)/\kappa=X$.
- Step 5 (no backfire): Theorem N(a)–(c). $\square$

Hypothesis (R) is the regularity hypothesis of Corollary thm:D. For B-spline conditional densities and $\Pi\in C^1$ on pieces it holds, with the partition at the knots and the window crossings; it is satisfied by every spline fixed point we compute.

**Lemma 4 (NL is open around the linear branch) [Proved].** Let $D\in(s,1)$ be on the conventional branch, $\Pi=\psi p+h$, and $\epsilon=\|h'\|_\infty$. Then, at every prior and type,
$$|\Dl_p-D|\le\frac{(1-s)\,\epsilon}{\psis},\qquad G_p'\ \ge\ C-\frac{s\rho(1+\sigma\kappa+\beta\rho)}{\kappa}\,\epsilon,\qquad C=s\rho\psi\Big(\frac{1-\beta\rho}{\kappa}+\sigma\Big)>0 .$$
Hence NL holds at every prior if
$$\epsilon<r_{NL}(D):=\min\Big\{\frac{\psis\min(D,1-D)}{1-s},\ \frac{\psi(1-\beta\rho+\sigma\kappa)}{1+\sigma\kappa+\beta\rho}\Big\}.$$

*Proof.*
- At $h=0$: $\Dl\equiv D$, and $G'\equiv s\rho(\chi+\sigma\psi)=C$ with $\chi=\psi(1-\beta\rho)/\kappa$ (Lemma C). The terms are linear in $h$.
- $\Dl$: Lemma 2(c) with $F=h(\rho(p+\cdot))$ bounds $|\partial_mW_ph|\le s\rho\epsilon$.
- $G'$: Lemma 2(c) applied to $((1+\sigma\kappa)h-\beta\mathcal Ah)/\kappa$, whose slope is at most $(1+\sigma\kappa+\beta\rho)\epsilon/\kappa$.
- $r_{NL}$: substitute $C$. $\square$

At $(0.5,0.8,1)$, $f=0.4$: $r_{NL}=0.056\psis$, and the computed fixed point has $\|h'\|_\infty=0.007\psis$. So Lemma 4 alone certifies NL *given* the fixed point. At $f=0.95$, $\|h'\|_\infty=0.166\psis>r_{NL}=0.115\psis$, so NL must be checked directly.

### 2.3 One step of $S$ at the linear profile (Lemma 4 of `r0`, in closed form)

Let $\lambda_0=a/(1+a)$ and $N(x)=aD(1-x)-x(1-D)((1+a)x-a)=((1+a)x-a)\,\Phi(x,D)$. $N$ is concave with roots $\lambda_2<\lambda_0<R$, and $N(\lambda_0)=aD/(1+a)>0$. Define
$$t(\lambda)=(1-D)\int_{\lambda_0}^{\lambda}\frac{(1+a)x-a}{N(x)}\,dx=-\frac{1}{1+a}\Big[\alpha\ln\Big|\frac{\lambda-R}{\lambda_0-R}\Big|+\alpha_2\ln\Big|\frac{\lambda-\lambda_2}{\lambda_0-\lambda_2}\Big|\Big],$$
with $\alpha=\frac{(1+a)R-a}{R-\lambda_2}$ and $\alpha_2=\frac{(1+a)\lambda_2-a}{\lambda_2-R}$. $t$ is a strictly increasing bijection $[\lambda_0,R)\to[0,\infty)$, and $\Lambda:=t^{-1}$.

Also let $\gamma_0=\min(1,a)/(1-D)$ and $\ell(p)=\delta(p)-1$.

**Theorem 5 [Proved].** Let $D\in(s,1)$ be a zero of $\cG(q,\cdot)$ on the conventional root and $\Pi_L=\psi p$.
- (a) *Good priors.* For $|p|\le p_{\rm bad}$, $S(\Pi_L)(p)=\psi p$.
- (b) *Bad priors: play.* For $p>p_{\rm bad}$, play is anchored at $\mathrm{hi}$, and the inflation share of type $z$ is
$$\lambda(z)=\Lambda\Big(\ln\frac{\delta-z}{\delta-1}\Big)\in[\lambda_0,R).$$
D1 inflation $P_{D1}(z)=(1-D)(\delta-z)\lambda(z)$ is strictly below linear-play inflation $P_{\rm lin}(z)=(1-D)(\delta-z)R$ at every type. The case $p<-p_{\rm bad}$ is the mirror image.
- (c) *Defect.* For $p>p_{\rm bad}$,
$$d(p):=S(\Pi_L)(p)-\psi p=-(1-q)\,\kappa(1-D)\,\E_z\Big[\Big(R-\Lambda\big(\ln\tfrac{\delta-z}{\delta-1}\big)\Big)(\delta-z)\Big]<0 .$$
- (d) *Bounds.* $R-\Lambda(t)\le(R-\lambda_0)e^{-\gamma_0t}$, so
$$0<-d(p)\le(1-q)\kappa(1-D)(R-\lambda_0)\,\ell^{\gamma_0}\,\E_z\big[(\delta-z)^{1-\gamma_0}\big],$$
and, if $\gamma_0\ge1$, $-d(p)\le(1-q)\kappa(1-D)(R-\lambda_0)\,\ell(p)$. When the type density vanishes like $(1-z)^{n-1}$ at the edge (sums of $n$ uniforms), $-d=O(\ell^{\min(\gamma_0,n+1)})$, with a logarithm at equality.
- (e) *Vanishing at $q_M$.* $\sup_p|d|\le(1-q)\kappa(1-D)(R-\lambda_0)(\lambda_{\max}-1)_+\to0$ as $q\downarrow q_M$, and $d\equiv0$ at $q=q_M$. If $\gamma_0>1$ and $f_z$ is bounded ($n\ge2$), $d$ is $C^1$ on the bad set with $\sup|d'|=O\big((\lambda_{\max}-1)^{\min(1,\gamma_0-1)}\big)$, with a logarithm at $\gamma_0=2$. So $\|S(\Pi_L)-\Pi_L\|_{C^1}\to0$ as $q\downarrow q_M$.
- (f) *Large $n$.* In scaled units, as $n\to\infty$,
$$d(p)\to-(1-q)\kappa(1-D)\big(R-\Lambda(\ln\tfrac{\delta}{\delta-1})\big)\delta\neq0$$
for $p>p_{\rm bad}$, while the stationary mass of $\{|p|>p_{\rm bad}\}$ is $\le2e^{-c(D)n}$ (prior note, Thm 2).

*Proof.*
- (a) By Prop. 1(c) the stage game is $G(B,C,a)$ in shifted coordinates with $|\delta|\le1$, $\Dl\equiv D\in(0,1)$ and $C\ge0$ (Lemma C).
  - Case $|\delta|<1$ (through-zero at $m_0=\delta$): $\Phi(R,D)=0$ (sympy, `r0` (1a)). So the constant $\lambda\equiv R=\lambda^*(D)$ solves the $\lambda$ equation, and it is the $c_+$ curve: these are the rays $r'=c_+z'$ (Theorem N(c) with affine data; prior note, Thm 5). Then $P=-R\Delta$ and $\Pi_u=-\kappa R\,\E\Delta=\kappa R(1-D)\delta=\beta\rho R\psi p=\psi_up$, using $\kappa(1-D)k=\kappa(D-s)/s=\beta\rho\psi$.
  - Case $|\delta|=1$: Lemma BF gives the same linear play.
  - Constrained part: it is affine, $\Pi_c[\Pi_L]=\psi_cp$ with $\psi_c=(1+\beta+\sigma\kappa)\rho\psi-\beta\rho^2\psi+\kappa=\kappa A+\beta\rho\psi$ (Prop. reduction).
  - So $S(\Pi_L)(p)=(q\psi_c+(1-q)\psi_u)p=\psi p$, because $\cG(q,D)=(1-q\rho)[\psi-q\psi_c-(1-q)\psi_u]=0$.
- (b) $\delta>1$, so $\Delta=(1-D)(m-\delta)<0$ on $I$ and Theorem N(b) (mirror) anchors at $\mathrm{hi}=1$ with $\lambda(1)=\lambda_0$. This is the Riley branch of Theorem R in shifted coordinates, since $\mathrm{hi}'=1-\delta<0$.
  - Change of variable: put $t=\ln((\delta-m)/(\delta-1))$. Then $dt/dm=-1/(\delta-m)$ and $\Delta=-(1-D)(\delta-m)$, so $\Delta\lambda'=\Phi$ becomes $d\lambda/dt=\Phi(\lambda,D)/(1-D)$, an autonomous equation with $\lambda(0)=\lambda_0$.
  - $\Phi=N/((1+a)\lambda-a)$ is singular at $\lambda_0$, but for $\lambda>\lambda_0$, $dt/d\lambda=(1-D)((1+a)\lambda-a)/N(\lambda)$ is finite and positive on $(\lambda_0,R)$. So every solution in the band is $t=t(\lambda)$, and $\lambda=\Lambda(t)$ is unique.
  - Range of $\Lambda$: the integrand $\sim1/(R-x)$ at $R$, so $t\to\infty$ and $\Lambda<R$. The partial fractions are elementary; `r5` (i) matches them against quadrature to $2\times10^{-13}$.
  - Inflation: $P=-\lambda\Delta=(1-D)(\delta-z)\lambda<(1-D)(\delta-z)R=-R\Delta$. On the right is the linear conventional play, since $-R\Delta=(D-u_+)(z-\delta)$.
- (c) $d=(1-q)(\Pi_u-\psi_up)$, because the constrained part is exact. Insert (b) and $\psi_up=-\kappa R\,\E\Delta$.
- (d) For $\lambda\in(\lambda_0,1)$ and $D\in[0,1]$, $\Phi_\lambda=-aD/((1+a)\lambda-a)^2-(1-D)\le-\min(1,a)$ (S-Prop. Lambda). So $\frac{d}{dt}(R-\Lambda)=(\Phi(R)-\Phi(\Lambda))/(1-D)\le-\gamma_0(R-\Lambda)$, and Grönwall gives the first bound.
  - With $y=(\delta-z)/(\delta-1)\ge1$ this reads $(R-\lambda)(\delta-z)\le(R-\lambda_0)\ell^{\gamma_0}(\delta-z)^{1-\gamma_0}$.
  - If $\gamma_0\ge1$: $(\delta-z)^{1-\gamma_0}\le\ell^{1-\gamma_0}$.
  - Asymptotic: put $y=1-z$ and $y=\ell u$; then $\E[(\ell+1-z)^{1-\gamma_0}]\le c_n\ell^{n+1-\gamma_0}\int_0^{2/\ell}(1+u)^{1-\gamma_0}u^{n-1}du$. The integral is $O(1)$ if $\gamma_0>n+1$ and $O(\ell^{\gamma_0-n-1})$ if $\gamma_0<n+1$.
- (e) The sup-norm bound: $\ell(p)\le\lambda_{\max}-1$, and $\lambda_{\max}\downarrow1$ as $D\downarrow D_M$. $D$ depends continuously on $q$ near $q_M$ because $q(\cdot)$ is increasing there (prior note, Table 1). For the slope, differentiate under the integral in $\delta$:
$$\partial_\delta\big[(R-\Lambda(t))(\delta-z)\big]=(R-\Lambda)+\Lambda'(t)\,\frac{(1-z)}{\delta-1},\qquad \partial_\delta t=-\frac{1-z}{(\delta-z)(\delta-1)} .$$
  - First term: $\E(R-\Lambda)\le(R-\lambda_0)\|f_z\|_\infty\,\ell\int_0^\infty(1+u)^{-\gamma_0}du=O(\ell)$.
  - Second term, small $u$: on $u\le1$, $\int\Lambda'dt\le R-\lambda_0$ controls the $\sqrt t$ singularity of $\Lambda'$ at $0$, and gives $O(\ell)$.
  - Second term, large $u$: on $u\ge1$, $\Lambda'\le K_1(R-\lambda_0)e^{-\gamma_0t}/(1-D)$, with $K_1=\sup|\Phi_\lambda|$ on $[\Lambda(\ln2),R]$. This gives $\|f_z\|_\infty\ell\int_1^{2/\ell}(1+u)^{1-\gamma_0}du=O(\ell^{\min(1,\gamma_0-1)})$.
  - The factor $k$ from $\delta=kp$ is bounded.
- (f) In scaled units the type law tends to the point mass at $0$, and the integrand is bounded and continuous in $z$ on $I$ for $\delta>1$. $\square$

**[Numerical check]** (`r5_lemma4_closed.out`).
- (ii) The closed form agrees with the solver's $\Pi_u$ at 12 bad priors: the relative difference is $6\times10^{-6}$ to $7\times10^{-4}$ wherever $|d|>10^{-9}$. Near $p_{\rm bad}$ both are below the solver's noise floor ($\sim10^{-11}$).
- (iii)–(iv) The sign, the sharp bound and the crude bound hold at all 40 bad priors at each of 27 points $(s,\rho,a,f)$. The sup defect relative to $\psi\bar P$ falls from $3.2\times10^{-2}$ ($f=0.95$) to $1.6\times10^{-15}$ ($f=0.005$) at $(0.5,0.8,1)$, $n=10$. It is far below the crude bound ($2.2\times10^{-1}$ to $1.8\times10^{-3}$), as (d) predicts for $n=10$.

### 2.4 A profile with D1 play at every prior

**Proposition 6 [Proved].** Let $D\in(D_M,1)$ be as in Theorem 5. Let $\Sigma_1$ be the stationary profile that plays the Theorem N D1 play for the fields of the *linear* forecasts $(\psi p,\chi p)$ at every prior, with the public forecasting $\E_t\pi_{t+1}=\psi\rho(p+sm)$ and $\E_tx_{t+1}=\chi\rho(p+sm)$. Then:
- (i) at every reachable prior the bank's play is an exact PBE of the period game given the public's forecasts, and satisfies D1;
- (ii) the true expected inflation and output at prior $p$ are $S(\Pi_L)(p)$ and $(S(\Pi_L)-\beta\mathcal A\Pi_L)/\kappa$, so the public's forecast functions are exact on $\{|p|\le p_{\rm bad}\}$ and too high by $|d(p)|$ and $|d(p)|/\kappa$ on the bad set;
- (iii) the stationary mean of the forecast error is at most $\sup|d|\cdot\Pr_n(|p|>p_{\rm bad})\le(1-q)\kappa(1-D)(R-\lambda_0)(\lambda_{\max}-1)\cdot2e^{-c(D)n}$ in scaled units (when $\gamma_0\ge1$);
- (iv) at no prior does a policy shock raise inflation.

*Proof.* Publication keeps the period problem static whatever the forecasts are. NL holds at every prior with $\Dl\equiv D$ and $G'\equiv C>0$ (Lemma 4 with $h=0$), so Theorem N gives (i) and (iv). Steps 3–4 of Theorem 3, with forecasts $\Pi_L$, give (ii): in constrained periods outcomes are computed from the public's forecasts and are exactly $\psi_cp$. (iii) follows from Theorem 5(e) and the prior note's Theorem 2. $\square$

So there are two exponentially accurate approximations. The prior note's $\Sigma_L$ (its Prop. 4) has exact forecasts and fails D1 on the bad set. $\Sigma_1$ satisfies D1 everywhere and has wrong forecasts on the bad set. The gap equilibrium is the fixed point that has both properties, and numerically it is the limit of the iteration $\Sigma_{k+1}$ = D1 play against the forecasts $S^k(\Pi_L)$ (Section 3.4).

### 2.5 Local existence above $q_M$ (conditional)

Let $\mathcal X$ be the odd functions in $C^1([-\bar P,\bar P])$ with the $C^1$ norm, and $\Pi_M=\psi_Mp$ with $\psi_M=\psi(D_M)$.

**Theorem 7 [Proved, conditional on (H1)–(H2)].** Suppose:
- (H1) on a neighbourhood $\mathcal N=[q_M,q_M+\varepsilon_0)\times B_{\mathcal X}(\Pi_M,r_0)$, the map $(q,\Pi)\mapsto S_q(\Pi)\in\mathcal X$ is continuous, $\Pi\mapsto S_q(\Pi)$ is Fréchet $C^1$, and $D_\Pi S$ is continuous on $\mathcal N$;
- (H2) $I-D_\Pi S_{q_M}(\Pi_M)$ is invertible on $\mathcal X$.

Then there are $\varepsilon>0$ and a continuous branch $q\mapsto\Pi_q\in\mathcal X$ on $[q_M,q_M+\varepsilon)$ with $\Pi_q=S_q(\Pi_q)$ and $\Pi_{q_M}=\Pi_M$, unique near $\Pi_M$. If also (R) holds along the branch, then for every $q\in[q_M,q_M+\varepsilon)$ the profile of Theorem 3 built on $\Pi_q$ is an exact stationary MPBE whose stage play satisfies D1 at every reachable prior, and no hike backfires in it.

*Proof.*
- Base point: at $q_M$, $D_M$ is a zero of $\cG(q_M,\cdot)$ and $\lambda_{\max}=1$, so the bad set is empty, and $S_{q_M}(\Pi_M)=\Pi_M$ by Theorem 5(a).
- Contraction: let $\mathcal L=I-D_\Pi S_{q_M}(\Pi_M)$ and $\Psi_q(\Pi)=\Pi-\mathcal L^{-1}(\Pi-S_q(\Pi))$. Then $D\Psi_q(\Pi)=\mathcal L^{-1}(D_\Pi S_q(\Pi)-D_\Pi S_{q_M}(\Pi_M))$, which by (H1) has norm $\le\frac12$ on $[q_M,q_M+\varepsilon)\times B(\Pi_M,r)$ for small $\varepsilon$ and $r$.
- Invariance: $\|\Psi_q(\Pi_M)-\Pi_M\|=\|\mathcal L^{-1}(S_q(\Pi_M)-\Pi_M)\|\to0$ as $q\downarrow q_M$ by continuity, so $\Psi_q$ maps $B(\Pi_M,r)$ into itself for small $\varepsilon$.
- Branch: the uniform contraction principle gives a unique fixed point $\Pi_q$, continuous in $q$.
- NL: $\|\Pi_q'-\psi_M\|_\infty\le\|\Pi_q-\Pi_M\|_{C^1}\to0$, and $r_{NL}(D_M)>0$. Since $\psi_M\le\psi_q$, Lemma 4 applied with base $D_M$ gives NL along the branch for small $\varepsilon$.
- Conclusion: Theorem 3. $\square$

**What is and is not proved about (H1)–(H2).**
- Theorem 5(e) shows that the linear reference has a $C^1$-small defect: $\|S_q(\Pi_{L,q})-\Pi_{L,q}\|_{C^1}\to0$.
- At the switch between anchored and through-zero paths, the boundary layer contributes $O(\ell^{\min(\gamma_0,n+1)})$ to $\Pi_u$, which is $o(\ell)$. So for affine data the switch does not obstruct differentiability.
- What we do not prove is Fréchet differentiability of $\Pi\mapsto\Pi_u[\Pi]$ for general $\Pi$. That needs a parameter-dependent version of the Lyapunov–Perron construction in Theorem N(c). The paper's S-Lemma sens gives a Lipschitz version of it at $q=0$, $n=2$.
- It also needs a uniform bound on the sensitivity term $T_2=-\kappa\E[\partial_p\lambda\cdot\Delta]$ (S-Prop. I), which governs whether $S$ maps into $C^1$.
- (H2) is supported numerically (Section 3.4). Along the linear direction $h=p$, the eigenvalue is exactly $g'(\psi_M)=q[(1+\beta+\sigma\kappa)\rho-\beta\rho^2]+(1-q)\beta\rho[R+\psi R'(D)s\beta\rho/\kappa]$, because $S(\psi p)$ is linear for $D(\psi)\le D_M$. This value is $0.667$ at $(0.5,0.8,1)$ and $0.528$ at $(0.8,0.5,1)$, so the linear direction does not obstruct (H2).

**Why two natural routes do not close as stated.**
- *Contraction.* $S$ is not a contraction in the sup norm by crude bounds: $\|q[(1+\beta+\sigma\kappa)\mathcal A-\beta\mathcal A^2]\|\le q(1+2\beta+\sigma\kappa)$, plus $(1-q)$ times the stage sensitivity, which is about $\beta\lambda$. This exceeds 1 at our points, and the domain of $S$ is not a sup-norm ball anyway, because NL needs slope control. Numerically, $\|J\|_\infty$ of the discretized map is $0.92$–$0.95$ at $(0.5,0.8,1)$ near $q_M$, but $1.07$ at $(0.8,0.5,1)$ (`r8`).
- *Monotonicity.* The discretized Jacobian has about 30% negative entries (min $-0.16\times$ max), and $(I-J)^{-1}$ has negative entries (`r6`). So $S$ is not order-preserving in the pointwise order on $p\ge0$, and Tarski or monotone-iteration arguments in that order are unavailable, although Lemma 4 gives $S(\Pi_L)\le\Pi_L$ on $p\ge0$.
- *Exponentially small bad mass.* The bad-set defect is not small in the sup norm in scaled units (Theorem 5(f)): it is small only in stationary-weighted norms. NL, however, must hold at every prior, which is a sup-norm requirement. Discounting does not help either: the relevant modulus is the spectral radius $0.63$–$0.90$, not $\beta$.

So these ingredients give Theorems 5, 6 and 7, but not unconditional existence in an explicit part of the gap.

---

## 3. Numerical results

All results are in scaled units, at the calibrations $A=(s,\rho,a)=(0.5,0.8,1)$ and $B=(0.8,0.5,1)$. Reference values:

| | $q_M$ | $q^*$ | $\bar q$ | $D_M$ | $\bar P$ | $\psis$ |
|---|---|---|---|---|---|---|
| $A$ | $0.09218$ | $0.20031$ | $0.21147$ (fold at $D=0.9191$) | $0.6$ | $2$ | $0.12626$ |
| $B$ | $0.12704$ | $0.22125$ | $0.22125$ | $0.9$ | $0.8$ | $0.05051$ |

### 3.1 Fixed points and D1 conditions (`r1_gap_eq.out`, `r1_solutions.npz`)

We use Anderson mixing from $\psi p$, with grid $N_h=41$, $N_m=801$ and 1060 path nodes, at $f\in\{0.1,0.4,0.7,0.95\}$:
- $A$: $q\in\{0.10411,0.13990,0.17568,0.20550\}$, $n\in\{2,10,50\}$;
- $B$: $q\in\{0.13646,0.16473,0.19299,0.21654\}$, $n\in\{5,10,50\}$.

In all 24 cases:
- Residual: $\le10^{-11}$ at the nodes; between nodes $\le1.6\times10^{-8}$ ($A$) and $\le4.3\times10^{-9}$ ($B$). These are spline interpolation errors.
- NL holds at all 241 tested priors (grid and midpoints) and all 801 types:
  - $\Dl$ lies in $[0.6162,0.8517]$ ($A$) and $[0.9087,0.9941]$ ($B$);
  - $\min G'$ is $0.0361$ ($A$, $f=0.1$) and $0.0664$ ($B$);
  - $\Pi'/\psis$ lies in $[0.2324,0.7035]$ ($A$) and $[0.5435,0.9706]$ ($B$);
  - $\min(X+\sigma\Pi)'$ is $0.090$, so the slope test of Corollary 2' also holds.
- The number of anchored half-grid priors rises with $f$, from 8/41 to 36/41 ($A$) and from 7/41 to 39/41 ($B$).
- Distance to $\psi p$ (relative to $\psi\bar P$) is largest on the bad set: up to $0.13$ ($A$, $f=0.95$, $n=2$) and $9.6\times10^{-4}$ ($B$). In the core it is $\le1.4\times10^{-3}$, and falls with $n$.

### 3.2 Refinement, $n$-dependence and the limit (`r2_refine_n.out`)

**Grid refinement.** We refine $N_h=41\to81$, $N_m=801\to1601$, path nodes $900\to1800$ and Gauss–Legendre order $6\to8$. This changes $\sup|\Pi-\Pi_{\rm ref}|/(\psi\bar P)$ by $\le2.6\times10^{-7}$ at $A$, $f=0.95$, $n=10,50$, and by $\le2.6\times10^{-8}$ at $B$, $f=0.95$, $n=10$. The NL margins agree to 5 digits.

**Stationary-weighted distance $\E|\Pi-\psi p|/\E|\psi p|$** (Monte Carlo, $T=4\times10^5$):

| point | $n=2$ | $n=10$ | $n=50$ | $n=100$ | $n=200$ |
|---|---|---|---|---|---|
| $A$, $f=0.95$ | $4.6\times10^{-2}$ | $7.3\times10^{-3}$ | $7.5\times10^{-4}$ | $2.5\times10^{-4}$ | $8.2\times10^{-5}$ |

- $A$, $f=0.7$: $1.8\times10^{-3}$ at $n=2$, then the noise floor $10^{-6}$–$10^{-5}$ from $n=10$ on.
- $B$, $f=0.95$: $1.3\times10^{-5}$ ($n=5$) and $1.5\times10^{-7}$ ($n=10$), then the noise floor. The bad set there ($p_{\rm bad}=0.0243$) still carries mass $0.25$ at $n=200$, because $c(D)$ is tiny at $D=0.994$. So "exponentially small" is only asymptotic there.
- The deviation on the bad set converges to the limit-model value: $0.1046$ at $A$, $f=0.95$, and $3.4\times10^{-4}$ at $B$, $f=0.95$ (Theorem 5(f) is the one-step analogue).

### 3.3 Brute-force check of the stage play (`r3_bruteforce.out`, `r3b_kink.out`, `r3c_kink_fine.out`)

Independently of Theorem N, at 6 priors per case ($p=0$, $0.5p_{\rm bad}$, $0.95p_{\rm bad}$, $1.05p_{\rm bad}$, the midpoint of the bad set and $\bar P$), for $f\in\{0.4,0.95\}$ and all three $n$ (72 priors), we check:
- monotonicity: $\min r'\ge0.98$;
- on-path global IC on $1500\times500$ type and report pairs;
- off-path gains at end-type beliefs beyond the range;
- the D1 end-type test, that is, nested gain sets over 401 point beliefs at 24 off-path rates.

Results:
- Off-path gains are $\le2.8\times10^{-16}$, and the D1 test passes everywhere.
- On-path gains are $\le3.3\times10^{-15}$ relative, except at $n=2$, $A$, $f=0.95$, $p\in\{1.105,2.0\}$, where they are $1.1\times10^{-5}$ and $6.4\times10^{-6}$.
- That exception sits at $(z,y)\approx(0^-,0^+)$, the kink of the $n=2$ conditional density at $m=0$, and falls under refinement:

| $N_m$ (path nodes) | gain at $p=1.105$ |
|---|---|
| 801 | $1.80\times10^{-5}$ |
| 1601 | $1.04\times10^{-5}$ |
| 3201 (2400) | $7.0\times10^{-6}$ |
| 3201 (4800) | $5.8\times10^{-6}$ |
| 6401 (4800) | $2.7\times10^{-6}$ |

The table reads as a discretization artifact of the jump of $\Dl$ at $m=0$. With 4800 path nodes the gain halves when $N_m$ doubles (about $N_m^{-1.1}$; at $p=2$, $2.9\times10^{-6}\to1.3\times10^{-6}$). This is evidence, not proof.

### 3.4 Structure of the map (`r4_jacobian.out`, `r6_monotone.out`, `r8_jac_qM.out`)

**Discretized Jacobian at the fixed points** (finite differences on the 40 odd unknowns):

| point | spectral radius | $\min\sigma(I-J)$ | $\|(I-J)^{-1}\|_\infty$ | Kantorovich $h$ |
|---|---|---|---|---|
| $A$, $f=0.4$, $n=2$ | $0.736$ | $0.20$ | $5.2$ | $1.2\times10^{-10}$ |
| $A$, $f=0.95$, $n=2$ | $0.841$ | $0.14$ | $7.2$ | $5.9\times10^{-10}$ |
| $A$, $f=0.95$, $n=10$ | $0.886$ | $0.098$ | $10.1$ | $3.1\times10^{-10}$ |
| $A$, $f=0.95$, $n=50$ | $0.904$ | $0.082$ | $11.9$ | $2.7\times10^{-9}$ |
| $B$, $f=0.95$, $n=10$ | $0.632$ | $0.15$ | $6.7$ | $1.8\times10^{-11}$ |
| $B$, $f=0.95$, $n=50$ | $0.632$ | $0.091$ | $8.7$ | $5.2\times10^{-11}$ |

In every case the leading eigenvalue is real and positive, and $h\ll\frac12$: in exact arithmetic the discretized map would have an isolated zero in each Kantorovich ball. These numbers are floats, not certified.

**At $q_M$ and just above** ($n=10$, at $\psi p$):

| point | spectral radius | $\|J\|_\infty$ | $\|(I-J)^{-1}\|_\infty$ |
|---|---|---|---|
| $A$, $f=0$ | $0.667$ | $0.921$ | $4.41$ |
| $A$, $f=0.1$ | $0.683$ | $0.952$ | $4.63$ |
| $B$, $f=0$ | $0.528$ | $1.068$ | $4.69$ |

The leading eigenvalue equals the closed-form $g'(\psi)$ to 4–5 digits. This checks the Jacobian code and supports (H2) of Theorem 7. The next eigenvalues are $0.485,0.348,0.248$ at $A$, which suggests a triangular structure in the degree of odd polynomials, as at $q=0$ (S, "The local branch at $q=0$").

**Picard iteration from $\psi p$.** It converges at asymptotic ratio $0.796$ ($A$, $f=0.7$, $n=2$), $0.886$ ($A$, $0.95$, $10$) and $0.632$ ($B$, $0.95$, $10$), to within $3\times10^{-10}$ of the Anderson solutions. The iterates are nonincreasing on $p\ge0$ up to $5\times10^{-7}$ relative, consistent with Theorem 5 ($S(\Pi_L)\le\Pi_L$). The Jacobian, however, is not entrywise non-negative.

### 3.5 Above the top of the branch (`r2_refine_n.out` (c), `r7_above_qbar.out`, `r9_above_qbar_refine.out`)

At $A$ the branch folds, so no conventional linear fixed point with $D<1$ exists for $q>\bar q$. We continue in $f$ from the gap solution and record the largest $f$ at which NL still holds at every tested prior:

| $n$ | NL holds up to | first failure (max $\Dl$) |
|---|---|---|
| 2 | $f=1.1$ (max $\Dl=0.920$) | none tested |
| 10 | $1.05$ ($0.936$) | $1.1$ ($1.009$) |
| 50 | $1.05$ ($0.990$) | $1.1$ ($1.197$) |
| 100 | $1.02$ ($0.933$) | $1.05$ ($1.023$) |
| 200 | $1.02$ ($0.941$) | $1.05$ ($1.062$) |

So "f>1 fails" is not right as a blanket statement. At finite $n$ the D1 branch extends past $\bar q$, by an amount that shrinks as $n$ grows. The failure is $\Dl>1$ near $p=0$, which is where the node play of S-Theorem Nprime would take over, as in the paper's $\hat q_D$.

*Limit model.* Linearizing the formal $n=\infty$ model at $p=0$ gives $\Pi'(0)=q\psi_c(\Pi'(0))+(1-q)\beta\rho\lambda^*(D_0)\Pi'(0)$, with $D_0=s+(1-s)\Pi'(0)/\psis$. Because $\lambda^*=R$, this is exactly the linear fixed-point equation, which has no root with $D<1$ for $q>\bar q$. So no fixed point that is $C^1$ at $0$ can satisfy NL there. The limit-model solver reports NL at $f=1.01,1.02$ on $N_h=41$, but on refining $N_h=41\to81\to161$ at $f=1.02$, $\Pi'(0)/\psis$ goes $0.937\to0.996\to1.093$ and $\Dl(0)$ goes $0.969\to0.998\to1.046$. Those points are grid artifacts. At $f=1.0$ the same refinement moves $\Pi'(0)/\psis$ ($0.812\to0.815\to0.818$) slowly toward the linear value $0.838$. Convergence near $p=0$ is slow in the limit model.

*Finite $n$ is resolved* (`r9_above_qbar_refine.out`). Under the same refinement $N_h=41\to81\to161$, the finite-$n$ solutions above $\bar q$ do not move:

| $n$, $f$ | $\Pi'(0)/\psis$ | max $\Dl$ | midpoint residual at $N_h=161$ |
|---|---|---|---|
| 50, 1.00 | $0.7925, 0.7925, 0.7926$ | $0.8963$ | $8\times10^{-9}$ |
| 50, 1.02 | $0.8489, 0.8489, 0.8489$ | $0.9245$ | $4\times10^{-9}$ |
| 200, 1.00 | $0.8024, 0.8025, 0.8025$ | $0.9013$ | $3\times10^{-8}$ |
| 200, 1.02 | $0.8825, 0.8839, 0.8840$ | $0.9420$ | $3\times10^{-8}$ |

So the finite-$n$ continuation past $\bar q$ is a resolved numerical result, while the limit-model continuation is not. As $n$ grows, $\Pi'(0)/\psis$ at $f=1.02$ rises ($0.849$ at $n=50$, $0.884$ at $n=200$) toward the limit-model blow-up, which is consistent with Conjecture 2.

---

## 4. The gap between numerics and proof, and certificates

What the numerics do not give:
1. *Fixed point.* The residual is small at nodes, and between nodes the defect is $\le1.6\times10^{-8}$, but no fixed point of the continuous map is proved to exist. The float Kantorovich numbers are for a discretized map, and they are not enclosures.
2. *NL.* NL is verified on 241 priors × 801 types, not on the continuum. Lemma 4 would turn a proved closeness $\|\Pi'-\psi\|_\infty<r_{NL}$ into NL everywhere, but at $f=0.95$ the computed solutions are outside $r_{NL}$.
3. *Scope of D1.* D1 is checked within Theorem N's class (continuous increasing separating play). Pools, jumps and mixing are outside it (Remark jumps; Section allPBE).
4. *Discretization.* The discretization (cubic splines, implicit midpoint, quadrature) is controlled only by refinement studies ($\le2.6\times10^{-7}$).

**Is a computer-assisted proof feasible?**
- *Discretized model $M_N$: yes.* The paper already certifies $M_N$ for $n=2$ at 12 points with Krawczyk in mpmath `iv` (`code/project/r13_*`, Theorem E, Corollary batch). For $n$ components the window integrals of piecewise-linear $\Pi$ against B-spline conditional densities are still algebraic, so the same certificate extends. The float data here suggest wide margins ($h\le3\times10^{-9}$, $\|(I-J)^{-1}\|\le12$, NL margins $\ge0.006$ in $\Dl$ and $\ge0.036$ in $G'$). The cost is the same order as the paper's (minutes to hours per point in mpmath `iv`).
- *Continuous model: not yet.* S-Section cap lists what is missing: uniform bounds over a function set on seven constants, which need interval enclosures of the first and second variations of the $\lambda$ paths; a set that controls the variation of $X'$; and the second-derivative bound of the uninformed part. None of this is done here. Two facts may make large $n$ *easier* than $n=2$, since the density of an $n$-component sum vanishes like $(1-z)^{n-1}$ at the edge:
  - the anchored-path layer term, which blocked S-Claim C beyond $f\approx0.1$, is weighted by that edge density and is $O(\ell^{\min(\gamma_0,n+1)})$ for affine data (Theorem 5(d));
  - there is no density kink at $m=0$ (Remark jumps, Theorem N(c)).

---

## 5. Conjectures

**Conjecture 1 (existence in the gap).** For every $n\ge2$ and every $q\in[q_M,\bar q)$ at calibrations $A$ and $B$ (and, we expect, whenever $q_M<\bar q$), the branch of Theorem 7 continues as fixed points of $S$ with NL at every prior, and so gives exact stationary MPBE with D1 stage play at every reachable prior. Evidence: Section 3.1–3.4.

**Conjecture 2 (beyond $\bar q$).** At a fold calibration, D1 fixed points with NL exist up to some $\hat q(n)>\bar q$, with $\hat q(n)\downarrow\bar q$ as $n\to\infty$. Evidence: Section 3.5. At a no-fold calibration ($B$) the analogous threshold exceeds $q^*$ at $n=2$ (paper, Table above).

**Conjecture 3 (Gaussian limit of the gap play).** As $n\to\infty$, in stationary-sd units, the gap fixed point converges to the linear conventional equilibrium on the conventional branch $D<1$, uniformly on compacts. Its stationary-weighted distance to $\psi p$ is $O(\Pr_n(\text{bad}))$. Evidence: Section 3.2 ($4.6\times10^{-2}\to8.2\times10^{-5}$ for $n=2\to200$ at $A$, $f=0.95$).

**Conjecture 4 ((H1) holds).** $S$ is Fréchet $C^1$ on a $C^1$-neighbourhood of the linear branch for $n\ge3$, where the conditional densities are $C^1$ in $m$.

---

## 6. Suggested LaTeX

This material is for Section `sec:gap`, after Corollary `cor:D3`, with the proofs in the supplement. It uses the paper's macros. `\bar q` is the top of the folded branch, as in the prior note.

```latex
\begin{proposition}[Verification for $n$ components]\label{prop:verif}
Under Assumption~\ref{ass:LRb} with $n_1,n_2\ge1$ uniform components, let $\Pi$ be odd and Lipschitz on the
reachable priors, $X=(\Pi-\beta\Pib)/\kappa$, and suppose that $\Pi$ is a fixed point of
\[
S(\Pi)=q\big[(1+\beta+\sigma\kappa)\Pib-\beta\bar{\bar\Pi}+\kappa p\big]+(1-q)\,\Pi_u[\Pi],\qquad
\Pi_u[\Pi](p)=-\kappa\,\E\big[\lambda_p(z)\Delta_p(z)\big],
\]
where $\Delta_p(m)=(1-s)m-(\beta/\kappa)\E[\Pi(\rho\theta)\mid m]$ and $\lambda_p$ is the inflation share of the play of
Theorem~\ref{thm:N}. If at every reachable prior $H$ and $G$ are continuous and $C^1$ on the pieces of a finite
partition and Assumption~\ref{ass:NL} holds, then the profile that plays Theorem~\ref{thm:N} in every unconstrained
period is a stationary MPBE whose stage play satisfies D1 at every reachable prior, and no policy shock raises
inflation in it. Assumption~\ref{ass:NL} holds at every prior and type if
$-s\psis/(1-s)<\Pi'<\psis$ and $(1+\sigma\kappa)\Pi'(p)\ge\beta\rho\,\E[\Pi'(\rho(p+e))]$ for all $p$.
\end{proposition}

\begin{proposition}[One step of the fixed-point map at the linear profile]\label{prop:onestep}
Let $D\in(D_M,1)$ be a zero of $\cG(q,\cdot)$ on the conventional root, $\psi=\kappa(D/s-1)/(\beta\rho)$,
$R=(u_+-D)/(1-D)$, $\delta=(D-s)p/(s(1-D))$, and work in units with $M=1$. Then $S(\psi p)=\psi p$ for
$|\delta|\le1$. For $\delta>1$ the D1 play is anchored at the top type, its inflation share is
$\lambda(z)=\Lambda\big(\ln\frac{\delta-z}{\delta-1}\big)$, where $\Lambda$ solves $(1-D)\Lambda'=\Phi(\Lambda,D)$,
$\Lambda(0)=a/(1+a)$, and $\Lambda<R$, so inflation is lower at every type than under the conventional linear play, and
\[
S(\psi p)-\psi p=-(1-q)\kappa(1-D)\,\E\Big[\big(R-\Lambda(\ln\tfrac{\delta-z}{\delta-1})\big)(\delta-z)\Big]\in
\Big[-(1-q)\kappa(1-D)\big(R-\tfrac{a}{1+a}\big)(\delta-1),\,0\Big)
\]
when $\min(1,a)\ge1-D$. The case $\delta<-1$ is symmetric. In particular $\|S(\psi p)-\psi p\|_\infty\to0$ as $q\downarrow q_M$.
\end{proposition}

\begin{remark}[The gap with $n$ components]\label{rem:gapn}
Proposition~\ref{prop:onestep} shows that one round of D1 play against the linear forecasts changes expected inflation
only at the priors where the shifted interval excludes $0$, and lowers it there. Playing Theorem~\ref{thm:N} against
the linear forecasts is therefore D1 at every prior, with forecasts that are exact except on a set of stationary
probability at most $2e^{-c(D)n}$. If the fixed-point map is $C^1$ near $(q_M,\psi_Mp)$ and $1$ is not an eigenvalue of
its derivative there, an exact equilibrium with D1 stage play at every prior exists on $[q_M,q_M+\varepsilon)$;
we do not prove the differentiability. Numerically, at $(s,\rho,a)=(0.5,0.8,1)$ and $(0.8,0.5,1)$, for
$n$ from $2$ to $200$, the fixed point exists across the gap with Assumption~\ref{ass:NL} at every computed prior
($\max\Dl\le0.9941$, $\min G'\ge0.036$), a brute-force check finds no profitable deviation above discretization
level, and the stationary-weighted distance to the linear profile falls from $4.6\times10^{-2}$ ($n=2$) to
$8.2\times10^{-5}$ ($n=200$). At finite $n$ the branch extends past the top $\bar q$ of the folded linear branch,
by an amount that shrinks with $n$. These results are numerical (\src{gap-eq/code/}).
\end{remark}
```

---

## 7. Reproduction

From `gap-eq/code/`, run `python3 <script>`; each script writes `<script>.out`. `gapmodel.py` holds the model.

| script | content | time |
|---|---|---|
| `r0_lemmas.py` | sympy identities; conditional-law checks (Lemma 2); one step of $S$ at bad priors | 1 min |
| `r1_gap_eq.py` | 24 fixed points, NL checks, distances; writes `r1_solutions.npz` | 5 min |
| `r2_refine_n.py` | grid refinement; $n=2$–$200$ and $n=\infty$; stationary distances; $f>1$ at $A$ | 23 min |
| `r3_bruteforce.py`, `r3b_kink.py`, `r3c_kink_fine.py` | brute-force IC and D1 at 72 priors; the $n=2$ kink | 3 + 2 + 6 min |
| `r4_jacobian.py` | Jacobian, $(I-J)^{-1}$, float Kantorovich at six solutions | 13 min |
| `r5_lemma4_closed.py` | Theorem 5: closed form against the solver, bounds, defect as $f\to0$ | 15 s |
| `r6_monotone.py` | Picard from $\psi p$; Jacobian sign pattern | 7 min |
| `r7_above_qbar.py`, `r9_above_qbar_refine.py` | $f>1$ at $n=100,200,\infty$; prior-grid refinement | 15 + 20 min |
| `r8_jac_qM.py` | Jacobian at $\psi p$ at $q_M$; $g'(\psi)$ check | 6 min |
