"""Two-sided jump lemma. Type zbar indifferent between x0=(r0,m0) and x1=(r1,m1), m0<m1, D>0.
(a) e1>=0 and P1+a e1>0, or (b) e0<=0 and P0+a e0<0  ==>  P1 > P0.  e = zbar + C m - r, P = B m - r.
(a) is the tex's lem:bfjump (with m1 free); (b) is its mirror. Random test, plus the tightness of each condition."""
import numpy as np
rng = np.random.default_rng(1); N = 400000
cnt = dict(a=0, b=0, a_viol=0, b_viol=0, neither=0, neither_down=0, only_e_fail_a=0, only_e_fail_a_down=0)
for _ in range(N):
    D = 10**rng.uniform(-1.5, 1); C = rng.uniform(-0.5, 2); B = D + C; a = 10**rng.uniform(-2, 2)
    z = rng.normal(); m0 = rng.normal(); m1 = m0 + 10**rng.uniform(-3, 0.5); r0 = rng.normal()*2
    L = lambda r, m: (B*m - r)**2 + a*(z + C*m - r)**2
    U = L(r0, m0)
    # roots of L(r,m1)=U
    A2 = 1 + a; A1 = -2*(B*m1 + a*(z + C*m1)); A0 = (B*m1)**2 + a*(z + C*m1)**2 - U; d = A1*A1 - 4*A2*A0
    if d < 0: continue
    for r1 in ((-A1 - np.sqrt(d))/(2*A2), (-A1 + np.sqrt(d))/(2*A2)):
        P0, P1 = B*m0 - r0, B*m1 - r1; e0, e1 = z + C*m0 - r0, z + C*m1 - r1
        ca = e1 >= 0 and P1 + a*e1 > 0; cb = e0 <= 0 and P0 + a*e0 < 0
        down = P1 <= P0
        if ca: cnt['a'] += 1; cnt['a_viol'] += down
        if cb: cnt['b'] += 1; cnt['b_viol'] += down
        if not ca and not cb:
            cnt['neither'] += 1; cnt['neither_down'] += down
            if P1 + a*e1 > 0 and e1 < 0: cnt['only_e_fail_a'] += 1; cnt['only_e_fail_a_down'] += down
print(cnt)
