import numpy as np
from r2_d1_C import survivors, roots
zs=np.linspace(-1,1,2001)
for (B,C,a) in [(0.9,0.5,1.0),(1.3,0.6,4.0),(0.7,1.2,0.3) ]:
    if B-C<=0: continue
    for c in roots(B,C,a):
        out=[]
        for r in [c+1e-3,c+0.05,c+0.5,-c-1e-3,-c-0.05,-c-0.5]:
            sv,_=survivors(r,B,C,a,c,zs)
            out.append(f"r={r:+.3f}:{'none' if not sv else (f'{min(sv):+.3f}..{max(sv):+.3f} n={len(sv)}')}")
        print(f"B={B} C={C} a={a} c={c:.3f} {'conv' if c>B else 'back'}: "+"; ".join(out))
