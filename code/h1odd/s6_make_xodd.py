"""Task 5 support: exactly odd centre for u_N: keep x[j] at the positive nodes j>=n/2 and set x[n-1-j] = -x[j] (exact)."""
import numpy as np, json, os
D=os.path.dirname(os.path.abspath(__file__))+'/'
x=np.load(D+'r13_x_32_40.npy'); n=32; h=n//2; y=x.copy()
for c in (0,n):
    for j in range(h,n): y[c+n-1-j]=-x[c+j]
np.save('xodd_32_40.npy',y); np.save(D+'xodd_32_40.npy',y)
print(json.dumps(dict(max_change=float(np.abs(y-x).max()), odd_dev=float(np.abs(y+np.concatenate([y[:n][::-1],y[n:][::-1]])).max()))))
