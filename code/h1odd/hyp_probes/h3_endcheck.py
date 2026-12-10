"""(H3) follow-up: one-sided second differences of the uninformed part (1-q)(Pi_u, X_u) of T(u_N) at the end p = 1
(where h3_defect.py finds the largest C2), at steps d = 1e-2 ... 1e-4, to see whether C2 stays bounded there. Float."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, multiprocessing as mp, hyplib as H
if __name__ == '__main__':
    y, P, X = H.uN(); ds = [2e-2, 1e-2, 5e-3, 2e-3, 1e-3, 5e-4, 2e-4, 1e-4]
    pts = [1-k*d for d in ds for k in (0, 1, 2)]
    with mp.Pool(4) as pool: a, b, k = H.stage_many(pool, pts, y, P)
    out = []
    for i, d in enumerate(ds):
        r = dict(d=d, C2_Pi=float((1-H.q)*abs(a[3*i]-2*a[3*i+1]+a[3*i+2])/d**2), C2_X=float((1-H.q)*abs(b[3*i]-2*b[3*i+1]+b[3*i+2])/d**2), kinds=k[3*i:3*i+3])
        out.append(r); print(json.dumps(r), flush=True)
    json.dump(out, open(os.path.join(H.HERE, 'h3_endcheck.json'), 'w'), indent=1)
