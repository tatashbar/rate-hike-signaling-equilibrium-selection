"""Task 1(b) addendum: compare frozen path structures of node j and mirrored node n-1-j (normalising -0.0)."""
import sys, json, os; _H = os.path.dirname(os.path.abspath(__file__)); _P = os.path.join(os.path.dirname(_H), 'project'); sys.path.insert(0, _P); sys.path.insert(0, _H)
import numpy as np
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
D = _H + '/'; _X = _P + '/'
res = {}
for (Np, K, xf) in [(32, 40, 'r13_x_32_40.npy'), (64, 160, 'r17_x_64_160.npy')]:
    M = Disc(q=qof(0.5, 0.1), Np=Np, K=K, Na=2*K+1); x = np.load(_X+xf); n = Np
    M.F(IA.c(x))
    z = lambda v: v if isinstance(v, str) else float(v) + 0.0
    norm = lambda br, sg: tuple((('m0' if isinstance(s[0], str) else z(sg*s[0])), z(sg*s[1]), s[2]) + tuple(s[3:]) for s in br)
    bad = []
    for j in range(n):
        A = sorted(norm(br, -1) for br in M.segs[j]); B = sorted(norm(br, 1) for br in M.segs[n-1-j])
        if A != B: bad.append((j, A, B))
    res['%d/%d' % (Np, K)] = dict(mismatches=len(bad), first=str(bad[:2]))
    print(Np, K, 'mismatched nodes:', len(bad), bad[:2], flush=True)
json.dump(res, open(D+'s1b_paths.json', 'w'), indent=1)
