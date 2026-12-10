"""Kernels of J_0 = DT(u_N) (closed adjoint form, cont.kernel_data) at the output priors of three equispaced grids
(64, 128, 256 nodes on [-1,1]; no node at p=0), at u_N = exactly odd 32/40 centre (tmap.uN_odd).
Saved to kernels_<n>.pkl as (ps, kds). Float, not an enclosure.  Usage: python3 -I kern.py [n ...]"""
import sys, os, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, multiprocessing as mp
import cont, tmap
HERE = os.path.dirname(os.path.abspath(__file__))
y32, P32, X32 = tmap.uN_odd()
def kd(p): return cont.kernel_data(float(p), y32, P32)
if __name__ == '__main__':
    ns = [int(a) for a in sys.argv[1:]] or [64, 128, 256]
    with mp.Pool(4) as pool:
        for n in ns:
            t0 = time.time(); ps = np.linspace(-1, 1, n)
            kds = pool.map(kd, ps)
            pickle.dump((ps, kds), open(os.path.join(HERE, 'kernels_%d.pkl' % n), 'wb'))
            print('n=%d kernels in %.0fs; kinds %s' % (n, time.time()-t0, ''.join(k['kind'][0] for k in kds)), flush=True)
