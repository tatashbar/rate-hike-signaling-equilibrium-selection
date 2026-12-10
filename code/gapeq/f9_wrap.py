"""f9_wrap <l4/l5 script> <args...>: run an UNCHANGED l4_/l5_ script of the rigorous chain (CLOSE45.md) at a new gap
position f, with two substitutions only:
  (i)  f9_common is imported first: Model(f) reads f9_solutions.npz for f not in r1_solutions.npz, and
       l4_b2_core.PSI / QN are extended with the f9 choice of psi_hat(f) (f9_psi.json) and q_N(f);
  (ii) every file name 'l4_X_' / 'l5_X_' that the script writes or reads for its own chain is renamed 'f9_X_'
       (string substitution on the source), so that no existing file is touched.
The arithmetic is the original script's, byte for byte otherwise.  Output: f9_<X>_<f>.out etc.
"""
import os, sys, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
script = sys.argv[1]; args = sys.argv[2:]
f = args[0]
import f9_common as F
F.register(f)
src = open(os.path.join(HERE, script)).read()
# rename only quoted output/input file stems of the chain (e.g. 'l4_b1_run_%s.out', 'l4_b2_cert_%s.out')
src2 = re.sub(r"(['\"])l[45]_(b1_run|b2_cert|b3_anch|b4_anch|sliver)_", r"\1f9_\2_", src)
if F.get_nh(f) != 41:
    # (iii) refined spline: the b1 chain uses f9_b1_core (l4_b1_core with the knot spacing from Nh)
    src2 = src2.replace('l4_b1_core', 'f9_b1_core')
    # the float comparison of b1_run (diagnostic only) must use the same grid as the solution
    src2 = src2.replace('Nh=41, Nm=801); Sf', 'Nh=len(M.vh), Nm=1601); Sf')
# (iv) optional tag F9_TAG (e.g. '_np480'): b1_run writes f9_b1_run_<f><tag>.out/.json, so that runs on finer
#      grids do not overwrite each other (f9_x2 reads the tag from its 2nd argument)
_tag = os.environ.get('F9_TAG', '')
if _tag:
    assert re.match(r'^_[A-Za-z0-9]+$', _tag)
    src2 = src2.replace("f9_b1_run_%s.", "f9_b1_run_%s" + _tag + ".")
# (v) optional non-uniform prior grid for b1_run, F9_PK = 'y1:n1,y2:n2,...' (paper units, increasing, last y = 1.6):
#     n_i uniform cells on [y_{i-1}, y_i], y_0 = 0.  The cells and nodes of b1_run are used exactly as before
#     (each cell [pk[k], pk[k+1]] is enclosed on its own); only the grid is finer near the edges.
_pk = os.environ.get('F9_PK', '')
if _pk:
    _old = 'pk = np.linspace(0.0, 1.6, NP + 1)'
    assert _old in src2 and re.match(r'^[0-9.]+:[0-9]+(,[0-9.]+:[0-9]+)*$', _pk)
    src2 = src2.replace(_old, 'import f9_common as _F9; pk = _F9.pk_grid(%r); NP = pk.size - 1' % _pk)
sys.argv = [os.path.join(HERE, script)] + args
# scripts that name outputs after __file__ (b2_cert) see the f9 name; HERE (dirname) is unchanged
g = {'__name__': '__main__', '__file__': os.path.join(HERE, 'f9_' + script.split('_', 1)[1])}
exec(compile(src2, os.path.join(HERE, script), 'exec'), g)
