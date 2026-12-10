# Driver: runs cell_tz.py, unchanged, on the prior cells that the first (H4) sweep left open,
# centres 0.24, 0.28, ..., 0.80 with half-width 0.02, S = 1000, one after the other. Each cell uses NP workers.
# Usage (from this folder): python -I run_gap_cells.py NP [first_index]
import sys, os, subprocess, time
here = os.path.dirname(os.path.abspath(__file__))
NP = sys.argv[1]; first = int(sys.argv[2]) if len(sys.argv) > 2 else 0
env = dict(os.environ, NP=NP)
centres = [round(0.24 + 0.04*i, 2) for i in range(15)]
for i, pc in enumerate(centres):
    if i < first: continue
    fn = os.path.join(here, 'cells', 'tz_%+.4f_%.4f.json' % (pc, 0.02))
    if os.path.exists(fn):
        print('skip', pc, flush=True); continue
    t = time.time()
    r = subprocess.run([sys.executable, '-I', os.path.join(here, 'cell_tz.py'), str(pc), '0.02', '1000'], cwd=here, env=env, capture_output=True, text=True)
    print(pc, 'exit', r.returncode, '%.0f s' % (time.time() - t), r.stdout.strip()[:600], r.stderr.strip()[-400:], flush=True)
