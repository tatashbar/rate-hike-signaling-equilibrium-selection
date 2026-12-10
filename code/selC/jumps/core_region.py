"""Map of (D, C/D, a) at which the closed-form sufficient test (core_exact.margins) finds a
symmetric backfiring-core D1 PBE on I=[-1,1] for some jump point z2 in a grid."""
import numpy as np
from core_exact import margins
Ds = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)
ratios = (0.5, 1, 2, 3, 5, 10, 20)
avals = (0.1, 0.3, 1, 3, 10)
zgrid = np.linspace(0.05, 0.95, 19)
print("rows: D, C/D ; columns a =", avals, " entry: smallest passing z2 (or '-')")
for D in Ds:
    for q in ratios:
        C = q * D; B = C + D
        row = []
        for a in avals:
            hit = '-'
            for z2 in zgrid:
                mg = margins(B, C, a, -z2, z2, -1.0, 1.0, nr=60, nz=401)
                if min(mg['upper']) > 0:
                    hit = f"{z2:.2f}"; break
            row.append(hit)
        print(f"D={D:<5} C/D={q:<4} B={B:<6.3f}", "  ".join(f"{h:>5}" for h in row), flush=True)
