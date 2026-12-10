"""Count the outcomes of the dense re-tests in gs_run1_triage.json and gs_run2_triage.json (classify/gtriage.py output)."""
import json, sys
from collections import Counter
c = Counter(); shapes = Counter()
for f in sys.argv[1:]:
    for x in json.load(open(f)):
        c[x['outcome']] += 1
        if x['outcome'] == 'survives': shapes[x['sig']] += 1
print('re-tested profiles:', sum(c.values())); print(dict(c)); print('survivor shapes:', dict(shapes))
