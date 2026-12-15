import csv
import re
from pathlib import Path

root = Path('/home/zmh/spu-flexfair/code/output/prostate_av1_v1_20261202/runs')
counts = (3, 6, 3, 4, 6, 3)
rows = []
for p in root.rglob('epoch_30_PREC.csv'):
    try:
        with p.open(newline='') as f:
            data = [r for r in csv.reader(f) if r]
        by_site = {}
        for r in data[1:]:
            by_site.setdefault(r[0], []).append(float(r[2]))
        vals = [sum(by_site[s]) / len(by_site[s]) for s in ('BIDMC','BMC','HK','I2CVB','RUNMC','UCL')]
        overall = sum(x*c for x,c in zip(vals, counts)) / sum(counts)
        ea = max(abs(x-overall) for x in vals)
        weight = re.search(r'penalty_weight_([^/]+)', str(p)).group(1)
        seed = re.search(r'/seed_([^/]+)/', str(p)).group(1)
        rows.append((seed, weight, overall, min(vals), ea, p))
    except Exception as e:
        print('ERROR', p, repr(e))
print('completed', len(rows))
for method, weight, overall, worst, ea, p in sorted(rows, key=lambda x: (float(x[1]), str(x[0]))):
    print(f'weight={weight} overall={overall:.6f} worst={worst:.6f} ea={ea:.6f} path={p}')
from collections import defaultdict
by = defaultdict(list)
for method, weight, overall, worst, ea, p in rows:
    by[weight].append((overall, worst, ea))
print('weight_means')
for weight, vals in sorted(by.items(), key=lambda x: float(x[0])):
    n=len(vals)
    print(f'weight={weight} n={n} overall={sum(x[0] for x in vals)/n:.6f} worst={sum(x[1] for x in vals)/n:.6f} ea={sum(x[2] for x in vals)/n:.6f}')
