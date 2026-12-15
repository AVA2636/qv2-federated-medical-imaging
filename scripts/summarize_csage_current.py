import csv, glob, re, statistics
from pathlib import Path

root = Path('/home/zmh/csage-fl')
log = root / 'output/csage_v3_formal_queue_logs/queue.log'
done = set()
for line in log.read_text(encoding='utf-8').splitlines():
    match = re.search(r'finish ratio=([0-9.]+) seed=(\d+) exit=0', line)
    if match:
        done.add((float(match.group(1)), int(match.group(2))))
tags = {0.01: '0p01', 0.05: '0p05', 0.1: '0p1', 0.25: '0p25', 0.5: '0p5', 1.0: '1'}
rows = []
for ratio, seed in sorted(done):
    files = sorted((root / 'output/public_small_sample' / f'r{tags[ratio]}' /
                    'csagev3' / f's{seed}_w0.1').glob('*/model/global.csv'))
    if not files:
        continue
    data = [list(map(float, row)) for row in csv.reader(files[-1].open()) if row]
    if not data:
        continue
    overall, cvc, kva = data[-1][:3]
    rows.append((ratio, seed, overall, cvc, kva, min(cvc, kva),
                 max(abs(cvc - overall), abs(kva - overall)), len(data)))
print('ratio seed dice cvc kva worst EA rounds')
for row in rows:
    print('%.2f %d %.6f %.6f %.6f %.6f %.6f %d' % row)
print('SUMMARY')
for ratio in sorted({row[0] for row in rows}):
    group = [row for row in rows if row[0] == ratio]
    def stat(index):
        values = [row[index] for row in group]
        return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0
    print('ratio=%.2f n=%d dice=%.6f+-%.6f cvc=%.6f+-%.6f kva=%.6f+-%.6f worst=%.6f+-%.6f EA=%.6f+-%.6f' %
          (ratio, len(group), *stat(2), *stat(3), *stat(4), *stat(5), *stat(6)))
print('COMPLETED', len(done))
