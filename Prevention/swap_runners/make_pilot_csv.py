# -*- coding: utf-8 -*-
"""파일럿용 소규모 CSV 생성: 앞 N쌍만 추출"""
import csv, sys, os
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = list(csv.DictReader(open(src)))[:n]
os.makedirs(os.path.dirname(dst), exist_ok=True)
with open(dst, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['pair_id', 'source', 'target'])
    for r in rows: w.writerow([r['pair_id'], r['source'], r['target']])
print(f'{dst}: {len(rows)}쌍')
