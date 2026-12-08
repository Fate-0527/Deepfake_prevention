# -*- coding: utf-8 -*-
"""페어 CSV의 이미지를 Blackwell로 전송하고 원격 경로 CSV를 생성.
usage: stage_to_blackwell.py <로컬CSV> <원격이미지디렉터리> <출력_원격CSV_로컬사본>
"""
import csv, sys, os, subprocess, shutil, tempfile
src_csv, remote_dir, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
rows = list(csv.DictReader(open(src_csv)))
tmp = tempfile.mkdtemp()
mapping = {}
for r in rows:
    for role in ('source', 'target'):
        p = r[role]
        stem = os.path.splitext(os.path.basename(p))[0]
        name = f"{r['pair_id']}_{role[0]}_{stem}.png"
        if p not in mapping:
            from PIL import Image
            Image.open(p).convert('RGB').save(f'{tmp}/{name}')
            mapping[p] = f'{remote_dir}/{name}'
subprocess.run(['ssh', '-p', '2222', 'deepfake@BLACKWELL_HOST', f'mkdir -p {remote_dir}'], check=True)
subprocess.run(['rsync', '-a', '-e', 'ssh -p 2222', tmp + '/', f'deepfake@BLACKWELL_HOST:{remote_dir}/'], check=True)
with open(out_csv, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['pair_id', 'source', 'target'])
    for r in rows:
        w.writerow([r['pair_id'], mapping[r['source']], mapping[r['target']]])
shutil.rmtree(tmp)
print(f'전송 {len(mapping)}장 -> {remote_dir}, CSV: {out_csv}')
