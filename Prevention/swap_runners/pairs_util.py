# -*- coding: utf-8 -*-
"""본 실험 페어 러너 공통 유틸.

env:
  PAIRS_CSV        : pair_id,source,target (절대경로)
  SRC_OVERRIDE_DIR : 지정 시 소스를 이 디렉터리의 동일 basename 파일로 교체
                     (보호본 사용. 파일이 없으면 해당 페어는 건너뜀 = 방어 실패분 제외)
  OUT              : 출력 디렉터리. 파일명은 {pair_id}.png 로 통일
"""
import csv, os

try:
    from tqdm import tqdm
except ImportError:  # tqdm 이 없는 env 에서는 진행바 없이 동작
    tqdm = None


class _Pairs(list):
    """순회할 때만 tqdm 진행바를 띄우는 list. 인덱싱·len 은 그대로다."""
    def __iter__(self):
        it = super().__iter__()
        if tqdm is None:
            return it
        return iter(tqdm(it, total=len(self), unit='pair', dynamic_ncols=True,
                         mininterval=2.0, desc=os.path.basename(os.environ.get('OUT', 'pairs'))))


def load_pairs():
    rows = list(csv.DictReader(open(os.environ['PAIRS_CSV'])))
    ov = os.environ.get('SRC_OVERRIDE_DIR')
    out, skipped = [], 0
    for r in rows:
        src = r['source']
        if ov:
            # 보호본 파일명은 pair_id 또는 원본 basename 둘 다 가능
            stem = os.path.splitext(os.path.basename(src))[0]
            cand = None
            for key in (r['pair_id'], stem):
                for ext in ('.png', '.jpg', '.jpeg'):
                    if os.path.exists(f'{ov}/{key}{ext}'):
                        cand = f'{ov}/{key}{ext}'; break
                if cand: break
            if cand is None:
                skipped += 1; continue
            src = cand
        out.append((r['pair_id'], src, r['target']))
    if skipped:
        print(f'[pairs] 보호본 없음으로 제외 {skipped}쌍', flush=True)
    print(f'[pairs] {len(out)}쌍 로드 (override={ov})', flush=True)
    return _Pairs(out)


def out_path(pid):
    o = os.environ['OUT']
    os.makedirs(o, exist_ok=True)
    return f'{o}/{pid}.png'
