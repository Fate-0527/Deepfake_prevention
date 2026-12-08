# -*- coding: utf-8 -*-
"""1024 해상도 실험 그리드.
규약: 모든 행에 원본 소스 · 타겟 · 보호본 소스를 먼저 넣고, 그 뒤에 합성 결과를 붙인다.
사용: make_res1024_grid.py <run_dir> <out.png>
"""
import os, sys, csv, glob
from PIL import Image, ImageDraw, ImageFont

NOTO  = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
NOTOB = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
def F(sz, b=False):
    for i in (1, 0, 2):
        try: return ImageFont.truetype(NOTOB if b else NOTO, sz, index=i)
        except Exception: pass
    return ImageFont.load_default()

E = '/data2/deepfake/exp256'
SRC1024 = '/data2/deepfake/face_swap_dataset/source_celeba'
TGT1024 = '/data2/deepfake/face_swap_dataset/target_celeba'
CS, PAD, LAB, HDR, RL, MH = 360, 12, 58, 74, 42, 52
COLS = ['원본 소스', '타겟', '보호본 소스', '원본 합성', '보호본 합성']

def tgt_of(sid):
    for r in csv.DictReader(open(f'{E}/csv/clean_celeba.csv')):
        if r['pair_id'] == sid:
            return os.path.basename(r['target'].strip())
    return None

def cell(p):
    return Image.open(p).convert('RGB').resize((CS, CS), Image.LANCZOS)

def build(sid, prot256, prot1024, swapdir, models, out):
    t = tgt_of(sid)
    srcs = {'256': f'{E}/src256/celeba/{sid}.png', '1024': f'{SRC1024}/{sid}.png'}
    tgts = {'256': f'{E}/tgt256/celeba/{t}',       '1024': f'{TGT1024}/{t}'}
    prot = {'256': prot256, '1024': prot1024}
    nrow = len(models) * 2
    W = PAD + (CS + PAD) * 5
    H = HDR + len(models) * (MH + 2 * (RL + CS + LAB)) + PAD
    cv = Image.new('RGB', (W, H), (255, 255, 255)); d = ImageDraw.Draw(cv)
    d.text((PAD, 12), f'{sid} — 소스 해상도만 바꾼 헤드스왑', font=F(30, True), fill=(0, 0, 0))
    d.text((PAD, 50), f'타겟 {t} · τ_vae 0.65 / τ_id 0.65 · 타깃·하이퍼·시드 동일, 소스 해상도만 변수',
           font=F(19), fill=(90, 90, 90))
    y = HDR
    for m, mc, note in models:
        d.rectangle([0, y, W, y + MH - 8], fill=(245, 245, 245))
        d.text((PAD, y + 6), m, font=F(25, True), fill=mc)
        d.text((PAD + 170, y + 12), f'— {note}', font=F(19), fill=(110, 110, 110))
        y += MH
        for r in ['256', '1024']:
            paths = [srcs[r], tgts[r], prot[r],
                     f'{swapdir}/{m}/c{r}.png', f'{swapdir}/{m}/p{r}.png']
            d.text((PAD, y + 9), f'소스 {r}×{r}', font=F(21, True), fill=(30, 30, 30))
            for ci, p in enumerate(paths):
                x = PAD + ci * (CS + PAD)
                if os.path.exists(p):
                    cv.paste(cell(p), (x, y + RL))
                    sz = Image.open(p).size
                    d.text((x, y + RL + CS + 8), COLS[ci], font=F(19, True), fill=(45, 45, 45))
                    d.text((x, y + RL + CS + 32), f'{sz[0]}×{sz[1]}', font=F(17), fill=(120, 120, 120))
                else:
                    d.rectangle([x, y + RL, x + CS, y + RL + CS], outline=(200, 200, 200))
                    d.text((x + 10, y + RL + CS // 2), '없음', font=F(20), fill=(170, 170, 170))
                    d.text((x, y + RL + CS + 8), COLS[ci], font=F(19, True), fill=(150, 150, 150))
            y += RL + CS + LAB
    cv.save(out); print('저장', out, cv.size)

if __name__ == '__main__':
    R = sys.argv[1]; out = sys.argv[2]
    sid = open(f'{R}/ids.txt').read().split()[0]
    MODELS = [('qwen2511', (150, 50, 20), '입력을 무조건 1024 로 리사이즈'),
              ('klein9b',  (20, 70, 140), '1024² 이하는 그대로 통과')]
    build(sid,
          f'{E}/runs/combo_grid/out/main/C_V065_I065/{sid}.png',
          f'{R}/out/{sid}.png', f'{R}/swapout', MODELS, out)
