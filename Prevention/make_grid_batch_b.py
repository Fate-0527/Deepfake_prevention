# -*- coding: utf-8 -*-
"""
배치 B — 방법별 그리드 (행 = 생성기, 열 = [소스, 보호소스, 타겟, 원본합성, 보호합성])
[방법 = Ours, CelebA-HQ]
"""
import os, sys, csv
from PIL import Image, ImageDraw, ImageFont

PAIR_ID = sys.argv[1] if len(sys.argv) > 1 else 'p000'
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else f'/data2/deepfake/main_exp/grids/grid_batch_b_{PAIR_ID}.jpg'

PAIRS_CSV = '/data2/deepfake/main_exp/meta/pairs_celebahq.csv'
rows = list(csv.DictReader(open(PAIRS_CSV)))
pair_info = next((r for r in rows if r['pair_id'] == PAIR_ID), rows[0])

MODELS = [
    ('SimSwap', 'simswap'),
    ('UniFace', 'uniface'),
    ('BlendFace', 'blendswap'),
    ('DiffSwap', 'diffswap'),
    ('DiffFace', 'diffface'),
    ('InstantID', 'instantid'),
    ('Klein-4B', 'klein4b'),
    ('Klein-9B', 'klein9b'),
    ('Qwen2511', 'qwen2511'),
    ('Qwen2509', 'qwen2509')
]

COLS = [
    ('소스 (S)', 'src'),
    ('보호소스 (P_ours)', 'p_ours'),
    ('타겟 (T)', 'tgt'),
    ('원본합성 (clean)', 'clean'),
    ('보호합성 (swap)', 'swap')
]

CELL = 240
HDR_H = 50
LABEL_W = 120
PAD = 4

W = LABEL_W + len(COLS) * (CELL + PAD) + PAD
H = HDR_H + len(MODELS) * (CELL + PAD) + PAD

canvas = Image.new('RGB', (W, H), (18, 18, 22))
d = ImageDraw.Draw(canvas)

# Fonts
font_title_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
if not os.path.exists(font_title_path):
    font_title_path = font_path = None

if font_title_path:
    f_title = ImageFont.truetype(font_title_path, 16)
    f_hdr = ImageFont.truetype(font_title_path, 14)
    f_label = ImageFont.truetype(font_title_path, 14)
    f_small = ImageFont.truetype(font_path, 12)
else:
    f_title = f_hdr = f_label = f_small = ImageFont.load_default()

# Header title
title_str = f"Batch B Grid [Ours / CelebA-HQ / Pair: {PAIR_ID}]"
d.text((PAD + 10, 14), title_str, fill=(240, 240, 245), font=f_title)

# Draw Column Headers
for ci, (col_name, _) in enumerate(COLS):
    x = LABEL_W + PAD + ci * (CELL + PAD)
    d.text((x + 10, 16), col_name, fill=(150, 200, 255), font=f_hdr)

# Process Rows
src_path = pair_info['source']
tgt_path = pair_info['target']

# Protected source path (B3 or main_exp attack_src)
p_ours_path = f"/data2/deepfake/enc100/B3/{PAIR_ID}.png"
if not os.path.exists(p_ours_path):
    p_ours_path = f"/data2/deepfake/main_exp/attack_src/celebahq/{PAIR_ID}.png"

for ri, (m_label, m_key) in enumerate(MODELS):
    y = HDR_H + ri * (CELL + PAD)
    
    # Model Row Label
    d.text((PAD + 10, y + CELL // 2 - 10), m_label, fill=(220, 220, 230), font=f_label)
    
    clean_path = f"/data2/deepfake/main_exp/clean/celebahq/{m_key}/{PAIR_ID}.png"
    
    # Check protected swap path
    swap_path = f"/data2/deepfake/enc100/swaps/B3/{m_key}/{PAIR_ID}.png"
    if not os.path.exists(swap_path):
        swap_path = f"/data2/deepfake/enc100/swaps/B2/{m_key}/{PAIR_ID}.png"
    if not os.path.exists(swap_path):
        swap_path = f"/data2/deepfake/bench_m15/{m_key}_ours_t010/{PAIR_ID}.png"
        
    for ci, (_, c_key) in enumerate(COLS):
        x = LABEL_W + PAD + ci * (CELL + PAD)
        
        p = None
        if c_key == 'src': p = src_path
        elif c_key == 'p_ours': p = p_ours_path
        elif c_key == 'tgt': p = tgt_path
        elif c_key == 'clean': p = clean_path
        elif c_key == 'swap': p = swap_path
        
        if p and os.path.exists(p):
            try:
                im = Image.open(p).convert('RGB').resize((CELL, CELL), Image.LANCZOS)
                canvas.paste(im, (x, y))
            except Exception:
                d.rectangle([x, y, x + CELL, y + CELL], fill=(45, 30, 30))
                d.text((x + 20, y + CELL // 2), 'error', fill=(200, 100, 100), font=f_small)
        else:
            d.rectangle([x, y, x + CELL, y + CELL], fill=(35, 35, 40))
            status_text = 'in progress' if c_key == 'swap' else 'missing'
            d.text((x + 20, y + CELL // 2), status_text, fill=(180, 180, 120) if status_text == 'in progress' else (180, 100, 100), font=f_small)

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
canvas.save(OUT_PATH, quality=92)
print(f"GRID_GENERATED: {OUT_PATH} ({W}x{H})")
