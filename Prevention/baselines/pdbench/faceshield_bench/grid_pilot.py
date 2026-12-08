# -*- coding: utf-8 -*-
"""Pilot grid (batch B): one grid per (method x dataset).
Rows = generators. Columns = Source | Protected-Source | Target | Clean-Swap | Protected-Swap."""
import os, json
from PIL import Image, ImageDraw, ImageFont
HERE=os.path.dirname(os.path.abspath(__file__))
L=json.load(open(f'{HERE}/bench_lists.json'))
GENS=['simswap','uniface','blendswap','diffface','diffswap','instantid','qwen2511','qwen2509','klein4b','klein9b']
METHODS=['faceshield','anti','disrupting','cmua','initiative','ours_t010','ours_t025']
COLS=['Source','Protected Source','Target','Clean Swap','Protected Swap']
CW=256; PAD=6; LBL=120; HDR=26
try: F=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",15)
except: F=ImageFont.load_default()
def load(p):
    try: return Image.open(p).convert('RGB').resize((CW,CW))
    except:
        im=Image.new('RGB',(CW,CW),(40,40,40)); ImageDraw.Draw(im).text((90,120),'MISSING',fill=(200,80,80),font=F); return im
os.makedirs(f'{HERE}/pilot_grids',exist_ok=True)
for ds in ('celebahq','vggface2hq'):
    src=L[ds]['source'][0]; tgt=L[ds]['target'][0]; pid=f'{ds}_000'
    for m in METHODS:
        prot_src=f'{HERE}/out/{ds}/{m}/protected/000.png'
        ncol=len(COLS); nrow=len(GENS)
        W=LBL+ncol*(CW+PAD)+PAD; H=HDR+nrow*(CW+PAD)+PAD
        grid=Image.new('RGB',(W,H),(18,18,18)); d=ImageDraw.Draw(grid)
        d.text((6,6),f'{m}  /  {ds}',fill=(255,220,80),font=F)
        for c,name in enumerate(COLS): d.text((LBL+c*(CW+PAD)+4,6),name,fill=(120,200,255),font=F)
        for r,g in enumerate(GENS):
            y=HDR+r*(CW+PAD)+PAD
            d.text((6,y+CW//2),g,fill=(230,230,230),font=F)
            cells=[load(src), load(prot_src), load(tgt),
                   load(f'{HERE}/pilot_swaps/clean_{ds}/{g}/{pid}.png'),
                   load(f'{HERE}/pilot_swaps/{m}_{ds}/{g}/{pid}.png')]
            for c,im in enumerate(cells):
                grid.paste(im,(LBL+c*(CW+PAD)+PAD,y))
        out=f'{HERE}/pilot_grids/grid_{m}_{ds}.png'; grid.save(out); print('saved',out)
print('GRIDS_DONE')
