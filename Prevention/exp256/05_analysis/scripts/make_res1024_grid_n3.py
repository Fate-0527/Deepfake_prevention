# -*- coding: utf-8 -*-
"""res1024_n3 그리드. 규약: 원본 소스 · 타겟 · 보호본 소스 먼저, 그 뒤 합성 결과."""
import os, sys, csv
from PIL import Image, ImageDraw, ImageFont
NOTO='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
NOTOB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
def F(sz,b=False):
    for i in (1,0,2):
        try: return ImageFont.truetype(NOTOB if b else NOTO,sz,index=i)
        except Exception: pass
    return ImageFont.load_default()
E='/data2/deepfake/exp256'; R=E+'/runs/res1024_n3'
SRC1024='/data2/deepfake/face_swap_dataset/source_celeba'
TGT1024='/data2/deepfake/face_swap_dataset/target_celeba'
CS,PAD,LAB,HDR,RL,MH=340,12,58,74,42,50
COLS=['원본 소스','타겟','보호본 소스','원본 합성','보호본 합성']
MODELS=[('qwen2511',(150,50,20),'입력을 무조건 1024 로 리사이즈'),
        ('klein9b',(20,70,140),'1024² 이하는 그대로 통과')]
def tgt_of(sid):
    for r in csv.DictReader(open(f'{E}/csv/clean_celeba.csv')):
        if r['pair_id']==sid: return os.path.basename(r['target'].strip())
def cell(p): return Image.open(p).convert('RGB').resize((CS,CS),Image.LANCZOS)
def build(sid,cidr,out):
    t=tgt_of(sid)
    srcs={'256':f'{E}/src256/celeba/{sid}.png','1024':f'{SRC1024}/{sid}.png'}
    tgts={'256':f'{E}/tgt256/celeba/{t}','1024':f'{TGT1024}/{t}'}
    prot={'256':f'{E}/runs/confirm20/out/main/C_V065_I065/{sid}.png','1024':f'{R}/out/{sid}.png'}
    W=PAD+(CS+PAD)*5; H=HDR+len(MODELS)*(MH+2*(RL+CS+LAB))+PAD
    cv=Image.new('RGB',(W,H),(255,255,255)); d=ImageDraw.Draw(cv)
    d.text((PAD,12),f'{sid} — 소스 해상도만 바꾼 헤드스왑',font=F(29,True),fill=(0,0,0))
    d.text((PAD,50),f'타겟 {t} · τ 0.65/0.65 · 1024 는 bsearch=10, 256 은 bsearch=40',font=F(18),fill=(90,90,90))
    y=HDR
    for m,mc,note in MODELS:
        d.rectangle([0,y,W,y+MH-8],fill=(245,245,245))
        d.text((PAD,y+5),m,font=F(24,True),fill=mc)
        d.text((PAD+165,y+11),f'— {note}',font=F(18),fill=(110,110,110))
        y+=MH
        for r in ['256','1024']:
            paths=[srcs[r],tgts[r],prot[r],f'{R}/swapout/{m}/{sid}_c{r}.png',f'{R}/swapout/{m}/{sid}_p{r}.png']
            c=cidr.get((m,r))
            d.text((PAD,y+9),f'소스 {r}×{r}',font=F(20,True),fill=(30,30,30))
            if c is not None:
                col=(20,110,60) if c>0.1 else (190,60,30)
                d.text((PAD+130,y+11),f'CIDR {c:+.3f}',font=F(19,True),fill=col)
            for ci,p in enumerate(paths):
                x=PAD+ci*(CS+PAD)
                if os.path.exists(p):
                    cv.paste(cell(p),(x,y+RL)); sz=Image.open(p).size
                    d.text((x,y+RL+CS+8),COLS[ci],font=F(18,True),fill=(45,45,45))
                    d.text((x,y+RL+CS+31),f'{sz[0]}×{sz[1]}',font=F(16),fill=(120,120,120))
                else:
                    d.rectangle([x,y+RL,x+CS,y+RL+CS],outline=(200,200,200))
                    d.text((x+10,y+RL+CS//2),'없음',font=F(19),fill=(170,170,170))
            y+=RL+CS+LAB
    cv.save(out); print('저장',out,cv.size)
if __name__=='__main__':
    import json
    CID=json.load(open(sys.argv[1]))
    for sid in sys.argv[2:]:
        build(sid,{(m,r):CID[sid][f'{m}_{r}'] for m in ['qwen2511','klein9b'] for r in ['256','1024']},
              f'{R}/grid_{sid}.png')
