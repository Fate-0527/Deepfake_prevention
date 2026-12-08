# -*- coding: utf-8 -*-
"""Comparison grid of ALL swap outputs vs baseline & no_VAE, grouped by experiment.
Run: python target_preserve/make_grid.py"""
import os, csv
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image

HERE=os.path.dirname(os.path.abspath(__file__)); OUTD=os.path.join(HERE,"outputs")
F =FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FB=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
d={r[0]:(r[1],r[2]) for r in list(csv.reader(open(os.path.join(HERE,"log.csv"))))[1:]}
def ism(name):
    s,t=d.get(name,("-","-")); return s,t

GREY="#6b7280"; ORANGE="#d98324"; GREEN="#1f8a5b"; TEAL="#2b7a9e"; NAVY="#1f3b57"
# section: (title, color, [ (file, caption, metric_str) ])
def sm(name, which="src"):
    s,t=ism(name); v=s if which=="src" else t
    return f"ISM_{which}={v}"
SECTIONS=[
 ("① 입력 & 기준선", GREY, [
    ("_input_source.png",  "SOURCE (보호대상 얼굴)", ""),
    ("_input_target.png",  "TARGET (장면/몸)", ""),
    ("baseline_clean.png", "Baseline 스왑 (무보호)", "ISM_src="+ism("baseline_clean.png")[0]+"  → 피해자 얼굴 나옴"),
    ("ref_ideal_no_VAE.png","no_VAE (latent 덮어쓰기)", "ISM_tgt="+ism("ref_ideal_no_VAE.png")[1]+"  → 타겟 유지(상한)"),
 ]),
 ("② '출력=타겟' 시도 (소스 노이즈, ε↑) — 전부 제3자로 감", ORANGE, [
    ("attack_eps016.png","face-region ε16", "src="+ism("attack_eps016.png")[0]+" / tgt="+ism("attack_eps016.png")[1]),
    ("attack_eps032.png","ε32", "src="+ism("attack_eps032.png")[0]+" / tgt="+ism("attack_eps032.png")[1]),
    ("attack_eps064.png","ε64", "src="+ism("attack_eps064.png")[0]+" / tgt="+ism("attack_eps064.png")[1]),
    ("attack_eps128.png","ε128 (Linf 115!)", "src="+ism("attack_eps128.png")[0]+" / tgt="+ism("attack_eps128.png")[1]),
 ]),
 ("③ 합성 차단 보호 (benign nullification) — clean 스왑", GREEN, [
    ("swap_protect_eps016.png",     "CW ε16",      sm("swap_protect_eps016.png")),
    ("swap_protect_eot_eps024.png", "EOT ε24",     sm("swap_protect_eot_eps024.png")),
    ("swap_protect_eotj_eps024.png","EOT+JPEG ε24",sm("swap_protect_eotj_eps024.png")),
    ("swap_protect_eotj_eps032.png","EOT+JPEG ε32",sm("swap_protect_eotj_eps032.png")),
 ]),
 ("④ 강건성: EOT+JPEG ε32 를 재압축 후 스왑", TEAL, [
    ("swap_protect_eotj_eps032.png",       "재압축 없음", sm("swap_protect_eotj_eps032.png")),
    ("swap_protect_eotj_eps032_jpeg75.png","JPEG q75",  sm("swap_protect_eotj_eps032_jpeg75.png")),
    ("swap_protect_eotj_eps032_jpeg50.png","JPEG q50",  sm("swap_protect_eotj_eps032_jpeg50.png")),
    ("swap_protect_eotj_eps032_rs.png",    "resize×0.5",sm("swap_protect_eotj_eps032_rs.png")),
 ]),
]

nrow=len(SECTIONS); ncol=4
fig=plt.figure(figsize=(15, 5.2*nrow)); fig.patch.set_facecolor("white")
gs=fig.add_gridspec(nrow, ncol, hspace=0.62, wspace=0.06, left=0.035, right=0.99, top=0.925, bottom=0.01)
row0ax=[]
for r,(stitle,scol,tiles) in enumerate(SECTIONS):
    for c,(fn,cap,met) in enumerate(tiles):
        ax=fig.add_subplot(gs[r,c])
        if c==0: row0ax.append(ax)
        p=os.path.join(OUTD,fn)
        try: ax.imshow(Image.open(p).convert("RGB"))
        except Exception as e: ax.text(0.5,0.5,"(missing)\n"+fn,ha="center")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color(scol); sp.set_linewidth(3)
        ax.set_title(cap, fontproperties=FB, fontsize=12, color=scol, pad=4)
        ax.set_xlabel(met, fontproperties=F, fontsize=10.5, color="#333")
fig.canvas.draw()
for (stitle,scol,_),ax0 in zip(SECTIONS,row0ax):
    y=ax0.get_position().y1
    fig.text(0.035, y+0.011, stitle, fontproperties=FB, fontsize=15, color=scol, ha="left", va="bottom")
fig.suptitle("노이즈 주입 실험 출력 비교  (baseline · no_VAE · 타겟시도 · 보호 · 강건성)",
             fontproperties=FB, fontsize=18, color=NAVY, y=0.965)
out=os.path.join(HERE,"grid.png"); fig.savefig(out, dpi=110); print("saved",out)
