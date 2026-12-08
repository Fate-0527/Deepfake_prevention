# -*- coding: utf-8 -*-
"""Plot the eps-feasibility frontier from log.csv:
ISM_tgt and ISM_src vs eps, with baseline (clean swap) and no_VAE (ideal target-preserve) refs.
Run (protect_image env has matplotlib): python target_preserve/frontier_plot.py
"""
import os, csv, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=os.path.dirname(os.path.abspath(__file__))
rows=list(csv.reader(open(os.path.join(HERE,"log.csv"))))[1:]
d={r[0]: (float(r[1]) if r[1]!='-' else None, float(r[2]) if r[2]!='-' else None) for r in rows}

eps=[]; ism_src=[]; ism_tgt=[]
for name,(s,t) in sorted(d.items()):
    m=re.match(r"attack_eps(\d+)\.png", name)
    if m: eps.append(int(m.group(1))); ism_src.append(s); ism_tgt.append(t)
order=sorted(range(len(eps)), key=lambda i: eps[i])
eps=[eps[i] for i in order]; ism_src=[ism_src[i] for i in order]; ism_tgt=[ism_tgt[i] for i in order]

base_s, base_t = d.get("baseline_clean",(0.57,0.07))
ideal_s, ideal_t = d.get("ref_ideal_no_VAE",(0.17,0.65))

fig,ax=plt.subplots(figsize=(8,5.2)); fig.patch.set_facecolor("white")
ax.plot(eps, ism_tgt, "-o", color="#1f8a70", lw=2.2, ms=7, label="ISM_tgt (output = TARGET? goal ↑)")
ax.plot(eps, ism_src, "-o", color="#c0392b", lw=2.2, ms=7, label="ISM_src (source leftover, ↓ = removed)")
ax.axhline(ideal_t, ls="--", color="#1f8a70", alpha=.6, lw=1.5)
ax.text(eps[-1], ideal_t+.01, f"no_VAE ideal target-preserve ISM_tgt={ideal_t:.2f}", color="#1f8a70", ha="right", fontsize=9)
ax.axhline(base_t, ls=":", color="#777", alpha=.7, lw=1.3)
ax.text(eps[0], base_t+.01, f"clean-swap ISM_tgt={base_t:.2f}", color="#777", fontsize=9)
ax.axhline(0.30, ls=":", color="#999", alpha=.5)
ax.text(eps[0], 0.31, "ArcFace same-person threshold ≈0.30", color="#999", fontsize=8)
ax.set_xlabel("perturbation budget  ε  (/255,  Linf)"); ax.set_ylabel("ArcFace cosine (ISM)")
ax.set_title("Target-preservation feasibility frontier (Qwen headswap, face-region attack)")
ax.set_xticks(eps); ax.grid(alpha=.25); ax.legend(loc="center right", fontsize=9)
ax.set_ylim(-0.15, 0.75)
fig.tight_layout(); out=os.path.join(HERE,"frontier.png"); fig.savefig(out, dpi=130)
print("saved", out)
print(f"{'eps':>6}{'ISM_src':>10}{'ISM_tgt':>10}")
for e,s,t in zip(eps,ism_src,ism_tgt): print(f"{e:>6}{s:>10.3f}{t:>10.3f}")
