# -*- coding: utf-8 -*-
import csv, sys, collections, numpy as np
R = list(csv.DictReader(open(sys.argv[1])))
M = ["dfrap", "fs8", "fs12", "init", "anti", "cmua", "o800e8"]
LAB = {"dfrap": "DF-RAP", "fs8": "FS ε8", "fs12": "FS ε12", "init": "Initiative", "anti": "Anti-Forgery",
       "cmua": "CMUA", "o800e8": "Ours CW-8"}
ENC = [("irse", "IRSE-101", "SimSwap · DiffFace", "FS(ArcFace50·100) · DF-RAP(SimSwap)", "cos"),
       ("blend", "BlendFace iresnet100", "BlendSwap", "–", "cos"),
       ("g360", "glint360k r100", "DiffSwap · InstantID", "–", "cos"),
       ("r50", "w600k r50", "(10모델 중 없음)", "Ours CW", "cos"),
       ("vq", "Qwen-Image VAE", "Qwen 2509 · 2511", "Ours CW", "rel"),
       ("vf", "FLUX.2 VAE", "Klein 4B · 9B", "–", "rel")]
g = collections.defaultdict(list)
for r in R: g[r["method"]].append(r)
print("n:", {m: len(g[m]) for m in M})
d = np.array([abs(float(r["g360"]) - float(r["glint"])) for r in R])
print(f"glint360k_r100(DiffSwap) vs antelopev2 glintr100(InstantID) |cos 차| 최대 {d.max():.1e} 중앙 {np.median(d):.1e}")
print()
print("| 인코더 | 쓰는 모델 | 공격한 방어 | " + " | ".join(LAB[m] for m in M) + " |")
print("|---|---|---|" + "---:|" * len(M))
for k, name, models, atk, kind in ENC:
    vals = []
    for m in M:
        x = np.array([float(r[k]) for r in g[m]])
        vals.append(f"{x.mean():.3f}")
    unit = "cos↑=안 움직임" if kind == "cos" else "‖Δz‖/‖z‖ ↓=안 움직임"
    print(f"| {name} ({unit}) | {models} | {atk} | " + " | ".join(vals) + " |")
print()
# 같은 사람 판정선 아래로 떨어진 비율 (cos < 0.3, 참고용)
print("cos<0.30 비율")
for k, name, *_ , kind in ENC:
    if kind != "cos": continue
    print(name, {LAB[m]: f"{np.mean([float(r[k]) < 0.30 for r in g[m]]):.0%}" for m in M})
