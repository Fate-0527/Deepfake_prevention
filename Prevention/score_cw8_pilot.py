# -*- coding: utf-8 -*-
"""CW-8 파일럿 채점 (n=9) — 같은 9장 위에서 방어 기법을 직접 비교.

evaluate_experiments_13_14.py 와 동일한 지표 정의를 쓰되, 대상을 9장으로 좁히고
'ours' 를 두 갈래로 나눈다:
  ours_g4   : 기존 무예산 G4 (Linf 중앙 120) — 표 2/3에 실린 그 자산
  ours_cw8  : 예산제약 CW-8  (Linf = 8)  — 논문이 실제로 기술한 기법
  ours_eps12: 예산제약 CW-12 (Linf = 12) — FaceShield 와 동일 예산
  ours_eot8  : CW-8 + EOT(K=4) + irse2 3항 max
  ours_eotonly: CW-8 + EOT(K=4), irse2 없음 (ID 2항) - VAE 하락 원인 판별용
  ours_cwfree: 무예산 CW (--eps 255, Linf 중앙 180) — 같은 코드/백본/이미지에서
               예산만 제거한 조건. ours_g4 는 백본 3개·EOT·이분탐색이 함께 달라
               예산 효과가 분리되지 않으므로 이 행이 정확한 대조군이다.

  ISM  = cos(ArcFace(swap_prot), ArcFace(source))
  CIDR = 1 - (1 - ISM_clean) / (1 - ISM_prot)

n=9 는 방향 판단용이다. 논문 수치가 아니며, 이미지별 편차가 커서 소수점 둘째
자리를 논할 수 없다. 개별 값도 함께 출력해 편차를 직접 보이게 한다.
"""

import os, sys, glob, json
import numpy as np
import cv2
from insightface.app import FaceAnalysis

SRC = "/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/sources_celebahq"
MODELS = ["simswap", "uniface", "instantid", "diffswap", "blendswap",
          "qwen2509", "qwen2511", "klein4b", "klein9b"]
FAMILY = {"simswap": "GAN", "uniface": "GAN",
          "instantid": "Diffusion", "diffswap": "Diffusion", "blendswap": "Diffusion",
          "qwen2509": "VAE-Edit", "qwen2511": "VAE-Edit",
          "klein4b": "VAE-Edit", "klein9b": "VAE-Edit"}
VAE = {"qwen2509", "qwen2511", "klein4b", "klein9b"}


def path_of(defense, model, sid):
    if defense == "clean":
        return f"/data2/deepfake/clean_swaps_m15/{model}/{sid}.png"
    if defense == "ours_cw8":
        return f"/data2/deepfake/cw8pilot/{model}/{sid}.png"
    if defense == "ours_eps12":
        return f"/data2/deepfake/eps12pilot/{model}/{sid}.png"
    if defense == "ours_cwfree":
        return f"/data2/deepfake/cwfreepilot/{model}/{sid}.png"
    if defense == "ours_eot8":
        return f"/data2/deepfake/eot8pilot/{model}/{sid}.png"
    if defense == "ours_eotonly":
        return f"/data2/deepfake/eotonlypilot/{model}/{sid}.png"
    if defense == "ours_cvae600":
        return f"/data2/deepfake/cvae600pilot/{model}/{sid}.png"
    if defense == "ours_dualeot":
        return f"/data2/deepfake/dualeotpilot/{model}/{sid}.png"
    if defense == "ours_g360":
        return f"/data2/deepfake/g360pilot/{model}/{sid}.png"
    if defense == "ours_both":
        return f"/data2/deepfake/bothpilot/{model}/{sid}.png"
    if defense in ("ours_t010", "ours_t025"):
        return f"/data2/deepfake/bench_m15/{model}_{defense}/{sid}.png"
    if defense == "ours_g4":
        return (f"/data2/deepfake/g4swaps/{model}/{sid}.png" if model in VAE
                else f"/data2/deepfake/idonly_swaps/g4b_{model}/{sid}.png")
    if defense == "faceshield":
        return f"/data2/deepfake/bench_m15/{model}_faceshield/{sid}.png"
    if defense == "dfrap":
        return f"/data2/deepfake/bench_m15/{model}_dfrap/{sid}.png"
    return None


print("ArcFace(antelopev2) 로딩...", flush=True)
IR = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
if not os.path.isdir(IR):
    IR = "/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"],
                   allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(320, 320))
app.det_model.det_thresh = 0.05

_cache = {}


def emb(p):
    if not p or not os.path.exists(p):
        return None
    if p in _cache:
        return _cache[p]
    im = cv2.imread(p)
    if im is None:
        _cache[p] = None
        return None
    faces = app.get(im)
    if not faces:
        _cache[p] = None
        return None
    best = max(faces, key=lambda x: (x["bbox"][2] - x["bbox"][0]) * (x["bbox"][3] - x["bbox"][1]))
    e = np.asarray(best["embedding"], np.float32)
    e = e / np.linalg.norm(e)
    _cache[p] = e
    return e


def cos(a, b):
    return None if a is None or b is None else float(np.dot(a, b))


def main():
    ids = sorted(os.path.splitext(os.path.basename(p))[0]
                 for p in glob.glob("/tmp/cw8pilot_src/*.png"))
    if not ids:
        g4 = {os.path.splitext(f)[0] for f in os.listdir("/data2/deepfake/g4_full")}
        cw = {os.path.splitext(f)[0] for f in
              os.listdir("/data2/deepfake/fsbench/prot/celebahq_test2824_cw8") if f.endswith(".png")}
        ids = sorted(g4 & cw)
    print(f"파일럿 대상 {len(ids)}장: {ids}\n", flush=True)

    defenses = ["clean", "faceshield", "ours_g4", "ours_eotonly",
                "ours_dualeot", "ours_g360", "ours_both"]
    src_emb = {i: emb(os.path.join(SRC, i + ".png")) for i in ids}

    rows = []
    for m in MODELS:
        ism = {}
        for d in defenses:
            vals = []
            for i in ids:
                s = cos(emb(path_of(d, m, i)), src_emb[i])
                if s is not None:
                    vals.append(s)
            ism[d] = (float(np.mean(vals)) if vals else None, len(vals))
        base = ism["clean"][0]
        for d in defenses:
            v, n = ism[d]
            cidr = None
            if v is not None and base is not None and abs(1 - v) > 1e-9:
                cidr = 1.0 - (1.0 - base) / (1.0 - v)
                cidr = max(cidr, 0.0)
            rows.append({"model": m, "family": FAMILY[m], "defense": d,
                         "ISM": v, "CIDR": cidr, "n": n})

    # ---- 출력 ----
    print(f"{'모델':11s} {'계열':10s} " + "".join(f"{d:>13s}" for d in defenses))
    print("-" * (21 + 13 * len(defenses)))
    for m in MODELS:
        r = {x["defense"]: x for x in rows if x["model"] == m}
        cells = []
        for d in defenses:
            v = r[d]["ISM"]
            cells.append("     결측  " if v is None or r[d]["n"] == 0 else f"{v:13.3f}")
        print(f"{m:11s} {FAMILY[m]:10s} " + "".join(cells) + "   <- ISM")
        cells = []
        for d in defenses:
            c = r[d]["CIDR"]
            cells.append("     결측  " if c is None else f"{c:13.3f}")
        print(f"{'':11s} {'':10s} " + "".join(cells) + "   <- CIDR")

    print("\n계열별 / 전체 평균 CIDR")
    print(f"{'방어':12s} {'GAN':>9s} {'Diffusion':>11s} {'VAE-Edit':>10s} {'전체':>9s}")
    print("-" * 55)
    for d in defenses:
        cs = {}
        for fam in ["GAN", "Diffusion", "VAE-Edit"]:
            v = [x["CIDR"] for x in rows
                 if x["defense"] == d and x["family"] == fam and x["CIDR"] is not None]
            cs[fam] = np.mean(v) if v else None
        allv = [x["CIDR"] for x in rows if x["defense"] == d and x["CIDR"] is not None]
        f = lambda x: "     결측" if x is None else f"{x:9.3f}"
        print(f"{d:12s} {f(cs['GAN'])} {f(cs['Diffusion']):>11s} "
              f"{f(cs['VAE-Edit']):>10s} {f(np.mean(allv) if allv else None)}")

    out = "/data2/deepfake/DeepFake_Prevention/Prevention/paper/results/cw8_pilot_n9.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump({"ids": ids, "rows": rows}, fh, indent=1)
    print(f"\n저장: {out}")
    print("주의: n=9. 대역 판단용이며 논문 수치가 아니다.")


if __name__ == "__main__":
    main()
