# -*- coding: utf-8 -*-
"""임의의 보호본 세트에 대한 신원 식별률 (실험 1.2 프로토콜, 파일럿용).

evaluate_table2_2824.py 와 같은 갤러리·같은 채점 규칙을 쓰되, 질의를 테스트
분할 2,824장으로 고정하지 않고 **주어진 디렉터리에 있는 것만** 쓴다. 설정별
보호본이 9장 / 112장씩만 있는 파일럿 단계에서 Acc@1 을 싸게 비교하기 위한 것.

  갤러리 : CelebA-HQ 30,000장 전체 = 6,217 신원 (캐시 재사용, LOO)
  질의   : --query_dir 안의 png (sid 는 파일명)
  지표   : Acc@1 / Acc@5 (낮을수록 은닉 성공) + cos(보호,클린) 참고값

n 이 작으면 Acc 는 매우 거칠다 (n=9 면 한 장이 11%p). 대역 판단용이다.

사용:
  python score_identification.py --query_dir /data2/deepfake/g4_full --label G4
  python score_identification.py --query_dir A --query_dir B ...  (여러 개 비교)
"""

import os, sys, glob, json, argparse

if os.environ.get("T2_ALLOW_GPU", "0") != "1":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import cv2

MAPPING = "/data2/FaceDataset/CelebA_HQ/CelebA-HQ-to-CelebA-mapping.txt"
IDENTITY = "/data2/FaceDataset/CelebA_HQ/identity_CelebA.txt"
CACHE = ("/data2/deepfake/DeepFake_Prevention/Prevention/paper/results/"
         "emb_cache/arcface__celebahq_clean_loo.npz")
SRC_HQ = "/data2/FaceDataset/CelebA_HQ/1024"


def load_ids():
    f2i = {}
    for line in open(IDENTITY):
        p = line.split()
        if len(p) == 2:
            f2i[p[0]] = int(p[1])
    hq2id = {}
    for line in open(MAPPING).readlines()[1:]:
        p = line.split()
        if len(p) >= 3 and p[2] in f2i:
            hq2id[f"img{int(p[0]):08d}"] = f2i[p[2]]
    return hq2id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query_dir", action="append", required=True)
    ap.add_argument("--label", action="append", default=None)
    ap.add_argument("--limit_sids", default=None,
                    help="이 파일의 sid 목록으로 질의를 제한 (설정 간 공정 비교용)")
    args = ap.parse_args()

    labels = args.label or [os.path.basename(d.rstrip("/")) for d in args.query_dir]
    while len(labels) < len(args.query_dir):
        labels.append(os.path.basename(args.query_dir[len(labels)].rstrip("/")))

    hq2id = load_ids()
    if not os.path.exists(CACHE):
        sys.exit(f"[FATAL] 갤러리 캐시 없음: {CACHE}\n"
                 "        먼저 evaluate_table2_2824.py --defense clean 을 돌릴 것.")
    z = np.load(CACHE)
    gal = {k: z[k] for k in z.files}
    print(f"갤러리 캐시 {len(gal)}장 로드", flush=True)

    keep = None
    if args.limit_sids:
        keep = {l.strip() for l in open(args.limit_sids) if l.strip()}

    # 신원별 합/개수 (LOO 를 위해 질의 자신을 빼낼 수 있게)
    ids = sorted({hq2id[k] for k in gal if k in hq2id and gal[k].size})
    pos = {v: i for i, v in enumerate(ids)}
    dim = next(v.shape[0] for v in gal.values() if v.size)
    sums = np.zeros((len(ids), dim), np.float32)
    cnts = np.zeros(len(ids), np.float32)
    for k, e in gal.items():
        if e.size and k in hq2id:
            i = pos[hq2id[k]]
            sums[i] += e
            cnts[i] += 1
    ids_arr = np.asarray(ids)
    print(f"갤러리 신원 {len(ids)}개\n", flush=True)

    from insightface.app import FaceAnalysis
    IR = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
    app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"],
                       allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=-1, det_size=(320, 320))
    app.det_model.det_thresh = 0.05

    def emb(p):
        im = cv2.imread(p)
        if im is None:
            return None
        f = app.get(im)
        if not f:
            return None
        b = max(f, key=lambda x: (x["bbox"][2] - x["bbox"][0]) * (x["bbox"][3] - x["bbox"][1]))
        e = np.asarray(b["embedding"], np.float32)
        return e / np.linalg.norm(e)

    print(f"{'설정':26s} {'n':>4s} {'Acc@1':>7s} {'Acc@5':>7s} {'cos(보호,클린)':>14s}")
    print("-" * 64)
    out = []
    for d, lab in zip(args.query_dir, labels):
        pngs = sorted(glob.glob(os.path.join(d, "*.png")))
        top1 = top5 = n = 0
        coss = []
        for p in pngs:
            sid = os.path.splitext(os.path.basename(p))[0]
            if keep and sid not in keep:
                continue
            if sid not in hq2id or sid not in gal or not gal[sid].size:
                continue
            q = emb(p)
            if q is None:
                continue
            coss.append(float(np.dot(q, gal[sid])))
            i = pos[hq2id[sid]]
            S = sums.copy(); C = cnts.copy()
            S[i] -= gal[sid]; C[i] -= 1          # leave-one-out
            m = C > 0
            if not m[i]:
                continue                          # 싱글턴 신원은 원리상 매칭 불가
            M = S[m] / C[m, None]
            M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
            order = np.argsort(-(M @ q))[:5]
            r = ids_arr[m][order]
            n += 1
            if r[0] == hq2id[sid]:
                top1 += 1
            if hq2id[sid] in r:
                top5 += 1
        if n == 0:
            print(f"{lab:26s} {'-':>4s}  (채점 가능 질의 없음)")
            continue
        import statistics as st
        print(f"{lab:26s} {n:4d} {top1/n*100:6.1f}% {top5/n*100:6.1f}% "
              f"{st.median(coss):14.4f}")
        out.append({"label": lab, "dir": d, "n": n,
                    "acc1": round(top1 / n, 4), "acc5": round(top5 / n, 4),
                    "cos_median": round(st.median(coss), 4)})

    o = "/data2/deepfake/DeepFake_Prevention/Prevention/paper/results/ident_pilot.json"
    json.dump(out, open(o, "w"), indent=1)
    print(f"\n저장: {o}")


if __name__ == "__main__":
    main()
