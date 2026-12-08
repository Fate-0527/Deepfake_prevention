# -*- coding: utf-8 -*-
"""irs256_p1 config 생성기 (설정값은 여기 한 곳에만). 이미 있으면 덮어쓰지 않는다.
odeep256_p1/config.json 을 바탕으로 — 바뀐 것: 이름·경로, 스크립트 attack_cw_lowpass.py(원본에 --lowpass 만 추가),
칸 2개 = IRSE-101 단독(FaceShield 와 같은 인코더) τ_id −.15 · −.30. 기준 칸(r50 × .35/.05)은 T5 V035_I005 img00000025 그대로.
[11-17 수정] 처음엔 2×2(저주파 제약 × 인코더)였으나 로컬 시험(800스텝 1라운드, --lowpass fs)에서 s_vae .639(목표 .35)·PSNR 32.9·SSIM .894
·8×8 블록 무늬로 T5 보다 나빠 저주파 칸(LPF_R50·LPF_IRS)은 원격에 올리지 않는다. 스크립트는 lowpass none 이라 원본과 같은 계산.
하이퍼·시드(17730)·EOT·마스크는 T5 와 같다."""
import os, sys, json
E = "/data2/deepfake/exp256"; R = f"{E}/runs/irs256_p1"
OUT = f"{R}/config.json"
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
p1 = json.load(open(f"{E}/runs/odeep256_p1/config.json"))
common = dict(p1["common"])                      # r50_only True, seed 17730, eps 8, bsearch 10, c_init 1000, lr .003, steps 800, EOT 4/.25
def cell(tag, tv, ti, lp, enc, why):
    c = {"tag": tag, "tau_vae": tv, "tau_id": ti, "lowpass": lp, "intent": {"why": why}}
    if enc == "irse": c.update(r50_only=False, irse_only=True)
    return c
_dropped = [
 cell("LPF_R50", 0.35, 0.05, "fs", "r50",
      "T5 와 같은 τ·인코더에 δ 저주파 매개화(FaceShield 가우시안 9/σ5 + 8×8 DCT 저역)만 더함. 무늬가 사라지고 SSIM 이 오르는지, τ_vae .35 에 닿는지(PSNR 비용)."),
] + [
 cell("LPF_IRS_unused", 0, 0, "fs", "irse", "")]
cells = [
 cell("IRS_IM015", 0.35, -0.15, "none", "irse",
      "신원 항을 FaceShield 와 같은 IRSE-101(b336459a, ImageNet 정규화 → nearest 112) 단독으로. τ_id −.15 = FS12 의 같은 장 IRSE-101 cos(−.13 FS100 경로 / −.15 FS50 경로). SimSwap·DiffFace 가 뒤집히는지."),
 cell("IRS_IM030", 0.35, -0.30, "none", "irse",
      "같은 인코더로 더 깊게(−.30). 우리 s_i 는 EOT 4뷰 평균이라 FS 의 단일 경로 값보다 덜 듣을 수 있다 — 용량 반응."),
]
C = dict(p1)
C.update({
 "name": "irs256_p1",
 "plan": "사용자(11-17) 'ArcFace 인코더를 FaceShield 와 같게' → IRSE-101 단독 2칸 1장 × 10모델 파일럿. (저주파 제약은 로컬 시험에서 기각 — make_cfg 머리말)",
 "purpose": "우리 δ 는 고주파(주기≤4px 52%)라 PSNR 이 FS12 와 같아도 SSIM .908 < .960 이고 육안 고리 무늬가 보인다. FS 와 같은 저주파 필터로 표 1 을 따라잡는지, FS 인코더로 SimSwap·DiffFace 를 뒤집는지 본다.",
 "question": "저주파 매개화로 SSIM·LPIPS·육안 무늬가 FS12 수준이 되는가(τ_vae .35 도달·PSNR 비용 포함), IRSE-101 단독 τ_id −.15 로 SimSwap·DiffFace 가 FS12 를 넘는가, 두 효과가 겹치는가.",
 "script": "/data2/deepfake/DeepFake_Prevention/Prevention/attack_cw_lowpass.py",
 "out_root": f"{R}/out",
 "common": common,
 "cells": cells,
 "ids_file": f"{R}/ids_main.txt",
 "pilot": {"cells": ["IRS_IM015"], "ids_file": f"{R}/ids_pilot.txt", "override": {},
           "why": "1장 자체가 파일럿(사용자 규칙: 1장 × 여러 모델). 기준 칸 = T5 V035_I005 img00000025(같은 하이퍼·시드, lowpass none·r50)."},
 "reference": {"desc": "t5_v035i005 — 같은 하이퍼·시드 규약(img00000025 seed 17730). r50_only 는 IRSE 칸에서 의도적으로 다름",
               "script": f"{E}/runs/t5_v035i005/config.json",
               "must_match": ["eps", "eot_min", "steps", "bsearch", "c_init", "lr", "es_patience", "es_tol", "w_vae", "w_id", "eot_k"]},
 "remote": dict(p1["remote"], root="/home/deepfake/exp256_assist/irs256_p1"),
})
C["manual"] = dict(p1["manual"])
C["manual"].update({
 "A3": "두 칸 모두 w_vae=w_id=1, 얼굴 마스크, irse_only(IRSE-101 ImageNet 정규화 → nearest 112 = FaceShield 100 경로; r50 은 기록만), lowpass none(원본과 같은 계산). τ_vae .35, τ_id 만 다름.",
 "A4": "IRSE-101 의 τ_id 비용은 미측정(r50 은 0.1당 ~0.3dB). viol·PSNR 로 보고 viol>0 도 버리지 않는다.",
 "A5": "seed 17730 = T5 의 img00000025 실효 시드. 1장이라 k=0.",
 "C1": "비교 = T5 V035_I005 img00000025(r50 × .35/.05), FaceShield ε12(matrix256 같은 장), odeep256_p1 4칸(r50 τ 심화, 참고). clean 합성은 odeep256_p1 사본(=T5·t5fill 사본) → 모든 칸이 같은 clean 공유.",
 "C3": "답하는 질문: 신원 항을 FaceShield 와 같은 IRSE-101 로 바꾸면 FS12 대비 진 칸(SimSwap·DiffFace·UniFace·VGG)이 뒤집히는가, 대신 DiT·Klein 에서 잃는 것은(1장, 후보만). 답하지 않는 것: 채택(20장 확인 필요), 표 1 화질.",
 "D1": "스왑 10모델: DiT 4(Blackwell run_cidr_cells) + GAN·Diff 6(로컬, 사용자 11-17 지시로 남의 작업과 겹쳐도 실행 — 빈 메모리 ≥12000MiB 만 확인).",
})
json.dump(C, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT}: {len(cells)}칸")
