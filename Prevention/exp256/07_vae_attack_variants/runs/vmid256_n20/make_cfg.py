# -*- coding: utf-8 -*-
"""vmid256_n20 config 생성기 (본실험 20장). 이미 있으면 덮어쓰지 않는다.
vmid256_p1/make_cfg.py 복사본 — 바뀐 것: 이름·경로, 이미지 20장(T5 와 같은 장·순서), 시드 기준 7730(T5 규약, img00000025 = k10 → 17730 = 파일럿과 같음),
파일럿 img00000025 보호본 8칸은 그대로 재사용(provenance), 비교 기준 must_match 에 seed 포함.
사용자 지시(11-17 03시경): "파일럿 실험 끝나면 메인실험까지 바로 진행해줘" — 본실험 승인.
[파일럿 설명] fxid256_n6/make_cfg.py 를 고친 복사본 — 칸 8개 = VAE(Qwen/FLUX.2) × 얼굴 마스크(켬/끔) × 신원 인코더(r50/IRSE-101), 스왑 10모델.
사용자 지시(11-17): "VAE 는 Qwen/FLUX 중 무엇, 얼굴 마스크는 써야 하나, ArcFace 인코더는 r50/irse 중 무엇 — FaceShield ε12 를 이기려면
어떤 방법이 좋은지 각각 20장(N=20)으로" → 설계 승인 "이대로 파일럿 작성". 이 런은 1장 파일럿, 20장 본실험은 파일럿 보고·승인 뒤 별도 런.
IR-SE50 은 CIDR·ISM 채점 인코더라 공격에 쓰지 않는다(누수) → IRSE-101(FaceShield·SimSwap 과 같은 가중치 b336459a, --irse_only)."""
import os, sys, json
E = "/data2/deepfake/exp256"; R = f"{E}/runs/vmid256_n20"
OUT = f"{R}/config.json"
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
fx = json.load(open(f"{E}/runs/fxid256_n6/config.json"))
remote = dict(fx["remote"], root="/home/deepfake/exp256_assist/vmid256_n20",
              gate="빈 메모리 ≥ 12000 MiB 이면 남의 작업과 겹쳐도 투입 (2026-11-17 사용자 지시 '공간 남으면 로컬이든 blackwell이든 중복으로')")
TV = {"qwen": 0.35, "flux2": 0.10}          # VAE 마다 쓸 수 있는 지점(잠재 cos 는 인코더마다 세기가 다르다)
TID = -0.40                                  # 두 신원 인코더 공통(ArcFace 계열 cos 는 의미가 같다)
def cell(vae, mask, enc):
    tag = ("Q" if vae == "qwen" else "F") + ("M" if mask else "N") + ("R" if enc == "r50" else "I")
    why = (f"VAE {'Qwen' if vae == 'qwen' else 'FLUX.2'} τ_vae {TV[vae]:.2f} · 얼굴 마스크 {'켬(얼굴영역 잠재 cos)' if mask else '끔(잠재 전체 cos)'} · "
           f"신원 {'w600k_r50' if enc == 'r50' else 'IRSE-101(FaceShield 와 같은 가중치·전처리)'} τ_id {TID:.2f}")
    return {"tag": tag, "tau_vae": TV[vae], "tau_id": TID, "vae": vae, "no_face_mask": (not mask),
            "r50_only": enc == "r50", "irse_only": enc == "irse", "intent": {"why": why}}
cells = [cell(v, m, e) for v in ("qwen", "flux2") for m in (True, False) for e in ("r50", "irse")]
assert [c["tag"] for c in cells] == ["QMR", "QMI", "QNR", "QNI", "FMR", "FMI", "FNR", "FNI"]
C = dict(fx)
C["common"] = dict(fx["common"], seed=7730)        # T5 규약: seed = 7730 + 1000·k (k = ids_main 위치), img00000025 = k10 → 17730
C.update({
 "name": "vmid256_n20",
 "plan": "사용자 지시 본실험 (11-17) — VAE(Qwen τ.35 / FLUX.2 τ.10) × 얼굴 마스크(켬/끔) × 신원 인코더(r50 / IRSE-101) τ_id −.40, 8칸 × 20장(T5 검증 20장) × 10모델, vmid256_p1 파일럿 다음",
 "purpose": "FaceShield ε12 를 지표로 이기려면 VAE 인코더·얼굴 마스크·신원 인코더를 각각 무엇으로 할지 정한다. 세 요인을 한 번에 바꾼 앞선 실험들(FLUX+마스크 해제 동시 적용)의 교란을 풀어 요인별 효과를 본다.",
 "question": "8칸 각각의 보호본 화질(PSNR·SSIM), 합성 교란(ISM·CIDR·합성 PSNR/SSIM), 보호본 합성 얼굴 인식(ArcFace·VGG-Face·FAR 0.1% 인식률)이 FaceShield ε12 대비 어디인가 — 요인별로 어느 수준이 이기는가(N=20).",
 "out_root": f"{R}/out",
 "cells": cells,
 "ids_file": f"{R}/ids_main.txt",
 "pilot": {"cells": [c["tag"] for c in cells], "ids_file": f"{R}/ids_pilot.txt", "override": {}, "run": f"{E}/runs/vmid256_p1",
           "why": "파일럿 = vmid256_p1(img00000025 × 8칸 × 10모델). 그 보호본 8장을 본실험에 그대로 쓴다(같은 스크립트·설정·시드 17730)."},
 "reference": {"desc": "t5_v035i005 — 같은 하이퍼·시드 규약(img00000025 seed 17730). r50_only·vae·마스크·τ 는 칸마다 의도적으로 다름",
               "script": f"{E}/runs/t5_v035i005/config.json",
               "must_match": ["eps", "eot_min", "steps", "bsearch", "c_init", "lr", "es_patience", "es_tol", "w_vae", "w_id", "eot_k", "seed"],
               "same_ids_file": f"{E}/runs/t5_v035i005/ids_main.txt"},
 "remote": remote,
 "swap_models": ["qwen2511", "qwen2509", "klein9b", "klein4b"],
})
C["manual"] = dict(fx["manual"])
C["manual"].update({
  "A3": "칸 8개 = 2×2×2 완전 요인: vae ∈ {qwen τ_vae .35, flux2 τ_vae .10} × no_face_mask ∈ {False, True} × 신원 ∈ {r50_only, irse_only}, τ_id −.40 공통, w_vae=w_id=1. "
        "irse_only = IRSE-101 ImageNet 정규화 → nearest 112(FaceShield 경로) 단독, r50 은 기록만. 마스크는 VAE 잠재에만 작용(신원 항과 무관).",
  "A4": "τ_vae 는 VAE 마다 '쓸 수 있는 지점'(Qwen .10 은 보호본 PSNR 24.9 로 못 씀, FLUX .10 은 PSNR ~43). FNR = fxid256_n6 FI040 과 같은 설정·시드라 재현 대조(L2 상대차 ≤ 5%). "
        "IRSE-101 τ_id −.40 의 비용은 미측정(FaceShield ε12 는 같은 장 IRSE-101 cos ≈ −.13~−.15) — viol·PSNR 로 보고하고 viol>0 도 버리지 않는다.",
  "A5": "seed 17730 + 1000·k (k = ids_main 위치 = 0) — img00000025 는 T5·FI040·irs256_p1 과 같은 시드 17730.",
  "B3": "img00000025 ↔ 타깃 img00029973 (정본 csv/clean_celeba.csv 역순 짝, 검증셋 val50 안). 1장 = 파일럿.",
  "C1": "비교 = FaceShield ε12(matrix256 같은 장, 각자 런의 clean 기준 CIDR). clean 합성 10모델은 T5(t5_v035i005)·t5fill256 사본(같은 엔진·같은 짝, provenance_copies.tsv). "
        "참고 대조: fxid256_n6 FI040(=FNR 재현), odeep256_p1·irs256_p1(다른 세션, 같은 장).",
  "C2": "보호본은 최선해(best-iterate). 제약 미달성(viol>0) 칸도 보고한다.",
  "C3": "답하는 질문: 세 요인 각각 어느 수준이 FaceShield ε12 대비 표 1~4 에서 이기는가(1장 = 후보·비용·파이프라인 점검). 답하지 않는 것: 채택(20장 본실험 필요).",
  "D1": "스왑 10모델: DiT 4(qwen2511·qwen2509·klein9b·klein4b, Blackwell run_cidr_cells, 빈 메모리 게이트) + GAN·Diff 6(로컬 1쌍 실행, 빈 메모리 ≥12000MiB 면 남의 작업과 겹쳐도 실행 — 11-17 사용자 지시).",
  "F1": "1장·256·CelebA-HQ 검증셋(val50). 파일럿이라 후보만 낸다.",
  "F2": "τ_vae 가 VAE 마다 달라 'VAE 효과'는 각자 쓸 수 있는 지점끼리의 비교다(같은 세기 비교 아님). 판정 = 모델별 CIDR 로 FS12 를 이긴 수 + 평균, 단 표 1 PSNR·SSIM 이 FS12 이상일 때만 승.",
})
C["manual"].update({
  "A5": "seed 7730 + 1000·k (k = ids_main 위치) — T5(t5_v035i005)와 같은 장·같은 순서라 장별 시드가 T5 와 같다. img00000025 = k10 → 17730 = vmid256_p1 파일럿 시드.",
  "B3": "20장 = T5 확인 20장(전부 검증셋 val50 안), 순서도 T5 와 같다. 타깃은 정본 csv/clean_celeba.csv 역순 짝(pairs/ 20개 대조 완료). FS12·clean 10모델 자산이 이미 있다.",
  "C1": "비교 = FaceShield ε12(matrix256 같은 20장, 각자 런의 clean 기준 CIDR). clean 합성 20장 × 10모델은 T5·t5fill256 사본(provenance_copies.tsv). img00000025 의 8칸 보호본은 vmid256_p1 사본(provenance.tsv, json args·시드 대조 후 반입).",
  "C3": "답하는 질문: 세 요인 각각 어느 수준이 FaceShield ε12 대비 표 1~4·인식률에서 이기는가(N=20). 답하지 않는 것: 테스트셋(test200) 성능 — 채택 뒤 별도.",
  "F1": "20장·256·CelebA-HQ 검증셋(val50). 테스트셋 결론 아님.",
  "D1": "스왑 10모델: DiT 4(Blackwell run_cidr_cells, 빈 메모리 게이트 + 다른 체인이 Blackwell 을 기다리면 양보) + GAN·Diff 6(로컬 1쌍 실행, 빈 메모리 ≥12000MiB 면 남의 작업과 겹쳐도 실행 — 11-17 사용자 지시).",
})
json.dump(C, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT}: {len(cells)}칸 {[c['tag'] for c in cells]}")
