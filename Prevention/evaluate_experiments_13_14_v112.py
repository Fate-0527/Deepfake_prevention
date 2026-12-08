# -*- coding: utf-8 -*-
"""[112장 정본] Experiment 1.3 & 1.4 — Ours=확정설정(eps8+EOT, 2백본), FaceShield 512/1024 병기.

Comprehensive Evaluation for Experiment 1.3 & 1.4
Option A (9 Generator Models x 7 Defense Methods across 112 common CelebA-HQ test images):
  - GAN (2): simswap, uniface
  - Diffusion (3): instantid, diffswap, blendswap
  - VAE-Editing (4): qwen2509, qwen2511, klein4b, klein9b

Metrics:
  - Experiment 1.3 (Identity Cloaking on Swapped Faces - NullSwap Table 3):
      cos(ArcFace(swap_prot), ArcFace(swap_clean))
      cos(VGGFace(swap_prot), VGGFace(swap_clean))
  - Experiment 1.4 (Real-world Disruption & Defense Power - FaceShield Table 4):
      ISM  = cos(ArcFace(swap_prot), ArcFace(source))
      CIDR = 1 - (1 - ISM_clean) / (1 - ISM_prot)
      L2   = norm(swap_prot - swap_clean)
      PSNR = psnr(swap_prot, swap_clean)
"""

import os, sys, math, time, csv
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim_fn

# InsightFace
from insightface.app import FaceAnalysis
# DeepFace
from deepface import DeepFace

SRC_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/sources_celebahq"
OUT_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention/paper/results"
os.makedirs(OUT_DIR, exist_ok=True)

# 9 Option A Models
MODELS = {
    'GAN': ['simswap', 'uniface'],
    'Diffusion': ['instantid', 'diffswap', 'blendswap'],
    'VAE-Edit': ['qwen2509', 'qwen2511', 'klein4b', 'klein9b']
}
ALL_MODELS = ['simswap', 'uniface', 'instantid', 'diffswap', 'blendswap', 'qwen2509', 'qwen2511', 'klein4b', 'klein9b']

# Defenses
# faceshield512 는 해상도 교란(512 보호본)으로 본 비교에서 제외 (2026-09-11). 경로 분기는 참고용으로 남긴다.
DEFENSES = ['clean', 'init', 'anti', 'cmua', 'dfrap', 'faceshield1024', 'faceshield1024_e8', 'faceshield1024_match', 'ours']
# 부분 재채점용: EVAL_DEFENSES=clean,faceshield1024_e8 EVAL_TAG=_part -> 지정 방어만 채점, CSV 이름에 접미사
if os.environ.get('EVAL_DEFENSES'):
    DEFENSES = os.environ['EVAL_DEFENSES'].split(',')
EVAL_TAG = os.environ.get('EVAL_TAG', '')

def get_swap_path(model, defense, sid):
    """Resolve file path for a given model, defense, and sample id."""
    if defense == 'clean':
        return f'/data2/deepfake/clean_swaps_m15/{model}/{sid}'
    elif defense == 'init':
        if model in ['qwen2509', 'qwen2511', 'klein4b', 'klein9b']:
            return f'/data2/deepfake/base1024swaps_all/init/{model}/{sid}'
        else:
            return f'/data2/deepfake/idonly_swaps/initb_{model}/{sid}'
    elif defense == 'anti':
        if model in ['qwen2509', 'qwen2511', 'klein4b', 'klein9b']:
            return f'/data2/deepfake/base1024swaps_all/anti/{model}/{sid}'
        else:
            return f'/data2/deepfake/idonly_swaps/antib_{model}/{sid}'
    elif defense == 'cmua':
        if model in ['qwen2509', 'qwen2511', 'klein4b', 'klein9b']:
            return f'/data2/deepfake/base1024swaps_all/cmua/{model}/{sid}'
        else:
            return f'/data2/deepfake/idonly_swaps/cmuab_{model}/{sid}'
    elif defense == 'dfrap':
        if model == 'diffswap':
            # bench_m15/diffswap_dfrap 은 256 스왑이라 1024 보호본으로 재생성한 것을 쓴다 (2026-09-11)
            p = f'/data2/deepfake/swaps112/dfrap1024/diffswap/{sid}'
        else:
            p = f'/data2/deepfake/bench_m15/{model}_dfrap/{sid}'
        return p if os.path.exists(p) else None
    elif defense == 'faceshield512':
        p = f'/data2/deepfake/bench_m15/{model}_faceshield/{sid}'
        return p if os.path.exists(p) else None
    elif defense == 'faceshield1024':
        p = f'/data2/deepfake/swaps112/faceshield1024/{model}/{sid}'
        return p if os.path.exists(p) else None
    elif defense == 'faceshield1024_match':
        # 왜곡 정합 대조군: FaceShield 를 Ours 와 같은 PSNR 로 맞춘 설정 (noise_clamp 24, total_iter 60)
        p = f'/data2/deepfake/swaps112/faceshield1024_match/{model}/{sid}'
        return p if os.path.exists(p) else None
    elif defense == 'faceshield1024_e8':
        # FaceShield 원 코드 --resize_shape 1024 --noise_clamp 8 (Ours 와 같은 예산)
        p = f'/data2/deepfake/swaps112/faceshield1024_e8/{model}/{sid}'
        return p if os.path.exists(p) else None
    elif defense == 'ours':
        # 확정 설정(attack_eot_pilot.py --eps 8 --eot_k 4 --no_irse2) 보호본의 스왑
        return f'/data2/deepfake/swaps112/ours/{model}/{sid}'
    return None

# Load Face Detectors / Encoders
print("Initializing ArcFace (antelopev2 - detection & recognition only)...", flush=True)
IR_DIR = '/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap'
if not os.path.isdir(IR_DIR):
    IR_DIR = '/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap'
app = FaceAnalysis(name='antelopev2', root=IR_DIR, providers=['CPUExecutionProvider'], allowed_modules=['detection', 'recognition'])
app.prepare(ctx_id=-1, det_size=(320, 320))
app.det_model.det_thresh = 0.05

# Caches
_arc_cache = {}
_vgg_cache = {}

def get_arcface_emb(path):
    if not path or not os.path.exists(path):
        return None
    if path in _arc_cache:
        return _arc_cache[path]
    im = cv2.imread(path)
    if im is None:
        _arc_cache[path] = None
        return None
    faces = app.get(im)
    if not faces:
        _arc_cache[path] = None
        return None
    # Pick largest face
    best_face = sorted(faces, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
    emb = best_face['embedding']
    # Normalize
    emb = emb / np.linalg.norm(emb)
    _arc_cache[path] = emb
    return emb

def get_vggface_emb(path):
    if not path or not os.path.exists(path):
        return None
    if path in _vgg_cache:
        return _vgg_cache[path]
    try:
        rep = DeepFace.represent(img_path=path, model_name='VGG-Face', enforce_detection=False)
        if rep and len(rep) > 0:
            emb = np.array(rep[0]['embedding'], dtype=np.float32)
            emb = emb / np.linalg.norm(emb)
            _vgg_cache[path] = emb
            return emb
    except Exception as e:
        pass
    _vgg_cache[path] = None
    return None

def cosine_sim(e1, e2):
    if e1 is None or e2 is None:
        return None
    return float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))

def calc_image_metrics(p_clean, p_prot):
    if not p_clean or not p_prot or not os.path.exists(p_clean) or not os.path.exists(p_prot):
        return None, None
    im_c = cv2.imread(p_clean).astype(np.float32) / 255.0
    im_p = cv2.imread(p_prot).astype(np.float32) / 255.0
    if im_c.shape != im_p.shape:
        im_p = cv2.resize(im_p, (im_c.shape[1], im_c.shape[0]), interpolation=cv2.INTER_AREA)
    diff = im_p - im_c
    l2 = float(np.linalg.norm(diff))
    mse = float((diff ** 2).mean())
    psnr = 99.0 if mse == 0 else 10.0 * np.log10(1.0 / mse)
    return l2, psnr

def main():
    # 112 Common IDs
    g4_dir = '/data2/deepfake/g4_full'
    common_ids = sorted(os.listdir(g4_dir))
    N = len(common_ids)
    print(f"Loaded {N} common evaluation samples.", flush=True)

    # 1. Pre-cache source embeddings
    print("Pre-extracting source embeddings...", flush=True)
    for sid in common_ids:
        sp = os.path.join(SRC_DIR, sid)
        get_arcface_emb(sp)
    print("Source embeddings cached.", flush=True)

    # 2. Evaluation storage
    # table_1_3[defense][model] = {'arc': [], 'vgg': []}
    # table_1_4[defense][model] = {'ism': [], 'l2': [], 'psnr': []}
    t13 = {d: {m: {'arc': [], 'vgg': []} for m in ALL_MODELS} for d in DEFENSES}
    t14 = {d: {m: {'ism': [], 'l2': [], 'psnr': []} for m in ALL_MODELS} for d in DEFENSES}

    total_ops = len(DEFENSES) * len(ALL_MODELS) * N
    curr = 0
    t0 = time.time()

    for d in DEFENSES:
        for m in ALL_MODELS:
            for sid in common_ids:
                curr += 1
                if curr % 100 == 0:
                    elapsed = time.time() - t0
                    print(f"[{curr}/{total_ops}] ({curr/total_ops*100:.1f}%) | Elapsed {elapsed/60:.1f}m | Cache: Arc={len(_arc_cache)}, VGG={len(_vgg_cache)}", flush=True)

                src_p = os.path.join(SRC_DIR, sid)
                clean_p = get_swap_path(m, 'clean', sid)
                prot_p = get_swap_path(m, d, sid)

                if not prot_p or not os.path.exists(prot_p):
                    continue

                # ArcFace & VGGFace embeddings
                e_src_arc = get_arcface_emb(src_p)
                e_clean_arc = get_arcface_emb(clean_p)
                e_prot_arc = get_arcface_emb(prot_p)

                e_clean_vgg = get_vggface_emb(clean_p)
                e_prot_vgg = get_vggface_emb(prot_p)

                # Experiment 1.3: Swapped Face ID Cloaking (clean swap vs prot swap)
                s_arc = cosine_sim(e_prot_arc, e_clean_arc)
                s_vgg = cosine_sim(e_prot_vgg, e_clean_vgg)
                if s_arc is not None:
                    t13[d][m]['arc'].append(s_arc)
                if s_vgg is not None:
                    t13[d][m]['vgg'].append(s_vgg)

                # Experiment 1.4: Source vs Prot Swap (ISM, CIDR, L2, PSNR)
                ism = cosine_sim(e_prot_arc, e_src_arc)
                if ism is not None:
                    t14[d][m]['ism'].append(ism)

                l2, psnr = calc_image_metrics(clean_p, prot_p)
                if l2 is not None:
                    t14[d][m]['l2'].append(l2)
                    t14[d][m]['psnr'].append(psnr)

    print("\nExtraction complete. Calculating summary metrics...")

    # Calculate Clean ISM baseline for each model
    clean_ism_map = {}
    for m in ALL_MODELS:
        vals = t14['clean'][m]['ism']
        clean_ism_map[m] = np.mean(vals) if vals else 0.0

    # Save Experiment 1.3 CSV
    csv13_path = os.path.join(OUT_DIR, f"table_1_3_swapsim_112{EVAL_TAG}.csv")
    with open(csv13_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Family", "Model", "Defense", "ArcFace_Sim", "VGGFace_Sim", "Count_Arc", "Count_VGG"])
        for fam, models in MODELS.items():
            for m in models:
                for d in DEFENSES:
                    arcs = t13[d][m]['arc']
                    vggs = t13[d][m]['vgg']
                    a_mean = np.mean(arcs) if arcs else float('nan')
                    v_mean = np.mean(vggs) if vggs else float('nan')
                    writer.writerow([fam, m, d, f"{a_mean:.4f}", f"{v_mean:.4f}", len(arcs), len(vggs)])

    # Save Experiment 1.4 CSV
    csv14_path = os.path.join(OUT_DIR, f"table_1_4_cidr_112{EVAL_TAG}.csv")
    with open(csv14_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Family", "Model", "Defense", "ISM_clean", "ISM_prot", "CIDR", "L2", "PSNR", "Count"])
        for fam, models in MODELS.items():
            for m in models:
                ism_c = clean_ism_map[m]
                for d in DEFENSES:
                    isms = t14[d][m]['ism']
                    l2s = t14[d][m]['l2']
                    psnrs = t14[d][m]['psnr']
                    ism_p = np.mean(isms) if isms else float('nan')
                    l2_m = np.mean(l2s) if l2s else float('nan')
                    psnr_m = np.mean(psnrs) if psnrs else float('nan')
                    cidr = max(0.0, 1.0 - (1.0 - ism_c) / (1.0 - ism_p)) if ism_p < 1.0 and not math.isnan(ism_p) else 0.0
                    writer.writerow([fam, m, d, f"{ism_c:.4f}", f"{ism_p:.4f}", f"{cidr:.4f}", f"{l2_m:.2f}", f"{psnr_m:.2f}", len(isms)])

    print(f"\n[Saved] Experiment 1.3 -> {csv13_path}")
    print(f"[Saved] Experiment 1.4 -> {csv14_path}")

    # Display Pretty Markdown Tables
    print("\n" + "="*80)
    print("### [실험 1.3] 합성본 신원 유사도 (NullSwap Table 3 형식: cos(prot_swap, clean_swap) ↓)")
    print("="*80)
    # Family Averages for 1.3
    print("| 방어 기법 | GAN (Arc/VGG) | Diffusion (Arc/VGG) | VAE-Edit (Arc/VGG) | 전체 평균 (Arc/VGG) |")
    print("|---|---|---|---|---|")
    for d in DEFENSES:
        cells = []
        all_d_arc, all_d_vgg = [], []
        for fam in ['GAN', 'Diffusion', 'VAE-Edit']:
            f_arc, f_vgg = [], []
            for m in MODELS[fam]:
                f_arc.extend(t13[d][m]['arc'])
                f_vgg.extend(t13[d][m]['vgg'])
            all_d_arc.extend(f_arc)
            all_d_vgg.extend(f_vgg)
            a_str = f"{np.mean(f_arc):.3f}" if f_arc else "-"
            v_str = f"{np.mean(f_vgg):.3f}" if f_vgg else "-"
            cells.append(f"{a_str} / {v_str}")
        all_a = f"{np.mean(all_d_arc):.3f}" if all_d_arc else "-"
        all_v = f"{np.mean(all_d_vgg):.3f}" if all_d_vgg else "-"
        name = "**제안 기법 (Ours)**" if d == 'ours' else d
        print(f"| {name} | {cells[0]} | {cells[1]} | {cells[2]} | {all_a} / {all_v} |")

    print("\n" + "="*80)
    print("### [실험 1.4] 방어력 및 신원 무력화 지표 (FaceShield 프로토콜: CIDR ↑, ISM ↓)")
    print("="*80)
    print("| 방어 기법 | GAN (CIDR / ISM) | Diffusion (CIDR / ISM) | VAE-Edit (CIDR / ISM) | 전체 평균 CIDR ↑ | 전체 평균 ISM ↓ |")
    print("|---|---|---|---|---|---|")
    for d in DEFENSES:
        cells = []
        all_d_cidr, all_d_ism = [], []
        for fam in ['GAN', 'Diffusion', 'VAE-Edit']:
            f_cidr, f_ism = [], []
            for m in MODELS[fam]:
                ism_c = clean_ism_map[m]
                isms = t14[d][m]['ism']
                if isms:
                    ism_p = np.mean(isms)
                    cidr = max(0.0, 1.0 - (1.0 - ism_c) / (1.0 - ism_p)) if ism_p < 1.0 else 0.0
                    f_cidr.append(cidr)
                    f_ism.append(ism_p)
            all_d_cidr.extend(f_cidr)
            all_d_ism.extend(f_ism)
            c_str = f"{np.mean(f_cidr):.3f}" if f_cidr else "-"
            i_str = f"{np.mean(f_ism):.3f}" if f_ism else "-"
            cells.append(f"{c_str} / {i_str}")
        all_c = f"{np.mean(all_d_cidr):.3f}" if all_d_cidr else "-"
        all_i = f"{np.mean(all_d_ism):.3f}" if all_d_ism else "-"
        name = "**제안 기법 (Ours)**" if d == 'ours' else d
        print(f"| {name} | {cells[0]} | {cells[1]} | {cells[2]} | {all_c} | {all_i} |")

if __name__ == '__main__':
    main()
