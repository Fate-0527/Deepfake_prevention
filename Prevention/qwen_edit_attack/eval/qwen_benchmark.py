import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
import os
import glob
import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as T
import torch.nn.functional as F

# 🚨 논문 저자들이 사용한 표준 라이브러리 로드
import piq 
from diffusers import QwenImageEditPlusPipeline

# 1. 환경 설정 및 디바이스 로드
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 논문 스펙 맞춤형 벤치마크 가동 (FID/PR/SSIM/PSNR/VIFp/FSIM): {device}")

# 저장 폴더 생성
os.makedirs("results/clean", exist_ok=True)
os.makedirs("results/protected_source", exist_ok=True)
os.makedirs("results/defended", exist_ok=True)

# Qwen 모델 로드
BASE = "Qwen/Qwen-Image-Edit-2511"
# pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16).to(device)
# vae = pipe.vae.eval()
# vlm_visual = pipe.text_encoder.model.visual.eval()
pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload() # 💡 각 모듈이 연산할 때만 GPU로 자동 호출하는 가속 기능

# 데이터셋 경로 확보
source_paths = sorted(glob.glob("data/Image/source/*.jpeg"))
target_paths = sorted(glob.glob("data/Image/target/*.jpg"))

# 텐서 변환 툴 (piq 라이브러리는 [0, 1] 범위의 가우시안 텐서를 기본으로 연산합니다)
transform_448 = T.Compose([T.Resize((448, 448)), T.ToTensor()])
transform_512 = T.Compose([T.Resize((512, 512)), T.ToTensor()])

PROMPT = "Swap the face of image 1 with the person in image 2, keeping the background of image 1."

# 🚨 전체 분포 계산(FID, PR)을 위한 텐서 수집 버퍼
clean_images_tensor = []
defended_images_tensor = []

# 개별 이미지 지표 수집용 리ist
per_image_results = []

# Qwen 비전 패치 변환 유틸
def images_to_patches(x, patch_size=14, temporal_patch_size=2):
    B, C, H, W = x.shape
    x_tem = x.unsqueeze(2).repeat(1, 1, temporal_patch_size, 1, 1)
    hp, wp = H // patch_size, W // patch_size
    x_tem = x_tem.view(B, C, temporal_patch_size, hp, patch_size, wp, patch_size)
    return x_tem.permute(0, 3, 5, 1, 2, 4, 6).reshape(-1, C * temporal_patch_size * patch_size * patch_size)

# ==========================================
# 2. 50개 세트 루프 및 생성 연산
# ==========================================
for idx, src_path in enumerate(tqdm(source_paths, desc="⚙️ 대규모 실험 런타임")):
    tgt_idx = idx % len(target_paths)
    tgt_path = target_paths[tgt_idx]
    file_id = os.path.basename(src_path).split('.')[0]
    
    src_img_pil = Image.open(src_path).convert("RGB")
    tgt_img_pil = Image.open(tgt_path).convert("RGB")
    
    x_src_orig = transform_448(src_img_pil).unsqueeze(0).to(device).to(torch.bfloat16)
    x_tgt = transform_448(tgt_img_pil).unsqueeze(0).to(device).to(torch.bfloat16)

    # Step 1: Clean Edit (정상 합성)
    clean_seed = 42 + idx
    generator = torch.Generator(device=device).manual_seed(clean_seed)
    clean_edited_pil = pipe(prompt=PROMPT, image=[tgt_img_pil, src_img_pil], generator=generator).images[0]
    clean_edited_pil.save(f"results/clean/clean_{file_id}.jpg")

    # Step 2: Defense (VAE + VLM 복합 최적화 노이즈 주입)
    grid_thw = torch.tensor([[1, 32, 32]], dtype=torch.long, device=device)
    
    # 💡 [추가] PGD 연산 및 레퍼런스 추출을 위해 두 인코더 모듈만 GPU로 강제 배치
    pipe.vae.to(device)
    pipe.text_encoder.to(device)
    vae = pipe.vae.eval()
    vlm_visual = pipe.text_encoder.model.visual.eval()

    with torch.no_grad():
        target_vae_latent = vae.encode((x_tgt * 2.0 - 1.0).unsqueeze(2)).latent_dist.mode()
        target_vlm_features = vlm_visual(images_to_patches(x_tgt), grid_thw=grid_thw)
        if hasattr(target_vlm_features, "last_hidden_state"): target_vlm_features = target_vlm_features.last_hidden_state
        elif isinstance(target_vlm_features, tuple): target_vlm_features = target_vlm_features[0]

    x_adv = x_src_orig.clone().detach().requires_grad_(True)
    epsilon, alpha, steps = 16 / 255, 3 / 255, 60
    
    for step in range(steps):
        if step % 2 == 0:
            current_vae = vae.encode((x_adv * 2.0 - 1.0).unsqueeze(2)).latent_dist.mode()
            loss = F.mse_loss(current_vae, target_vae_latent)
        else:
            current_vlm = vlm_visual(images_to_patches(x_adv), grid_thw=grid_thw)
            if hasattr(current_vlm, "last_hidden_state"): current_vlm = current_vlm.last_hidden_state
            elif isinstance(current_vlm, tuple): current_vlm = current_vlm[0]
            sim = F.cosine_similarity(current_vlm, target_vlm_features, dim=-1)
            loss = 1.0 - torch.mean(sim)
            
        vae.zero_grad()
        pipe.text_encoder.zero_grad()
        loss.backward()
        
        with torch.no_grad():
            x_adv = x_adv - alpha * x_adv.grad.sign()
            eta = torch.clamp(x_adv - x_src_orig, min=-epsilon, max=epsilon)
            x_adv = torch.clamp(x_src_orig + eta, min=0.0, max=1.0).detach_()
        x_adv.requires_grad_(True)

    with torch.no_grad():
        noise = F.interpolate(x_adv - x_src_orig, size=(src_img_pil.size[1], src_img_pil.size[0]), mode='bilinear')
        high_adv = torch.clamp(T.ToTensor()(src_img_pil).unsqueeze(0).to(device).to(torch.bfloat16) + noise, min=0.0, max=1.0)
    protected_src_pil = T.ToPILImage()(high_adv.squeeze(0).cpu().to(torch.float32))
    protected_src_pil.save(f"results/protected_source/protected_{file_id}.jpg")

    # Step 3: Defended Edit (방어 합성)
    generator = torch.Generator(device=device).manual_seed(clean_seed)
    defended_edited_pil = pipe(prompt=PROMPT, image=[tgt_img_pil, protected_src_pil], generator=generator).images[0]
    defended_edited_pil.save(f"results/defended/defended_{file_id}.jpg")

    # --------------------------------------------------
    # Step 4: piq 전용 텐서 정렬 및 낱개 지표 계산 (PSNR, SSIM, VIF, FSIM)
    # --------------------------------------------------
    # piq 연산을 위해 float32 가우시안 표준 텐서[0, 1] 형태로 가공
    t_clean = transform_512(clean_edited_pil).unsqueeze(0).to(device).to(torch.float32)
    t_defended = transform_512(defended_edited_pil).unsqueeze(0).to(device).to(torch.float32)
    
    # 텐서 버퍼에 누적 (나중에 FID, PR 통째로 연산용)
    clean_images_tensor.append(t_clean)
    defended_images_tensor.append(t_defended)

    with torch.no_grad():
        # 1) PSNR (값 낮을수록 방어 성공)
        val_psnr = piq.psnr(t_clean, t_defended, data_range=1.0).item()
        # 2) SSIM (값 낮을수록 방어 성공)
        val_ssim = piq.ssim(t_clean, t_defended, data_range=1.0).item()
        # 3) VIFp (Visual Information Fidelity pixel-domain, 낮을수록 성공)
        val_vif = piq.vif_p(t_clean, t_defended, data_range=1.0).item()
        # 4) FSIM (Feature Similarity Index, 낮을수록 성공)
        val_fsim = piq.fsim(t_clean, t_defended, data_range=1.0).item()

    per_image_results.append({
        "case_id": file_id,
        "PSNR": val_psnr,
        "SSIM": val_ssim,
        "VIFp": val_vif,
        "FSIM": val_fsim
    })

# ==========================================
# 3. 데이터셋 분포 수준 지표 연산 (FID, PR)
# ==========================================
print("\n🔮 50개 전체 데이터 세트 통합 분포 지표(FID, PR) 계산 중...")
all_clean = torch.cat(clean_images_tensor, dim=0)       # [50, 3, 512, 512]
all_defended = torch.cat(defended_images_tensor, dim=0) # [50, 3, 512, 512]

with torch.no_grad():
    # 5) FID (Fréchet Inception Distance, 값이 높을수록 원본 합성 분포를 기괴하게 파괴했다는 뜻)
    # piq의 FID는 내부적으로 특성 추출을 위해 임베딩 처리를 거칩니다.
    fid_metric = piq.FID()
    clean_feats = fid_metric._extract_features(all_clean)
    defended_feats = fid_metric._extract_features(all_defended)
    val_fid = fid_metric._compute_fd(clean_feats, defended_feats).item()

    # 6) PR (Precision and Recall for Generative Models)
    # 방어망 때문에 가짜 이미지가 '비현실적'으로 생성될수록 Precision과 Recall 수치가 떨어집니다.
    pr_metric = piq.PR(num_features=50, feature_extractor="inception")
    # piq는 정밀 인터페이스 연산을 위해 고유 추출기를 매핑합니다.
    val_precision, val_recall = piq.precision_recall(clean_feats, defended_feats)
    val_pr = f"P: {val_precision.item():.4f} / R: {val_recall.item():.4f}"

# ==========================================
# 4. 최종 데이터 처리 및 CSV 출력
# ==========================================
df_per_image = pd.DataFrame(per_image_results)
mean_psnr = df_per_image["PSNR"].mean()
mean_ssim = df_per_image["SSIM"].mean()
mean_vif = df_per_image["VIFp"].mean()
mean_fsim = df_per_image["FSIM"].mean()

# 최종 테이블 로깅 및 결과 출력
summary_data = {
    "Metric": ["FID (↑)", "PR (↓)", "SSIM (↓)", "PSNR (↓)", "VIFp (↓)", "FSIM (↓)"],
    "Our VAE+VLM Result": [val_fid, val_pr, mean_ssim, mean_psnr, mean_vif, mean_fsim],
    "Paper Baseline (Ref)": ["130.6 ~ 167.6", "0.95 ~ 0.87", "0.58 ~ 0.50", "14.91 ~ 13.58", "0.30 ~ 0.24", "0.73 ~ 0.69"]
}
df_summary = pd.DataFrame(summary_data)
df_summary.to_csv("results/paper_spec_final_report.csv", index=False)

print("\n📊 [PhotoGuard 논문 규격 최종 벤치마크 스코어보드]")
print(df_summary.to_string(index=False))
print("\n🎉 'results/paper_spec_final_report.csv'에 완벽하게 박제되었습니다!")