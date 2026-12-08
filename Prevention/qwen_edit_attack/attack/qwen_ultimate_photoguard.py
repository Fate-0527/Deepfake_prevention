import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
import os
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

# 1. 디바이스 및 Qwen 파이프라인 가동
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 궁극의 복합 면역 시스템 가동 (VAE + VLM): {device}")

BASE = "Qwen/Qwen-Image-Edit-2511"
pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)

# 두 핵심 인코더 모듈 가중치 고정
vae = pipe.vae.to(device).eval()
vlm_visual = pipe.text_encoder.model.visual.to(device).eval()

# 🚨 VAE 연산 안정성과 VLM 패치 크기(14배수)를 동시에 충족하는 최적 해상도 채택
transform = T.Compose([
    T.Resize((448, 448)),  
    T.ToTensor()
])

source_img = Image.open("data/source.webp").convert("RGB")
target_img = Image.open("data/target.jpg").convert("RGB")

x_source_orig = transform(source_img).unsqueeze(0).to(device).to(torch.bfloat16)
x_target = transform(target_img).unsqueeze(0).to(device).to(torch.bfloat16)

# 🚨 Qwen 비전 타워 패치 변환 함수 (미분 가능 연산 그래프 유지)
def images_to_patches(x, patch_size=14, temporal_patch_size=2):
    B, C, H, W = x.shape
    x_tem = x.unsqueeze(2).repeat(1, 1, temporal_patch_size, 1, 1) # [B, C, T, H, W]
    hp = H // patch_size
    wp = W // patch_size
    x_tem = x_tem.view(B, C, temporal_patch_size, hp, patch_size, wp, patch_size)
    x_tem = x_tem.permute(0, 3, 5, 1, 2, 4, 6)
    x_patches = x_tem.reshape(-1, C * temporal_patch_size * patch_size * patch_size)
    return x_patches

# grid_thw 규격 텐서 생성
patch_size = 14
h_patches = 448 // patch_size
w_patches = 448 // patch_size
grid_thw = torch.tensor([[1, h_patches, w_patches]], dtype=torch.long, device=device)

print("📦 Target 레퍼런스 특징(정답지) 사전 추출 중...")
with torch.no_grad():
    # 1) VAE 정답 추출 (5차원 정규화 Latent)
    x_target_norm_5d = (x_target * 2.0 - 1.0).unsqueeze(2)
    target_vae_latent = vae.encode(x_target_norm_5d).latent_dist.mode()

    # 2) VLM 비전 토큰 정답 추출 (패치 정렬 피처)
    x_target_patches = images_to_patches(x_target)
    target_vlm_features = vlm_visual(x_target_patches, grid_thw=grid_thw)
    if hasattr(target_vlm_features, "last_hidden_state"):
        target_vlm_features = target_vlm_features.last_hidden_state
    elif isinstance(target_vlm_features, tuple):
        target_vlm_features = target_vlm_features[0]

# 3. 하이퍼파라미터 및 변조 텐서 초기화
epsilon = 16 / 255  # 가시성 확보 한계 반경
alpha = 1 / 255     # 정밀 픽셀 수정을 위한 Step Size
steps = 140         # 교대 최적화이므로 수렴을 위해 반복 횟수 소폭 상향

x_adv = x_source_orig.clone().detach().requires_grad_(True)

print("\n🔒 [VAE + VLM 복합 기만] 교대 백프로파게이션 최적화 시작...")
for step in range(steps):
    
    # 🚨 [핵심 기법] 그라디언트 충돌을 막기 위해 짝수/홀수 스텝 분할 연산
    if step % 2 == 0:
        # --- (A) 짝수 스텝: VAE 구조 공간 기만 ---
        x_adv_norm_5d = (x_adv * 2.0 - 1.0).unsqueeze(2)
        current_vae_latent = vae.encode(x_adv_norm_5d).latent_dist.mode()
        loss = F.mse_loss(current_vae_latent, target_vae_latent)
        target_name = "VAE 구조"
    else:
        # --- (B) 홀수 스텝: VLM 시각 의미 토큰 기만 ---
        x_adv_patches = images_to_patches(x_adv)
        current_vlm_features = vlm_visual(x_adv_patches, grid_thw=grid_thw)
        if hasattr(current_vlm_features, "last_hidden_state"):
            current_vlm_features = current_vlm_features.last_hidden_state
        elif isinstance(current_vlm_features, tuple):
            current_vlm_features = current_vlm_features[0]
        loss = F.mse_loss(current_vlm_features, target_vlm_features)
        target_name = "VLM 토큰"

    # 파이프라인의 하위 PyTorch 모듈 그라디언트 초기화 (안정성 확보)
    vae.zero_grad()
    pipe.text_encoder.zero_grad()
    
    # 해당 스텝의 손실 함수 역전파
    loss.backward()

    # PGD 픽셀 수정 단계 (Target과 가까워지도록 차감)
    with torch.no_grad():
        grad_sign = x_adv.grad.sign()
        x_adv = x_adv - alpha * grad_sign
        
        # 원본 대비 변조 반경 제한 및 이미지 범위 제한
        eta = torch.clamp(x_adv - x_source_orig, min=-epsilon, max=epsilon)
        x_adv = torch.clamp(x_source_orig + eta, min=0.0, max=1.0).detach_()

    x_adv.requires_grad_(True)

    if (step + 1) % 20 == 0 or step == 0:
        print(f"   [Step {step+1:03d}/{steps}] 현재 최적화 레이어: {target_name:<6} | MSE Loss: {loss.item():.6f}")

# 4. 고해상도 고품질 원본 복원 및 저장
with torch.no_grad():
    noise_pattern = x_adv - x_source_orig
    high_orig = T.ToTensor()(source_img).unsqueeze(0).to(device).to(torch.bfloat16)
    noise_resized = F.interpolate(noise_pattern, size=(source_img.size[1], source_img.size[0]), mode='bilinear')
    high_adv = torch.clamp(high_orig + noise_resized, min=0.0, max=1.0)

final_img = T.ToPILImage()(high_adv.squeeze(0).cpu().to(torch.float32))
final_img.save("data/protected_source.jpg")
print("\n🎉 궁극의 복합 면역 이미지 'protected_source.jpg'가 주입 완료되었습니다!")