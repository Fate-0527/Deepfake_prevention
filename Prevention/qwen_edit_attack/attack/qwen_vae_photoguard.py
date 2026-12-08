import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
import os
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

# 1. 디바이스 및 Qwen 파이프라인 로드
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 가동 디바이스: {device}")

BASE = "Qwen/Qwen-Image-Edit-2511"
pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)

vae = pipe.vae
vae.to(device)
vae.eval()

# 2. 이미지 로드 및 텐서 변환 (bfloat16 일치)
transform = T.Compose([
    T.Resize((512, 512)),  
    T.ToTensor()
])

source_img = Image.open("data/source.webp").convert("RGB")
target_img = Image.open("data/target.jpg").convert("RGB")

x_source_orig = transform(source_img).unsqueeze(0).to(device).to(torch.bfloat16)
x_target = transform(target_img).unsqueeze(0).to(device).to(torch.bfloat16)

# Diffusers VAE 의 입력 규격 규정 (0~1 범위를 -1~1 범위로 정규화)
x_source_norm = x_source_orig * 2.0 - 1.0
x_target_norm = x_target * 2.0 - 1.0

# 🚨 [수정 포인트 1] Qwen VAE 규격에 맞게 3번째 축(인덱스 2)에 프레임 차원(1) 삽입 -> 5차원 변환
x_target_norm_5d = x_target_norm.unsqueeze(2)  # [1, 3, 1, 512, 512]

# 3. Target 이미지의 Latent 추출
with torch.no_grad():
    target_latent = vae.encode(x_target_norm_5d).latent_dist.mode()

# 4. PhotoGuard 표적 최적화 하이퍼파라미터 설정
epsilon = 16 / 255  
alpha = 1 / 255     
steps = 120         

x_adv = x_source_orig.clone().detach().requires_grad_(True)

print("\n🔥 [PhotoGuard White-box VAE] 5D 잠재 공간 복제 최적화 시작...")
for step in range(steps):
    x_adv_norm = x_adv * 2.0 - 1.0
    
    # 🚨 [수정 포인트 2] 최적화 루프 내에서도 VAE 직전에 5차원으로 변환
    x_adv_norm_5d = x_adv_norm.unsqueeze(2)
    
    current_latent = vae.encode(x_adv_norm_5d).latent_dist.mode()
    
    # 손실 함수 계산 (두 Latent 간의 오차 최소화)
    loss = F.mse_loss(current_latent, target_latent)
    
    # 역전파
    vae.zero_grad()
    loss.backward()
    
    with torch.no_grad():
        grad_sign = x_adv.grad.sign()
        x_adv = x_adv - alpha * grad_sign
        
        # Projection 범위 제한 (4차원 원본 이미지 기준 계산)
        eta = torch.clamp(x_adv - x_source_orig, min=-epsilon, max=epsilon)
        x_adv = torch.clamp(x_source_orig + eta, min=0.0, max=1.0).detach_()
        
    x_adv.requires_grad_(True)
    
    if (step + 1) % 20 == 0 or step == 0:
        print(f"   [Step {step+1:03d}/{steps}] VAE 잠재 공간 오차(MSE Loss): {loss.item():.6f}")

# 5. 완성된 면역 이미지 원본 해상도로 고해상도 복원 및 저장
with torch.no_grad():
    noise_pattern = x_adv - x_source_orig
    high_orig = T.ToTensor()(source_img).unsqueeze(0).to(device).to(torch.bfloat16)
    noise_resized = F.interpolate(noise_pattern, size=(source_img.size[1], source_img.size[0]), mode='bilinear')
    high_adv = torch.clamp(high_orig + noise_resized, min=0.0, max=1.0)

final_img = T.ToPILImage()(high_adv.squeeze(0).cpu().to(torch.float32))
final_img.save("data/protected_source.jpg")
print("\n🎉 5D 차원 수정 완료! 면역 이미지 'protected_source.jpg'가 생성되었습니다.")