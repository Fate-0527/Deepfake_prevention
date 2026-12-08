import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
import os
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

# 1. 디바이스 및 파이프라인 로드
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 가동 디바이스: {device}")

BASE = "Qwen/Qwen-Image-Edit-2511"
pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)

# 20B 거대 모델 내부의 진짜 비전 타워 경로 지정
vlm_visual = pipe.text_encoder.model.visual
vlm_visual.to(device)
vlm_visual.eval()

# 2. 이미지 로드 및 텐서 변환
transform = T.Compose([
    T.Resize((448, 448)),  # Qwen2.5-VL 계열 연산 최적화 해상도
    T.ToTensor()
])

source_img = Image.open("data/source.webp").convert("RGB")
target_img = Image.open("data/target.jpg").convert("RGB")

x_source_orig = transform(source_img).unsqueeze(0).to(device).to(torch.bfloat16)
x_target = transform(target_img).unsqueeze(0).to(device).to(torch.bfloat16)

# 🚨 [핵심 해결 포인트] 이미지를 Qwen 비전 타워가 기대하는 패치 시퀀스 텐서로 정밀 변환
def images_to_patches(x, patch_size=14, temporal_patch_size=2):
    B, C, H, W = x.shape
    # Qwen은 정지 영상도 2프레임짜리 비디오 포맷으로 확장하여 타일링합니다.
    x_tem = x.unsqueeze(2).repeat(1, 1, temporal_patch_size, 1, 1) # [B, C, T, H, W]
    
    hp = H // patch_size
    wp = W // patch_size
    
    # 14x14 크기의 패치 격자로 정밀 분할
    x_tem = x_tem.view(B, C, temporal_patch_size, hp, patch_size, wp, patch_size)
    # 비전 타워 내부의 view(-1, C, T, 14, 14) 연산 시 픽셀이 안 뒤틀리도록 차원 재배치
    x_tem = x_tem.permute(0, 3, 5, 1, 2, 4, 6)
    # 최종 시퀀스 형태로 플래튼 -> [num_patches, flattened_patch_dim (3*2*14*14 = 1176)]
    x_patches = x_tem.reshape(-1, C * temporal_patch_size * patch_size * patch_size)
    return x_patches

# grid_thw 설정 (시간 패치 수=1, 세로 패치 수=32, 가로 패치 수=32)
patch_size = 14
h_patches = 448 // patch_size
w_patches = 448 // patch_size
grid_thw = torch.tensor([[1, h_patches, w_patches]], dtype=torch.long, device=device)

# 소스 및 타깃 이미지를 비전 타워 규격 패치로 수동 변환 (수학적 일치 확보)
x_target_patches = images_to_patches(x_target)

# 3. Qwen 비전 타워의 시선으로 Target 이미지의 '진짜 시각 특징 토큰' 추출
with torch.no_grad():
    target_visual_features = vlm_visual(x_target_patches, grid_thw=grid_thw)
    if hasattr(target_visual_features, "last_hidden_state"):
        target_visual_features = target_visual_features.last_hidden_state
    elif isinstance(target_visual_features, tuple):
        target_visual_features = target_visual_features[0]

# 4. 하이퍼파라미터 설정
epsilon = 12 / 255  
alpha = 1 / 255     
steps = 100         

x_adv = x_source_orig.clone().detach().requires_grad_(True)

print(f"\n🔥 [PhotoGuard White-box VLM] 20B 시각 토큰 기만 시작 (Patches: {x_target_patches.shape[0]}x{x_target_patches.shape[1]})...")
for step in range(steps):
    # 매 스텝 변조 중인 이미지를 패치 시퀀스로 동적 변환 (PyTorch 역전파 그래프 자동 유지)
    x_adv_patches = images_to_patches(x_adv)
    
    current_visual_features = vlm_visual(x_adv_patches, grid_thw=grid_thw)
    if hasattr(current_visual_features, "last_hidden_state"):
        current_visual_features = current_visual_features.last_hidden_state
    elif isinstance(current_visual_features, tuple):
        current_visual_features = current_visual_features[0]
    
    # 손실 함수: 소스에서 추출된 시각 토큰들이 타깃의 특징 토큰과 똑같아지도록 강제
    loss = F.mse_loss(current_visual_features, target_visual_features)
    
    pipe.text_encoder.zero_grad()
    loss.backward()
    
    with torch.no_grad():
        grad_sign = x_adv.grad.sign()
        x_adv = x_adv - alpha * grad_sign  # Target 특징과 일치하도록 경사 하강
        
        # 범위 제한
        eta = torch.clamp(x_adv - x_source_orig, min=-epsilon, max=epsilon)
        x_adv = torch.clamp(x_source_orig + eta, min=0.0, max=1.0).detach_()
        
    x_adv.requires_grad_(True)
    
    if (step + 1) % 20 == 0 or step == 0:
        print(f"   [Step {step+1:03d}/{steps}] VLM 시각 토큰 오차(MSE Loss): {loss.item():.6f}")

# 5. 완성된 면역 노이즈를 원본 해상도에 매핑 후 저장
with torch.no_grad():
    noise_pattern = x_adv - x_source_orig
    high_orig = T.ToTensor()(source_img).unsqueeze(0).to(device).to(torch.bfloat16)
    noise_resized = F.interpolate(noise_pattern, size=(source_img.size[1], source_img.size[0]), mode='bilinear')
    high_adv = torch.clamp(high_orig + noise_resized, min=0.0, max=1.0)

final_img = T.ToPILImage()(high_adv.squeeze(0).cpu().to(torch.float32))
final_img.save("data/protected_source.jpg")
print("\n🎉 VLM 조준 완료! 'protected_source.jpg'가 생성되었습니다.")