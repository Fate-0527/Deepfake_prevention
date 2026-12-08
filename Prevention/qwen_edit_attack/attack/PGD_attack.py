import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
import os
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from transformers import CLIPVisionModel, AutoModel
from PIL import Image

# 1. 디바이스 설정 (A6000 환경 지원)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 가동 디바이스: {device}")

# 2. 체급이 큰 대리 모델(Surrogate Models) 앙상블 로드
print("📦 대형 대리 모델 로드 중 (CLIP-Large & DINOv2-Large)...")
clip_model = CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
dino_model = AutoModel.from_pretrained("facebook/dinov2-large").to(device)

clip_model.eval()
dino_model.eval()

# 각 모델별 정규화 상수 설정
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1).to(device)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1).to(device)

DINO_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
DINO_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

# 3. 입력 다양성(Input Diversity, DIM) 함수 정의
# Qwen의 내부 전처리(리사이즈, 패딩)에 면역을 갖추기 위해 무작위 변형을 가합니다.
def apply_input_diversity(x, size=224):
    low = int(size * 0.85)
    high = size
    rnd = torch.randint(low, high + 1, (1,)).item()
    
    # 무작위 크기로 축소
    x_scaled = T.functional.resize(x, (rnd, rnd), interpolation=T.InterpolationMode.BICUBIC)
    
    # 상하좌우 무작위 패딩을 더해 다시 224x224 규격으로 맞춤 (그라디언트 유지)
    pad_max = size - rnd
    pad_left = torch.randint(0, pad_max + 1, (1,)).item()
    pad_right = pad_max - pad_left
    pad_top = torch.randint(0, pad_max + 1, (1,)).item()
    pad_bottom = pad_max - pad_top
    
    x_padded = F.pad(x_scaled, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=0.5)
    return x_padded

# 4. 이미지 로드 및 텐서 변환 (원본 해상도 유지)
source_path = "data/source.webp"  # 보호할 원본 인물 이미지 파일명
if not os.path.exists(source_path):
    raise FileNotFoundError(f"폴더에 {source_path} 파일이 필요합니다. 인물 사진을 넣어주세요.")

orig_img = Image.open(source_path).convert("RGB")
x_orig = T.ToTensor()(orig_img).unsqueeze(0).to(device)

# 5. 각 대리 모델의 '정상 상태 고유 특징(Embedding)' 사전 추출
with torch.no_grad():
    x_clip_init = T.functional.resize(x_orig, (224, 224), interpolation=T.InterpolationMode.BICUBIC)
    orig_clip_embed = clip_model((x_clip_init - CLIP_MEAN) / CLIP_STD).pooler_output
    
    x_dino_init = T.functional.resize(x_orig, (224, 224), interpolation=T.InterpolationMode.BICUBIC)
    orig_dino_embed = dino_model((x_dino_init - DINO_MEAN) / DINO_STD).last_hidden_state[:, 0]

# 6. 강력한 방어를 위한 하이퍼파라미터 설정
# Qwen 2511의 거대 파라미터를 뚫기 위해 epsilon을 16/255로 상향 조정했습니다.
# (만약 노이즈가 눈에 너무 띈다면 12/255 나 8/255 로 낮추며 튜닝하세요)
epsilon = 16 / 255  
alpha = 2 / 255    
steps = 60         

x_adv = x_orig.clone().detach().requires_grad_(True)

print("\n🔒 [🔥 강력 앙상블 + DIM] 방어 노이즈 최적화 시작...")
# 7. 최적화 루프
for step in range(steps):
    # 매 스텝 독립적인 무작위 변형 적용 (전처리 면역력 확보)
    x_di_clip = apply_input_diversity(x_adv, size=224)
    x_di_dino = apply_input_diversity(x_adv, size=224)
    
    # 정규화
    clip_norm = (x_di_clip - CLIP_MEAN) / CLIP_STD
    dino_norm = (x_di_dino - DINO_MEAN) / DINO_STD
    
    # 특징 추출
    current_clip_embed = clip_model(clip_norm).pooler_output
    current_dino_embed = dino_model(dino_norm).last_hidden_state[:, 0]
    
    # 코사인 유사도 계산 (1에 가까울수록 원본과 같다고 판단)
    sim_clip = torch.mean(F.cosine_similarity(orig_clip_embed, current_clip_embed))
    sim_dino = torch.mean(F.cosine_similarity(orig_dino_embed, current_dino_embed))
    
    # 목적 함수: 두 모델 모두에서 원본과의 유사성을 파괴 (Loss 최소화)
    loss = 0.5 * sim_clip + 0.5 * sim_dino
    
    # 그라디언트 계산
    clip_model.zero_grad()
    dino_model.zero_grad()
    loss.backward()
    
    # PGD 업데이트 (유사도를 떨어뜨려야 하므로 그라디언트 부호를 차감)
    with torch.no_grad():
        grad_sign = x_adv.grad.sign()
        x_adv = x_adv - alpha * grad_sign
        
        # 원본 해상도 이미지 기준 epsilon 반경 제한 (Projection)
        eta = torch.clamp(x_adv - x_orig, min=-epsilon, max=epsilon)
        x_adv = torch.clamp(x_orig + eta, min=0.0, max=1.0).detach_()
        
    x_adv.requires_grad_(True)
    
    if (step + 1) % 10 == 0 or step == 0:
        print(f"   [Step {step+1:02d}/{steps}] CLIP 유사도: {sim_clip.item():.4f} | DINO 유사도: {sim_dino.item():.4f}")

# 8. 최종 방어 이미지 저장 (원본 비율 유지됨)
final_adv_img = T.ToPILImage()(x_adv.squeeze(0).cpu())
final_adv_img.save("data/protected_source.jpg")
print("\n🎉 범용 방어 완료! 'protected_source.jpg' 파일이 성공적으로 생성되었습니다.")