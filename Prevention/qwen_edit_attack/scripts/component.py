import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
import torch
from diffusers import QwenImageEditPlusPipeline

BASE = "Qwen/Qwen-Image-Edit-2511"
pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)

print("🔍 Qwen 파이프라인 내부 컴포넌트 목록:")
print("-" * 50)

# 주입된 모든 서브 모델 목록 확인 (.components 사용)
for name, component in pipe.components.items():
    # 함수나 스케줄러를 제외하고 PyTorch 모듈만 필터링해서 출력
    if isinstance(component, torch.nn.Module):
        print(f"이름: {name:<20} | 클래스: {type(component).__name__}")
        
print("-" * 50)