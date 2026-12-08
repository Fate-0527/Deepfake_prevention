import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
"""
Qwen-Image-Edit-2511 + BFS Head V5 LoRA  : HEAD SWAP (full appearance)
=> Source의 피부톤 + 헤어스타일 + 이목구비를 통째로 Target 장면/몸에 이식.

설치(기존 qwen-edit 환경 그대로 사용):
    conda activate qwen-edit
    python -m pip install -U "git+https://github.com/huggingface/diffusers" transformers accelerate safetensors peft huggingface_hub pillow
    # (peft 는 LoRA 로딩에 필요)

실행:
    python qwen_bfs_headswap.py
"""

import os
# GPU 0번(26GB 여유)으로 강제 지정하여 GPU 1번의 VRAM OOM을 방지합니다.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

# ---- 베이스 모델 (V5 LoRA는 2511에 학습됨) -----------------------------
BASE = "Qwen/Qwen-Image-Edit-2511"          # 2509를 쓰려면 아래 LoRA도 V3로 교체
pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)
pipe.set_progress_bar_config(disable=None)

# ---- VRAM 최적화 설정 ----
pipe.enable_model_cpu_offload()             # 컴포넌트 단위 offload (A6000 48GB 권장)
# VRAM이 극도로 부족한 경우 아래 설정을 추가로 켜주면 VRAM을 더 아낄 수 있습니다:
# pipe.enable_sequential_cpu_offload()     # 레이어 단위 offload (VRAM 약 4~6GB 수준으로 극소화, 단 속도 느려짐)
# pipe.vae.enable_slicing()                # VAE 디코딩 메모리 절약
# pipe.vae.enable_tiling()                 # VAE 타일링 메모리 절약

# ---- BFS Head V5 LoRA 로드 ---------------------------------------------
# diffusers 가 허브에서 자동 다운로드. (merged 버전이 표정 재현이 더 좋다고 저자 권고)
pipe.load_lora_weights("Alissonerdx/BFS-Best-Face-Swap",
                       weight_name="bfs_head_v5_2511_original.safetensors",
                       adapter_name="bfs")
pipe.set_adapters("bfs", 1.0)
# 만약 load_lora_weights 가 키 에러를 내면(ComfyUI 포맷) → 아래 ComfyUI 경로 사용 권장

# ---- 입력 (⚠️ Head V5 = INVERTED order: Image1=Body, Image2=Face) ------
body = Image.open("data/target.jpg").convert("RGB")    # Picture 1 = 유지할 몸/장면 (Target)
head = Image.open("data/source.webp").convert("RGB")   # Picture 2 = 가져올 머리   (Source)
# => image=[body, head] == [target, source] (기존 순서와 동일)

# ---- 프롬프트 (BFS Head V5 공식 트리거) --------------------------------
# Source의 피부톤까지 확실히 가져오고 싶으면 'hair, eye color, nose structure' 뒤에
# 'skin tone, skin texture' 를 추가하세요.
prompt = (
    "Replace the entire person in image 1 with the woman in image 2 — her face, hair, and black dress. Keep image 1's background, lighting, and camera framing. One coherent photorealistic person."
)

inputs = {
    "image": [body, head],
    "prompt": prompt,
    "negative_prompt": " ",
    "generator": torch.manual_seed(0),      # 시드 바꿔가며 여러 장 뽑아 비교
    "true_cfg_scale": 4.0,                  # 4.0~5.5 튜닝
    "num_inference_steps": 40,
    "num_images_per_prompt": 1,
}

with torch.inference_mode():
    out = pipe(**inputs).images[0]
out.save("./output/result_headswap.png")
print("saved:", os.path.abspath("./output/result_headswap.png"))
