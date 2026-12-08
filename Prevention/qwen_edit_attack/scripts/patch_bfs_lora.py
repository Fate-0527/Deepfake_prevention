import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
"""
patch_bfs_lora.py
diffusers 의 Qwen LoRA 변환기는 모듈마다 '<module>.alpha' 키를 요구하는데,
BFS merged LoRA 는 일부 모듈에서 이 키가 빠져 KeyError 가 난다.
빠진 alpha 를 해당 모듈의 rank 값으로 채워(=scale 1.0) 저장한다.

사용:
    python patch_bfs_lora.py ./bfs_lora/bfs_head_v5_2511_merged_version_rank_16_fp16.safetensors
출력:
    같은 폴더에 *_patched.safetensors
"""
import sys
import torch
from safetensors.torch import load_file, save_file

src = sys.argv[1]
dst = src.replace(".safetensors", "_patched.safetensors")

sd = load_file(src)
new = dict(sd)

# down-weight(=LoRA A)을 나타내는 여러 명명 규칙 대응
DOWN_SUFFIXES = (".lora_down.weight", ".lora_A.weight", ".lora.down.weight")

added = 0
for k, v in sd.items():
    suf = next((s for s in DOWN_SUFFIXES if k.endswith(s)), None)
    if suf is None:
        continue
    prefix = k[: -len(suf)]
    alpha_key = prefix + ".alpha"
    if alpha_key not in sd:
        rank = int(v.shape[0])               # lora_down: [rank, in_features]
        new[alpha_key] = torch.tensor(float(rank), dtype=torch.float32)
        added += 1

# 혹시 down-weight 패턴을 못 잡았는데 alpha 가 전혀 없을 때를 위한 안전장치 출력
if added == 0 and not any(k.endswith(".alpha") for k in sd):
    print("경고: down-weight 패턴을 못 찾았습니다. 키 샘플을 확인하세요:")
    for k in list(sd)[:20]:
        print("  ", k)

save_file(new, dst)
print(f"added {added} alpha keys")
print("saved:", dst)
