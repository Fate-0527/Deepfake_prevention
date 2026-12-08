# -*- coding: utf-8 -*-
"""HifiFace 페어 러너. 원 저장소 hififace_inference.py 의 단일 이미지 경로를 그대로 따른다.
신원 인코더: IResNet-100 ms1mv3 (Ghost 와 동일 가중치) — 우리 손실항에 없는 제4 인코더.
env: PAIRS_CSV, OUT, [SRC_OVERRIDE_DIR], [HIFI_CKPT]
"""
import sys, os, torch
from PIL import Image
from torchvision import transforms
RUN = '/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners'
HF  = '/data2/deepfake/DeepFake_Prevention/Prevention/hififace'
sys.path.insert(0, RUN)
from pairs_util import load_pairs, out_path
PAIRS = load_pairs()

os.chdir(HF); sys.path.insert(0, HF)
# Deep3DFaceRecon 사본이 자기 루트 기준 절대임포트(models.base_model)를 쓰므로 경로를 추가한다
sys.path.append(os.path.join(HF, 'model', 'Deep3DFaceRecon_pytorch'))
# wandb 는 hififace_pl 최상단에서 임포트되지만 학습 로깅(128/140행)에만 쓰인다.
# 추론 forward 는 generator 만 호출하므로 스텁으로 대체한다(저장소 코드 미변경).
import types, importlib.machinery, importlib.util
if 'wandb' not in sys.modules:
    _w = types.ModuleType('wandb')
    # transformers 의 is_available 검사가 __spec__ 를 요구한다
    _w.__spec__ = importlib.machinery.ModuleSpec('wandb', None)
    _w.__version__ = '0.0.0'
    _w.Image = lambda *a, **k: None
    _w.init = lambda *a, **k: None
    _w.log = lambda *a, **k: None
    sys.modules['wandb'] = _w
from omegaconf import OmegaConf
from hififace_pl import HifiFace

dev = 'cuda'
net = HifiFace(OmegaConf.load('config/model.yaml'))
ck = torch.load(os.environ.get('HIFI_CKPT', 'checkpoints/generator_320000.pth'), map_location='cpu')
net.load_state_dict(ck['state_dict'] if 'state_dict' in ck else ck)
net.eval().to(dev)
print('[hififace] model loaded', flush=True)

to_t = transforms.Compose([transforms.Resize(256), transforms.ToTensor()])
to_p = transforms.ToPILImage()

n = 0; fail = []
for pid, src, tgt in PAIRS:
    outp = out_path(pid)
    if os.path.exists(outp): continue
    try:
        s = to_t(Image.open(src).convert('RGB')).unsqueeze(0).to(dev)
        t = to_t(Image.open(tgt).convert('RGB')).unsqueeze(0).to(dev)
        with torch.no_grad():
            o = net(s, t)
        to_p(o.cpu().clamp(0, 1).squeeze()).save(outp); n += 1
    except Exception as e:
        fail.append(pid); print('FAIL', pid, repr(e)[:110], flush=True)
print(f'HIFIFACE_PAIR_DONE {n} 실패={len(fail)}', flush=True)
