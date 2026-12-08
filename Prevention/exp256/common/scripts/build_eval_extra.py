# -*- coding: utf-8 -*-
"""평가셋 보충 쌍.  사용: build_eval_extra.py verify | build

평가셋 200쌍 = 기존 200쌍 - τ 선정용 50쌍 - 같은 인물 중복 2쌍 + 같은 규칙으로 이어 뽑은 보충 52쌍.
  규칙(기존 200쌍에서 역으로 확인 — manifest_celeba.csv, RUNBOOK "나이 18세 이상", meta/check 시트)
    - CelebA-HQ 1024, antelopev2 det_size 320 (기본 det_thresh 0.5) 으로 얼굴 1개 이상 검출
      (manifest det_score 가 이 설정에서 소수점 셋째 자리까지 재현됨. 얼굴 2개 검출 이미지도 포함돼 있었다)
    - 가장 큰 얼굴의 추정 나이 >= 18
    - 원 구축 때 육안 검토(meta/check/check_lowdet_celeba.png)로 뺀 5장은 그대로 뺀다
    - 신원 고유: 소스·타깃 전 슬롯에서 서로 다름
    - 소스는 앞 번호부터 오름차순, 타깃은 뒤 번호부터 내림차순, k번째 소스 <-> k번째 타깃
    - 256 저장은 PIL bilinear
verify : 같은 규칙을 0~228 / 29999~29786 에 돌려 기존 200쌍이 그대로 재현되는지 확인
build  : 그 다음 번호부터 보충 쌍. 기존 400슬롯 + 파일럿 40슬롯(예전 τ 선정용)의 신원·이미지 제외.
         추가 규칙(보충분부터): 신원 레이블이 달라도 얼굴 임베딩 코사인 >= 0.35 이면 같은 인물로 보고 제외.
         CelebA 레이블 오류로 같은 사진이 다른 신원으로 붙은 사례(img00000234/235, cos 1.000)가 있었다.
"""
import os, sys, csv, json
import numpy as np, cv2
from PIL import Image
from insightface.app import FaceAnalysis

MODE = sys.argv[1]
POOL = "/data2/FaceDataset/CelebA_HQ"
E = "/data2/deepfake/exp256"
MAN = "/data2/deepfake/face_swap_dataset/meta/manifest_celeba.csv"
PILOT = f"{E}/pilot/manifest_pilot.csv"
IR = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
DUP_T = 0.35        # 같은 인물 판정 (ArcFace 코사인). FAR0.1% 임계값 0.242 는 540슬롯 쌍 ~14.5만 개에 오탐 ~145 라 쓰지 않는다
# 기존 평가 후보(홀드아웃 150) 가운데 같은 인물 검사(check_dup_faces.py)에 걸려 평가에서 빼는 쌍
EVAL_DROP = {
    "img00000206": "img00000061 과 같은 인물 (평가셋 내부 중복, cos 0.978, 같은 사진의 다른 크롭)",
    "img00000171": "τ 선정용 img00000012(confirm20 사용) 와 같은 인물로 판정 (cos 0.363, 육안상 유사)",
}
N_NEW = 50 + len(EVAL_DROP)
CACHE = f"{E}/.det_cache_celeba.json"

orig_of = {}
for ln in open(f"{POOL}/CelebA-HQ-to-CelebA-mapping.txt").readlines()[1:]:
    p = ln.split()
    if len(p) >= 3: orig_of[int(p[0])] = p[2]
ident_of = {p[0]: int(p[1]) for p in (l.split() for l in open(f"{POOL}/identity_CelebA.txt")) if len(p) == 2}
ident = lambda i: ident_of.get(orig_of.get(i))

app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(320, 320))      # manifest det_score 가 정확히 재현되는 크기 (640 은 큰 얼굴을 놓친다)
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
def det(i):
    sid = f"img{i:08d}"
    if sid not in cache:
        im = cv2.imread(f"{POOL}/1024/{sid}.jpeg")
        fs = app.get(im) if im is not None else []
        b = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1])) if fs else None
        cache[sid] = [len(fs), float(b.det_score) if b else 0.0, int(b.age) if b else 0]
        if len(cache) % 25 == 0: json.dump(cache, open(CACHE, "w"))
    return cache[sid]
MANUAL_EXCLUDE = {"img00000057", "img00000080", "img00029964", "img00029839", "img00029823"}   # 원 구축 육안 제외
def ok(i):
    if f"img{i:08d}" in MANUAL_EXCLUDE: return False
    n, d, a = det(i)
    return n >= 1 and a >= 18

def walk(start, step, n, banned_ident, banned_img, stop=None):
    out, seen, i = [], set(), start
    while len(out) < n and (stop is None or i != stop):
        sid, idt = f"img{i:08d}", ident(i)
        if idt is not None and idt not in seen and idt not in banned_ident and sid not in banned_img and ok(i):
            out.append((sid, idt)); seen.add(idt)
        i += step
    return out

man = list(csv.DictReader(open(MAN)))
m_src = [r["orig_id"] for r in man if r["role"] == "source"]
m_tgt = [r["orig_id"] for r in man if r["role"] == "target"]

if MODE == "verify":
    print(f"manifest: 소스 {len(m_src)} / 타깃 {len(m_tgt)}, 나이 최소 {min(int(r['age']) for r in man)}, "
          f"det 최소 {min(float(r['det_score']) for r in man):.3f}", flush=True)
    s = walk(0, 1, 200, set(), set())
    t = walk(29999, -1, 200, {x[1] for x in s}, set())
    rs, rt = [x[0] for x in s], [x[0] for x in t]
    json.dump(cache, open(CACHE, "w"))
    print(f"소스 재현 {sum(a == b for a, b in zip(rs, m_src))}/200, 순서 일치 {rs == m_src}")
    print(f"타깃 재현 {sum(a == b for a, b in zip(rt, m_tgt))}/200, 순서 일치 {rt == m_tgt}")
    if rs != m_src:
        d = [(a, b) for a, b in zip(rs, m_src) if a != b][:5]; print("  소스 첫 불일치:", d)
    if rt != m_tgt:
        d = [(a, b) for a, b in zip(rt, m_tgt) if a != b][:5]; print("  타깃 첫 불일치:", d)
    sys.exit(0)

# ── build ─────────────────────────────────────────────────────────────────
pil = list(csv.DictReader(open(PILOT))) if os.path.exists(PILOT) else []
ban_ident = {int(r["identity"]) for r in man} | {int(r["identity"]) for r in pil}
ban_img = {r["orig_id"] for r in man} | {r["orig_id"] for r in pil}

# 얼굴 임베딩 — 기존 400 + 파일럿 40 슬롯 (같은 인물 검사의 기준)
rec = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
rec.prepare(ctx_id=-1, det_size=(320, 320)); rec.det_model.det_thresh = 0.05
def emb_img(path_or_arr):
    im = cv2.imread(path_or_arr) if isinstance(path_or_arr, str) else path_or_arr
    fs = rec.get(im) if im is not None else []
    if not fs: return None
    b = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1])); return b.embedding / np.linalg.norm(b.embedding)
ref = []
for r in man:
    d = "src256" if r["role"] == "source" else "tgt256"; ref.append((r["orig_id"], emb_img(f"{E}/{d}/celeba/{r['orig_id']}.png")))
for r in pil:
    d = "src256" if r["role"] == "source" else "tgt256"; ref.append((r["orig_id"], emb_img(f"{E}/pilot/{d}/{r['orig_id']}.png")))
ref = [(a, e) for a, e in ref if e is not None]
print(f"같은 인물 검사 기준 슬롯 {len(ref)}개", flush=True)
picked_emb = []
dup_log = []
def cand256(sid):
    return np.asarray(Image.open(f"{POOL}/1024/{sid}.jpeg").convert("RGB").resize((256, 256), Image.BILINEAR))[:, :, ::-1].copy()
def not_dup(i):
    sid = f"img{i:08d}"
    e = emb_img(cand256(sid))
    if e is None: return False
    best = max([(float(e @ x), a) for a, x in ref + picked_emb], default=(0.0, None))
    if best[0] >= DUP_T:
        dup_log.append((sid, best[1], best[0])); return False
    picked_emb.append((sid, e)); return True

def walk2(start, step, n, banned_ident, banned_img):
    out, seen, i = [], set(), start
    while len(out) < n:
        sid, idt = f"img{i:08d}", ident(i)
        if (idt is not None and idt not in seen and idt not in banned_ident and sid not in banned_img
                and ok(i) and not_dup(i)):
            out.append((sid, idt)); seen.add(idt)
        i += step
    return out

last_src = max(int(x[3:]) for x in m_src); last_tgt = min(int(x[3:]) for x in m_tgt)
s_ = walk2(last_src + 1, 1, N_NEW, ban_ident, ban_img)
t_ = walk2(last_tgt - 1, -1, N_NEW, ban_ident | {x[1] for x in s_}, ban_img)
json.dump(cache, open(CACHE, "w"))
assert len(s_) == len(t_) == N_NEW
allid = [x[1] for x in s_ + t_]
assert len(set(allid)) == 2 * N_NEW and not set(allid) & ban_ident

rows = []
for role, grp, d256 in (("source", s_, "src256"), ("target", t_, "tgt256")):
    for k, (sid, idt) in enumerate(grp):
        img = Image.open(f"{POOL}/1024/{sid}.jpeg").convert("RGB")
        dst = f"{E}/{d256}/celeba/{sid}.png"
        assert not os.path.exists(dst), f"이미 있음: {dst}"
        img.resize((256, 256), Image.BILINEAR).save(dst)
        n, d, a = det(int(sid[3:]))
        rows.append([f"{role}_x{k:03d}", role, sid, idt, a, f"{d:.3f}", dst])
with open(f"{E}/csv/manifest_extra_celeba.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["slot", "role", "orig_id", "identity", "age", "det_score", "saved"]); w.writerows(rows)
with open(f"{E}/csv/pairs_extra_celeba.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["pair_id", "source", "target"])
    for (a, _), (b, _) in zip(s_, t_):
        w.writerow([a, f"{E}/src256/celeba/{a}.png", f"{E}/tgt256/celeba/{b}.png"])
open(f"{E}/val/ids_extra.txt", "w").write("\n".join(x[0] for x in s_) + "\n")
with open(f"{E}/val/eval_drop.tsv", "w") as f:
    f.write("pair_id\treason\n")
    for k, v in EVAL_DROP.items(): f.write(f"{k}\t{v}\n")
print(f"보충 {N_NEW}쌍: 소스 {s_[0][0]} ~ {s_[-1][0]}, 타깃 {t_[0][0]} ~ {t_[-1][0]}")
print(f"신원 {len(set(allid))}개 고유, 기존 400 + 파일럿 40 슬롯과 교집합 0")
print(f"같은 인물(cos>={DUP_T})로 건너뛴 후보 {len(dup_log)}개:")
for a, b, c in dup_log: print(f"  {a} ↔ {b}  cos {c:.3f}")
