import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
# -*- coding: utf-8 -*-
"""PPT-ready PDF deck (Korean) for the Qwen null-edit / CW attack design. Rendered via matplotlib."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.font_manager import FontProperties

REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
F  = FontProperties(fname=REG)
FB = FontProperties(fname=BLD)
FM = FontProperties(fname=REG)  # mono fallback (same font, fixed box)

NAVY="#1f3b57"; ACCENT="#c0392b"; GREY="#333333"; LIGHT="#eef2f6"
SUB="#5b7a8c"; CODEBG="#eef2f6"; CODEFG="#0b3d2e"

def new_slide():
    fig=plt.figure(figsize=(13.33,7.5)); fig.patch.set_facecolor("white")
    ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    return fig, ax

def titlebar(ax, title, num):
    ax.add_patch(Rectangle((0,0.86),1,0.14, color=NAVY, zorder=1))
    ax.add_patch(Rectangle((0,0.86),0.012,0.14, color=ACCENT, zorder=2))
    ax.text(0.035,0.93,title, fontproperties=FB, fontsize=23, color="white", va="center", zorder=3)
    ax.text(0.965,0.93,str(num), fontproperties=F, fontsize=12, color="#9fb6cc", va="center", ha="right", zorder=3)

def bullets(ax, items, y0=0.79, dy=0.072):
    marks=["■","•","–"]
    y=y0
    for it in items:
        kind=it.get("k","b"); lvl=it.get("l",0); txt=it.get("t","")
        if kind=="sp":
            y-=it.get("h",0.03); continue
        if kind=="code":
            lines=txt.split("\n"); n=len(lines)
            h=0.052*n+0.03
            ax.add_patch(FancyBboxPatch((0.05,y-h+0.02),0.90,h, boxstyle="round,pad=0.006",
                         linewidth=0, facecolor=CODEBG, zorder=1))
            ty=y-0.02
            for ln in lines:
                ax.text(0.07,ty,ln, fontproperties=FM, fontsize=12.5, color=CODEFG, va="top", zorder=2)
                ty-=0.052
            y-=h+0.02; continue
        x=0.05+lvl*0.04
        fp = FB if it.get("b") else F
        col = NAVY if it.get("b") else GREY
        fs = it.get("fs", 14 if lvl==0 else 12.5)
        ax.text(x,y,marks[min(lvl,2)], fontproperties=F, fontsize=fs, color=ACCENT, va="top")
        ax.text(x+0.022,y,txt, fontproperties=fp, fontsize=fs, color=col, va="top", wrap=True)
        y-=dy
    return y

pdf=PdfPages("results/qwen_null_edit_CW_design.pdf")

# ---- Slide 1 title ----
fig,ax=new_slide()
ax.add_patch(Rectangle((0,0),1,1, color="white"))
ax.add_patch(Rectangle((0,0.62),1,0.012, color=ACCENT))
ax.text(0.5,0.74,"Qwen-Image-Edit Headswap에 대한", fontproperties=FB, fontsize=21, color=NAVY, ha="center")
ax.text(0.5,0.665,"Null-Edit 보호 섭동 — CW 손실 설계", fontproperties=FB, fontsize=27, color=ACCENT, ha="center")
ax.text(0.5,0.50,"토큰 융합형 편집모델에 대한 선제적 딥페이크 방어 연구", fontproperties=F, fontsize=14, color=GREY, ha="center")
ax.text(0.5,0.30,"목표: 보호된 소스 이미지를 넣으면, 모델이 swap 지시를 따르지 못하고", fontproperties=F, fontsize=13, color=NAVY, ha="center")
ax.text(0.5,0.255,"출력이 '합성물'이 아니라 '소스 원본'으로 수렴하도록 만든다.", fontproperties=F, fontsize=13, color=NAVY, ha="center")
pdf.savefig(fig); plt.close(fig)

# ---- Slide 2 ----
fig,ax=new_slide(); titlebar(ax,"1. 위협 모델 & 공격 개요",2)
bullets(ax,[
 {"t":"대상 파이프라인: Qwen-Image-Edit-2511 + BFS Head V5 LoRA (headswap)","b":1},
 {"t":"입력 = image[1]=타겟(몸/장면), image[2]=소스(가져올 머리) + 텍스트 프롬프트","l":1},
 {"t":"InstantID와 차이: 512-d 신원 병목이 아니라 두 이미지를 '전체 토큰'으로 융합","l":1},
 {"k":"sp","h":0.02},
 {"t":"누가 무엇을 통제하는가 (위협모델)","b":1},
 {"t":"공격자: 타겟·프롬프트·이미지 순서 등 파이프라인 전부","l":1},
 {"t":"방어자(우리): 소스 이미지 픽셀 하나만 → 여기에 미세 노이즈 δ 주입","l":1},
 {"k":"sp","h":0.02},
 {"t":"방어 목표(Null-Edit): 모델이 'swap하라'를 무시하고 소스를 그대로 출력하게 강제","b":1},
])
pdf.savefig(fig); plt.close(fig)

# ---- Slide 3 ----
fig,ax=new_slide(); titlebar(ax,"2. 공격 데이터 흐름",3)
bullets(ax,[
 {"t":"소스에 노이즈를 더한 뒤, 두 인코더를 거쳐 모델로 들어가는 경로를 미분 가능하게 연다"},
 {"k":"code","t":"δ = ε·tanh(w)  →  x' = clamp(소스 + δ)\n"
                  "x' ─VAE─▶ image_latents ┐\n"
                  "x' ─VLM(고정)─▶ prompt_embeds ┼─▶ Transformer(1-step) ─▶ Tweedie z0_hat ─▶ Loss\n"
                  "타겟 ─VAE(고정)─▶ image_latents ┘"},
 {"t":"VAE: 외형/구조 latent — 소스 픽셀 그래디언트가 흐르는 주 채널","l":1},
 {"t":"VLM(Qwen2.5-VL): 시맨틱 토큰 — 메모리 한계로 1회 계산 후 고정(detach)","l":1},
 {"t":"Transformer: flow 속도 v 예측 → Tweedie 1-step으로 출력 근사","l":1},
])
pdf.savefig(fig); plt.close(fig)

# ---- Slide 4 ----
fig,ax=new_slide(); titlebar(ax,"3. 왜 '출력공간' 손실이어야 하는가",4)
bullets(ax,[
 {"t":"인코더(VAE/VLM)만 표적 → '합성 파괴'까지만, '출력=소스'는 표현 불가"},
 {"t":"'출력=소스'는 손실이 출력 이미지에 걸려야 함 → 디노이저가 경로에 포함"},
 {"t":"40-step 전체 역전파는 비현실적 → Tweedie 1-step으로 출력을 싸게 근사"},
 {"k":"sp","h":0.02},
 {"t":"Null-Edit = 목표(WHAT) · Tweedie 1-step = 수단(HOW) · 둘은 결합","b":1},
 {"k":"sp","h":0.01},
 {"t":"인코더 공격: 저비용·안정, 그러나 '출력=소스' 불가","l":2,"fs":12},
 {"t":"Tweedie 공격: 출력공간 목표 표현 가능(본 연구 채택), 비용↑","l":2,"fs":12},
])
pdf.savefig(fig); plt.close(fig)

# ---- Slide 5 ----
fig,ax=new_slide(); titlebar(ax,"4. Tweedie 1-step 정의",5)
bullets(ax,[
 {"t":"디퓨전은 보통 노이즈를 여러 step에 걸쳐 제거 → 출력 산출"},
 {"t":"Tweedie: 노이즈 z_t 1개 + 모델 1회 예측으로 최종 결과를 한 번에 추정 E[z0|z_t]"},
 {"k":"code","t":"Flow matching (Qwen):  z_t = (1−t)·z0 + t·ε\nz0_hat = z_t − σ·v_θ(z_t, t),   σ = t/1000"},
 {"t":"효과: 40-step 전체 역전파(불가) → 1-step 미분 근사로 대체","l":1},
 {"t":"한계: 고노이즈 구간에서 추정이 흐릿 → 실제 출력과 오차(전이성 손실)","l":1},
 {"t":"보강: timestep t를 매 step 랜덤 샘플(EOT over t)로 강건성 확보","l":1},
])
pdf.savefig(fig); plt.close(fig)

# ---- Slide 6 ----
fig,ax=new_slide(); titlebar(ax,"5. CW (Carlini & Wagner) 정의",6)
bullets(ax,[
 {"t":"PGD(하드 L∞)와 달리 CW는 4요소로 '최소 왜곡·최대 효과'를 추구"},
 {"t":"tanh 재매개변수화: δ = ε·tanh(w) → 박스 제약 자동(clip 불필요)","l":1},
 {"t":"마진 손실: 목표(margin) 달성 후엔 더 밀지 않아 불필요한 왜곡 억제","l":1},
 {"t":"소프트 Lp 페널티: ||δ||_p 로 비가시성을 직접 최적화","l":1},
 {"t":"c 이진탐색: '왜곡 vs 공격성공' 균형 상수 c를 자동 탐색","l":1},
 {"t":"내부 루프는 Adam으로 w 업데이트","l":2,"fs":12},
])
pdf.savefig(fig); plt.close(fig)

# ---- Slide 7 ----
fig,ax=new_slide(); titlebar(ax,"6. 손실함수 전체 설계 (Null-Edit + CW)",7)
bullets(ax,[
 {"k":"code","t":
   "δ = ε·tanh(w) ;  x' = clamp(source + δ)\n"
   "cond = [ VAE(x'), VLM(x')_고정, target_tokens, prompt ]\n"
   "z_t = (1−t)·z_init + t·noise          # t ~ 랜덤 (EOT)\n"
   "v = Transformer(z_t, t, cond)         # 1-step 역전파\n"
   "z0_hat = z_t − σ·v                        # Tweedie 출력 추정\n"
   "D  = 1 − cos( z0_hat , VAE(source) )      # 소스에 수렴할수록 ↓\n"
   "f  = max( D − margin , −κ )           # CW 마진 hinge\n"
   "L(δ) = ||δ||_p + c · f                    # c 이진탐색, Adam"},
 {"t":"핵심: 타깃이 '인코더 feature'가 아니라 Tweedie 출력 z0_hat ↔ 소스 latent","b":1},
 {"t":"D 최소화 = 출력이 소스 원본으로 수렴 = swap 무력화(null-edit)","l":1,"fs":12},
])
pdf.savefig(fig); plt.close(fig)

# ---- Slide 8 ----
fig,ax=new_slide(); titlebar(ax,"7. 검증된 실행 레시피 (단일 A6000 48GB)",8)
bullets(ax,[
 {"t":"Transformer 20.4B = bf16 가중치만 40.9GB / VLM 16.9GB / VAE 0.25GB"},
 {"t":"VLM은 transformer와 동시 상주 불가 → prompt_embeds 1회 계산 후 detach·offload","l":1},
 {"t":"VAE + Transformer 공동 상주 → 소스 픽셀 그래디언트 경로 확보","l":1},
 {"t":"필수: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (미설정 시 OOM)","l":1},
 {"t":"Transformer gradient checkpointing ON (VAE는 미지원)","l":1},
 {"k":"sp","h":0.02},
 {"t":"프로브 결과: 픽셀-그래디언트 1-step fwd+bwd = 46.6GB / 48GB, ~4.5s/step (gen256/cond512)","b":1},
])
pdf.savefig(fig); plt.close(fig)

# ---- Slide 9 ----
fig,ax=new_slide(); titlebar(ax,"8. 알고리즘 (의사코드)",9)
bullets(ax,[
 {"k":"code","t":
   "prompt_embeds = VLM(source,target,prompt).detach()   # 1회, 이후 offload\n"
   "z_src = VAE(source).detach()                          # 소스 latent(고정 타깃)\n"
   "w ← N(0, 1e-2)          # 평탄면 탈출용 랜덤 초기화\n"
   "for c in binary_search():\n"
   "  for step in 1..N:\n"
   "    t ~ U(timesteps);  δ = ε·tanh(w);  x' = clamp(source+δ)\n"
   "    z0_hat = z_t − σ·Transformer(z_t, t, [VAE(x'), prompt_embeds, ...])\n"
   "    L = ||δ||_p + c·max(1−cos(z0_hat, z_src) − margin, −κ)\n"
   "    Adam.step(grad _w L)\n"
   "  update c by success / failure"},
])
pdf.savefig(fig); plt.close(fig)

# ---- Slide 10 ----
fig,ax=new_slide(); titlebar(ax,"9. 평가 지표 & 다음 단계",10)
bullets(ax,[
 {"t":"보호 성공: 출력 ↔ 소스 유사도(LPIPS/SSIM/identity) — null-edit 수렴도"},
 {"t":"ISM(ArcFace): 출력 얼굴이 소스 신원과 멀어졌는가 (도용 방지 관점)"},
 {"t":"비가시성: 소스 vs 보호소스 PSNR/SSIM/LPIPS"},
 {"t":"강건성: JPEG·리사이즈·정화(purification) 통과 후 효과 잔존율"},
 {"t":"PGD vs CW ablation: 동일 효과 지점에서 왜곡 비교(CW 우위 근거)"},
 {"k":"sp","h":0.02},
 {"t":"다음: 본 설계대로 CW 공격 루프 구현 → headswap 출력으로 검증","b":1},
])
pdf.savefig(fig); plt.close(fig)

pdf.close()
print("saved: qwen_null_edit_CW_design.pdf")
