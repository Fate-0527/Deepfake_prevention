# abl — ID 인코더 절제 G3a·G3b 이미지별 공격 기록 (2026-08)

서버 `/data2/deepfake/abl/{G3a,G3b}` 의 이미지별 json(공격 결과 수치)만 옮겼다. 보호본 png 는 제외.

- **G3a**: w600k_r50 을 뺀 구성
- **G3b (확정)**: `s_id = max(IR-SE-101, glint360k_r100, w600k_r50)`, τ_vae 0.10 / τ_arc −0.50

json 필드: `s_vae`(VAE 잠재 코사인), `s_irse`·`s_g360`·`s_r50`(인코더별 코사인), `L2`·`Linf`(섭동 크기), `success`, `secs`.
`NOG360_INVALID`, `NOIRSE_INVALID` 는 설정 오류로 무효 처리된 런이라 올리지 않았다.
요약 표(N=17, 모델별 CIDR)는 [../MAIN_EXPERIMENT_PLAN.md](../MAIN_EXPERIMENT_PLAN.md) 2절에 있다.
