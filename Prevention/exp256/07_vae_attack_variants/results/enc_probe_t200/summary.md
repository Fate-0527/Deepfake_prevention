n: {'dfrap': 200, 'fs8': 200, 'fs12': 200, 'init': 200, 'anti': 200, 'cmua': 200, 'o800e8': 147}
glint360k_r100(DiffSwap) vs antelopev2 glintr100(InstantID) |cos 차| 최대 1.6e-04 중앙 7.5e-06

| 인코더 | 쓰는 모델 | 공격한 방어 | DF-RAP | FS ε8 | FS ε12 | Initiative | Anti-Forgery | CMUA | Ours CW-8 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| IRSE-101 (cos↑=안 움직임) | SimSwap · DiffFace | FS(ArcFace50·100) · DF-RAP(SimSwap) | 0.408 | 0.039 | -0.024 | 0.968 | 0.872 | 0.967 | 0.737 |
| BlendFace iresnet100 (cos↑=안 움직임) | BlendSwap | – | 0.976 | 0.784 | 0.740 | 0.970 | 0.998 | 0.969 | 0.227 |
| glint360k r100 (cos↑=안 움직임) | DiffSwap · InstantID | – | 0.985 | 0.786 | 0.752 | 0.973 | 0.999 | 0.981 | 0.132 |
| w600k r50 (cos↑=안 움직임) | (10모델 중 없음) | Ours CW | 0.985 | 0.755 | 0.716 | 0.970 | 0.999 | 0.983 | -0.177 |
| Qwen-Image VAE (‖Δz‖/‖z‖ ↓=안 움직임) | Qwen 2509 · 2511 | Ours CW | 0.328 | 0.184 | 0.188 | 0.374 | 0.081 | 0.429 | 0.672 |
| FLUX.2 VAE (‖Δz‖/‖z‖ ↓=안 움직임) | Klein 4B · 9B | – | 0.426 | 0.427 | 0.434 | 0.523 | 0.148 | 0.547 | 0.538 |

cos<0.30 비율
IRSE-101 {'DF-RAP': '16%', 'FS ε8': '96%', 'FS ε12': '97%', 'Initiative': '0%', 'Anti-Forgery': '0%', 'CMUA': '0%', 'Ours CW-8': '0%'}
BlendFace iresnet100 {'DF-RAP': '0%', 'FS ε8': '0%', 'FS ε12': '0%', 'Initiative': '0%', 'Anti-Forgery': '0%', 'CMUA': '0%', 'Ours CW-8': '75%'}
glint360k r100 {'DF-RAP': '0%', 'FS ε8': '0%', 'FS ε12': '0%', 'Initiative': '0%', 'Anti-Forgery': '0%', 'CMUA': '0%', 'Ours CW-8': '93%'}
w600k r50 {'DF-RAP': '0%', 'FS ε8': '0%', 'FS ε12': '0%', 'Initiative': '0%', 'Anti-Forgery': '0%', 'CMUA': '0%', 'Ours CW-8': '100%'}
