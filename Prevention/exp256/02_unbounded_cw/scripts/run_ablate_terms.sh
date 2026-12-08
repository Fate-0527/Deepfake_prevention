#!/bin/bash
# 항별 절제 — 어느 제약이 DiT 방어를 실제로 떠받치는가.
#   tau 를 1.0 으로 두면 제약이 항상 만족되어 그 항의 기울기가 0 이 된다(= 끔).
E=/data2/deepfake/exp256
bash $E/run_pipeline.sh UB_noVAE 1.0  -0.12    # VAE 항 끔, ArcFace 만
bash $E/run_pipeline.sh UB_noID  0.71  1.0     # ArcFace 항 끔, VAE 만
echo "ABLATE_TERMS_DONE $(date)"
