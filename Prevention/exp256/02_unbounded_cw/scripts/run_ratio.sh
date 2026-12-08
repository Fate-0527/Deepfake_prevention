#!/bin/bash
# c 비율 축 스윕: c_vae : c_id. 총합 고정, 크기 축(c_cur)은 이진탐색이 따로 잡는다.
# 양 끝(0:1, 1:0)이 항별 절제에 해당한다.
E=/data2/deepfake/exp256
#                    TAG       τ_vae  τ_id   w_vae  w_id
bash $E/run_pipeline.sh R00   0.71  -0.12   0.0    2.0    # ID only  (VAE 항 끔)
bash $E/run_pipeline.sh R25   0.71  -0.12   0.5    1.5    # ID 우세
bash $E/run_pipeline.sh R75   0.71  -0.12   1.5    0.5    # VAE 우세
bash $E/run_pipeline.sh R100  0.71  -0.12   2.0    0.0    # VAE only (ID 항 끔)
echo "RATIO_DONE $(date)"
