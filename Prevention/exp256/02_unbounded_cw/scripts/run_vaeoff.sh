#!/bin/bash
# VAE 항 완전 차단: tau_vae=1.05 이면 s_vae<=1.0 이므로 h=max(s-1.05,-0.05)=-0.05 고정,
# 기울기가 항상 0 이라 손실에 기여하지 않는다. (tau_vae=1.0 은 0.95 까지 밀어내므로 부적절)
E=/data2/deepfake/exp256
bash $E/run_pipeline.sh UB_vaeOFF 1.05 -0.12
echo "VAEOFF_DONE $(date)"
