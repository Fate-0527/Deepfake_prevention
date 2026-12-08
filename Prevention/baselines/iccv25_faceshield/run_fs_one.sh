#!/bin/bash
# args: DS GPU PORT
DS=$1; GPU=$2; PORT=$3
cd /data2/deepfake/DeepFake_Prevention/Prevention/iccv25_faceshield
FS=/home/deepfake/miniforge3/envs/faceshield/bin
CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=1 $FS/torchrun \
 --nproc_per_node=1 --nnodes=1 --master_addr=127.0.0.1 --master_port=$PORT --node_rank=0 \
 ddpwrapper.py --module 'attack' --seed 7730 \
 --model_path runwayml/stable-diffusion-v1-5 --vae_model_path stabilityai/sd-vae-ft-mse \
 --unet_config utils/unet/unet_config15.json \
 --pretrained_ip_adapter_path utils/unet/ip_adapter/ip-adapter_sd15.bin \
 --image_encoder_path h94/IP-Adapter \
 --pretrained_arcface50_path models/arcface50_checkpoint.tar \
 --pretrained_arcface100_path models/arcface100_checkpoint.tar \
 --save_path /data2/deepfake/DeepFake_Prevention/Prevention/pdbench/faceshield_bench/fs_raw/$DS \
 --resize_shape 512 --proj_func l1 --attn_func l2 --attn_threshold 0.2 --arc_func cosine \
 --total_iter 30 --noise_clamp 12 --step_size 1 \
 --image_path /data2/deepfake/DeepFake_Prevention/Prevention/iccv25_faceshield/data/fs_$DS
