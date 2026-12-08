# Pilot VAE + Ours — Blackwell handoff

Local 6 generators (SimSwap·UniFace·BlendFace·DiffFace·DiffSwap·InstantID) are DONE for this pilot pair.
This package covers the remaining **VAE 4 (Klein-4B/9B, Qwen2511/2509) + Ours(t010/t025)**.

## Pilot pair (1 per dataset, index 000)
```
<ds>/source/000.png            clean source (identity donor / "head")
<ds>/target/000.png            target (canvas / "body")
<ds>/protected/<method>/000.png    protected source for 5 methods
    methods = faceshield, anti, disrupting, cmua, initiative
```
datasets: celebahq, vggface2hq

## Step 1 — Generate Ours protection (t010, t025) on the 2 sources
Confirmed loss (from driver_stage3_ours.sh): λ 1:1, 3-encoder max3, τ_arc −0.50.
Needs IRSE ckpt (irse101.tar, on Blackwell), Qwen VAE, ArcFace, + face masks.
```
# make masks for the 2 sources first (prep_mainexp_masks.py), then per τ:
cd ~/Proactive_Defense/qwen_edit_attack/celeba_study
for TAU in 0.10 0.25; do
  CUDA_VISIBLE_DEVICES=0 STEPS=200 BSEARCH=3 LAM_VAE=1.0 LAM_ARC=1.0 LAM_NET=0 \
    ID_MODE=max3 MERGE=max IRSE_CKPT=/path/irse101.tar TAU_VAE=$TAU TAU_ARC=-0.50 EOT_K=4 EOT_MIN=0.25 \
    SRC_DIR=<pilot sources> MASK_DIR=<pilot masks> OUT_DIR=<protected_ours_t$TAU> \
    $PY attack_ensemble.py
done
```
→ protected sources: `ours_t010/000.png`, `ours_t025/000.png` per dataset.

## Step 2 — VAE headswap for clean + 5 methods + Ours(2) = 8 method-sets
**IMPORTANT: use the `protect_image` env** (has `QwenImageEditPlusPipeline`), NOT qwen-edit.
Runner convention: `body = target, head = source(protected)`. CSV columns: pair_id,source,target.
```
# Qwen (2 models):
QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors  # 2511
QWEN_MODEL=Qwen/Qwen-Image-Edit-2509 BFS_LORA=bfs_head_v4_qwen_image_edit_2509.safetensors  # 2509
PAIRS_CSV=<method_ds.csv> OUT=<out/qwen2511/method_ds> CUDA_VISIBLE_DEVICES=0 \
  <protect_image python> swap_runners/qwen_batch_lora_pair.py
# Klein (2 sizes):
KLEIN_SIZE=4b  (FLUX.2-klein-4B)  /  KLEIN_SIZE=9b  (FLUX.2-klein-9B)
PAIRS_CSV=<method_ds.csv> OUT=<out/klein4b/method_ds> KLEIN_SIZE=4b CUDA_VISIBLE_DEVICES=0 \
  <python> swap_runners/klein_swap_pair.py
```
For each (VAE model × method-set × dataset), CSV source = clean source OR protected/<method>/000.png,
target = target/000.png. clean uses source/000.png.

## Step 3 — Return
Send back the swaps as `<generator>/<method_or_clean>/<ds>_000.png` for the 4 VAE generators
(+ the 2 Ours protected sources). I will assemble the final 10-generator pilot grids
(batch B: rows = 10 generators, cols = Source | Protected-Source | Target | Clean-Swap | Protected-Swap).

## Notes
- VAE does HEAD swap (whole head via BFS LoRA), so ISM_source is structurally high — footnote when comparing to GAN/Diffusion (face-only).
- manifest.json lists the exact source/target filenames.
