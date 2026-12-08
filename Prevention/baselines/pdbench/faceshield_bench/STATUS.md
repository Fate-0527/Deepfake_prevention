# FaceShield-protocol baseline run — overnight status (2026-08-15)

## What was set up
- **Protocol = FaceShield**: 100 source-target **pairs** per dataset, protect the SOURCE, swap onto its paired TARGET, measure ISM(source, swap).
- **Datasets**: CelebA-HQ + VGGFace2-HQ. Lists in `bench_lists.json` (seed 0).
- **Generator**: SimSwap (pdbench wrapper, weights present). 256×256, non-aligned protocol (same as ICML pdbench / the published baseline numbers).
- **Defense baselines run (pdbench unified impls)**: `pgd`, `leat`(Latent/LEAT), `disrupting`(Disrupting-Deepfake), `anti`(Anti-Forgery) + `clean`.
- **Env**: `/data2/cache/pipeline/envs/df-defense` (torch 2.12; needed `torch.load(weights_only=False)` patch for SimSwap's pickled ArcFace .tar — done inside the runner).

## Files
- `run_fs_baselines.py` — generation runner (env DATASET, GPU). Resumable.
- `score_fs.py` — CPU scorer (antelopev2): ISM_prot, CIDR, protect%, PSNR, SSIM → `scores.csv` + `report.txt`.
- `chain_score.sh` — waits for both gen runs, then scores automatically.
- `out/<dataset>/<method>/{protected,swap}/NNN.png`, `out/<dataset>/clean/swap/NNN.png`
- logs: `log_celebahq.txt`, `log_vggface2hq.txt`, `report.txt` (final table), `score_status.txt`

## Deviations / caveats (IMPORTANT — for you to decide)
1. ~~VGGFace2-HQ only 93 identities~~ **RESOLVED (2026-08-15)**: the HQ set was packed in 10 zips (VGGFac01-10.zip = 8,631 identities total) with only 93 extracted. Extracted VGGFac01.zip (873 ids) → rebuilt vggface2hq list with **200 DISTINCT identities** (100 src + 100 tgt, 1 img each, src∩tgt=0), regenerated all baselines. Now fully FaceShield-compliant + HQ quality. (More ids available: unzip VGGFac02-10.)
2. **CelebA-HQ identity labels unavailable** (`identity_CelebA.txt` not on disk). Used 200 **distinct images** from the 30k pool — not guaranteed identity-disjoint (collisions unlikely but possible). If you have the CelebA identity file, we can enforce it.
3. **Only SimSwap so far.** Other pdbench generators present (blendface, diffface, diffswap, stargan, etc.) — need per-wrapper weight checks. Trained-defense Tier-2 (DF-RAP full ComGAN, CMUA via `run_cmua.py`, NullSwap, TCA-GAN) NOT yet run.
4. Baselines are the training-free/optimization set (PGD/LEAT/Disrupting/Anti-Forgery). This matches the "Tier-1 training-free siblings" plan; Tier-2 trained SOTA is the next step.

## Next steps (after loss-fn fix lands)
- Add generators: blendface, diffface, diffswap (verify weights) → the Diffusion/GAN axis.
- Add trained baselines: CMUA (`run_cmua.py`), DF-RAP, NullSwap, TCA-GAN.
- Plug OUR method (CW-VAE) into the same 100-pair lists for head-to-head.
- VAE-edit column (Qwen/Flux) — our uncontested gap.
