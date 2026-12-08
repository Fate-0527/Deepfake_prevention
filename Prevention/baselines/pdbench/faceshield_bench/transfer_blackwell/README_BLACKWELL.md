# FaceShield-protocol baseline swap package → Blackwell diffusion/VAE axis

## What this is
Protected source images for **7 defenses**, ready to be swapped by the diffusion/VAE
generators that are already set up on Blackwell (`/home/deepfake/Proactive_Defense`).
GAN axis (SimSwap) is already done locally — this covers the diffusion + VAE columns.

## Protocol (must match locally)
- **FaceShield protocol: 100 source-target PAIRS per dataset.** Pair `i` = `source/{i}.png` + `target/{i}.png`.
- Protect the SOURCE, swap the (protected) source onto its paired target, measure identity of the swap vs the source.
- Same 100 pairs for every generator and every method (so columns are comparable).

## Layout
```
<ds>/source/000..099.png        original (unprotected) source  — for clean swap + ISM reference
<ds>/target/000..099.png        the paired target (canvas) for each source
<ds>/protected/<method>/000..099.png   protected source per defense
```
- datasets: `celebahq` (100 distinct images), `vggface2hq` (200 distinct identities, 100 src + 100 tgt)
- methods: faceshield, pgd, leat, disrupting, anti, cmua, df_rap
- **clean** = swap `source/{i}.png` (no protection) onto `target/{i}.png`

## Steps on Blackwell (per generator: DiffFace, DiffSwap, InstantID, Qwen2509/2511, Flux-klein 4b/9b)
1. For each pair i and each method m (+clean): `swap = G(identity=protected_or_source_i, canvas=target_i)`.
   - Use each generator's OWN correct swap entry point (the working cross-model runners), NOT a full-body target.
   - Feed a proper **face** target (align/crop as that generator expects). This is the fix for the earlier
     bug where diffswap/instantid got full-body targets.
2. Save swaps as `swaps/<generator>/<method>/{i}.png`.
3. Score: `ISM = cos(ArcFace(swap_i), ArcFace(source_i))`  (antelopev2/insightface). Lower = better protection.
   `CIDR = 1 - (1 - ISM_clean) / (1 - ISM_prot)`, clip ≥0. Higher = better.
4. Report per (generator × method): mean ISM_prot, CIDR, protect%, + PSNR/SSIM(protected vs source), effective n.

## Local SimSwap reference (already computed, for sanity)
CelebA-HQ clean ISM 0.435; CIDR: leat 0.48 / pgd 0.34 / disrupting 0.30 / df_rap 0.30 / faceshield 0.21 / anti 0.11 / cmua 0.01.
Expectation on diffusion: FaceShield should RISE (its home turf); SimSwap-white-box methods (leat/pgd) should DROP.
On VAE (Qwen/Flux): all baselines expected to collapse — that is the contribution column (ours goes here later).

## Notes
- `manifest.json` has counts/notes.
- vggface2hq clean-swap face detection was ~60/100 on SimSwap (256 non-aligned); with proper alignment on
  Blackwell generators this should improve — verify clean swaps with a grid FIRST before trusting numbers.
