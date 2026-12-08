# DeepFake Generation & Prevention Frameworks

This repository is a curated collection of various open-source frameworks and tools for DeepFake image generation and its prevention/mitigation.

## 📂 Directory Structure

1. **`Prevention/` (DeepFake Prevention & Face-Swap Tools)**
   - A compilation of various face-swapping and generation control models:
     - **`ComfyUI`**: A node-based user interface for Stable Diffusion image generation.
     - **`DiffFace`**: Diffusion-based face swapping/manipulation technique.
     - **`DiffSwap`**: High-quality diffusion-based face swapping framework.
     - **`facefusion`**: Next-generation, high-performance all-in-one face swapper and enhancer.
     - **`InstantID`**: State-of-the-art single-image identity-preserving image generation.
     - **`IP-Adapter`**: Adapter models for controlling diffusion models using image prompts.
     - **`SimSwap`**: An arbitrary face swapping framework.
     - **`neutral_distribution/`**: Analysis scripts regarding neutral distribution profiles.

2. **`GAN/` (GAN-based Image Generation Models)**
   - **`StarGAN`**: Multi-domain image-to-image translation network.
   - **`hyperstyle`**: Hypernetwork-based GAN inversion for image editing/reconstruction.

3. **`InstantID/`**
   - Independent workspace containing pipeline tests and standalone execution scripts (such as `infer.py`, `infer_full.py`).

---

## 🧪 Experiment Records (Deepfake prevention, 2026-06 ~ 11)

Records of proactive face-swap defense experiments (protective perturbations on the identity source image). The documents are written in Korean.

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — repository map: how the index, documents, stage folders and server originals connect, with a research-flow diagram
- **[EXPERIMENTS.md](EXPERIMENTS.md)** — research flow: question → work → results → conclusion for each stage
- **[REPRODUCE.md](REPRODUCE.md)** — reproduction guide: server paths, environments, data/weight locations, run commands

| Folder | Contents |
|---|---|
| [`Prevention/no_prompt_image_edit/`](Prevention/no_prompt_image_edit/), [`Prevention/Instant/InstantID-faceswap/`](Prevention/Instant/InstantID-faceswap/) | ① DiffFace/DiffSwap patches, first InstantID C&W experiment |
| [`Prevention/qwen_edit_attack/`](Prevention/qwen_edit_attack/) | ② VAE-path attack on Qwen-Image-Edit |
| [`Prevention/cross_model_ablation/`](Prevention/cross_model_ablation/) | ③ Channel ablation across 6 editing models |
| [`Prevention/swap_runners/`](Prevention/swap_runners/), [`Prevention/abl/`](Prevention/abl/), [`Prevention/main_exp/`](Prevention/main_exp/), [`Prevention/baselines/`](Prevention/baselines/) | ④ Swap-model runners, encoder ablation, loss design records, upstream repositories |
| [`Prevention/exp256/`](Prevention/exp256/) | ⑥ 256-resolution experiments (sub-stages 01–07) |

---

## 🛠 Git Management & Cleanup Policy

To keep the repository slim and prevent upload errors with large binary files, the following policies are enforced:

1. **Exclusion of Large Files (`.gitignore`)**:
   - Virtual environment folders (e.g., `GAN/StarGAN/venv_StarGAN/`) are excluded.
   - Model weight checkpoints (`*.pth`, `*.ckpt`, `*.pt`, `*.onnx`, `*.dat`, `*.bin`, `*.hash`) and logs/cache outputs are excluded.
   - Image datasets and compressed archives (`*.zip`, `*.tar`, `*.gz`, etc.) are excluded.
2. **Subdirectory `.git` Backup**:
   - Cloned open-source project subdirectories have their internal `.git` directories renamed to `.git_backup`. This allows the root Git repository to track all modifications as standard source code.
