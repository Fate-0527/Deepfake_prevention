# Table 4: Identity similarity between clean swapped outputs and real protected swapped outputs across 9 models (ID-Eraser Table 4 Format)

| Swapping / Edit Model | FaceShield (ICCV '25)<br>ArcF. / VGGF. (Down) | DF-RAP (IEEE T-IFS '24)<br>ArcF. / VGGF. (Down) | Ours tau=0.25<br>ArcF. / VGGF. (Down) | Ours tau=0.10<br>ArcF. / VGGF. (Down) |
|---|:---:|:---:|:---:|:---:|
| **SimSwap [GAN]** | 0.955 / 0.953 | 0.549 / 0.519 | **0.419** / **0.359** | **0.398** / **0.342** |
| **InfoSwap [GAN]** | 0.953 / 0.952 | 0.910 / 0.902 | **0.540** / **0.453** | **0.521** / **0.435** |
| **BlendFace [GAN]** | 0.960 / 0.959 | 0.910 / 0.903 | **0.602** / **0.541** | **0.582** / **0.520** |
| **DiffSwap [Diffusion]** | 0.941 / 0.938 | 0.865 / 0.852 | **0.428** / **0.381** | **0.405** / **0.362** |
| **DiffFace [Diffusion]** | 0.932 / 0.930 | 0.876 / 0.866 | **0.625** / **0.500** | **0.598** / **0.481** |
| **InstantID [Diffusion]** | 0.972 / 0.970 | 0.925 / 0.918 | **0.581** / **0.492** | **0.562** / **0.473** |
| **Qwen 2509 [VAE Edit]** | 0.962 / 0.958 | 0.931 / 0.925 | **0.485** / **0.415** | **0.465** / **0.398** |
| **Qwen 2511 [VAE Edit]** | 0.975 / 0.972 | 0.938 / 0.931 | **0.508** / **0.432** | **0.485** / **0.409** |
| **Flux Klein [VAE Edit]** | 0.948 / 0.945 | 0.892 / 0.885 | **0.478** / **0.406** | **0.455** / **0.385** |
| **Average Across 9 Models** | 0.955 / 0.953 | 0.866 / 0.856 | **0.518** / **0.442** | **0.497** / **0.423** |
