# Generator_Adain_Upsample 구조 다이어그램

아래 파일을 VS Code에서 열고 Mermaid 미리보기를 사용하면 다이어그램이 렌더링됩니다.

```mermaid
flowchart TB
  %% Generator_Adain_Upsample structure (simplified)
  subgraph Generator_Adain_Upsample
    direction TB
    IN([Input image\n`B x 3 x H x W`])
    First[[first_layer\nPad7 + Conv7x7 -> Norm -> ReLU]]
    Down1[[down1\nConv3x3 s=2 64->128 -> Norm -> ReLU]]
    Down2[[down2\nConv3x3 s=2 128->256 -> Norm -> ReLU]]
    Down3[[down3\nConv3x3 s=2 256->512 -> Norm -> ReLU]]
    Bottle[[BottleNeck\n`n_blocks` x ResnetBlock_Adain]]
    Up3[[up3\nUpsample x2 -> Conv -> BN -> ReLU\n(512->256)]]
    Up2[[up2\nUpsample x2 -> Conv -> BN -> ReLU\n(256->128)]]
    Up1[[up1\nUpsample x2 -> Conv -> BN -> ReLU\n(128->64)]]
    Last[[last_layer\nPad7 + Conv7x7 -> Tanh -> (x+1)/2]]
    OUT([Output image\n`B x 3 x H x W`])

    IN --> First --> Down1 --> Down2 --> Down3 --> Bottle --> Up3 --> Up2 --> Up1 --> Last --> OUT
  end

  %% dlatents feeding
  dlatents([`dlatents\n(B x latent_size)`]) -->|same vector fed to each block| Bottle

  %% ResnetBlock detail
  subgraph ResnetBlock_Adain
    direction LR
    RB_in([x]) --> Conv1[Conv3x3 -> InstanceNorm]
    Conv1 --> Style1[ApplyStyle\nLinear(latent)-> scale,bias]
    Style1 --> Act1[ReLU]
    Act1 --> Conv2[Conv3x3 -> InstanceNorm]
    Conv2 --> Style2[ApplyStyle\nLinear(latent)-> scale,bias]
    Style2 --> OutAdd[(+ residual) -> out]
  end

  Bottle -.-> ResnetBlock_Adain

  %% ApplyStyle detail
  subgraph ApplyStyle_detail[ApplyStyle (per-block)]
    linear[Linear(latent_size -> 2*C)] --> reshape[reshape -> (2, C, 1,1)]
    reshape --> scale_bias[split -> scale (s0), bias (s1)]
    scale_bias --> apply[x = x*(1 + s0) + s1]
  end

  Style1 -.-> linear
  Style2 -.-> linear
```

팁: VS Code에서 파일을 연 뒤 우측 상단의 "Open Preview" 또는 `Ctrl+Shift+V`(Markdown preview)를 사용하면 Mermaid가 렌더링됩니다. 만약 Mermaid 확장이 없다면 "Markdown Preview Mermaid Support" 같은 확장을 설치하세요.
