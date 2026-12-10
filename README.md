<div align="center">

<img src="docs/media/icon.png" width="128" alt="Model S app icon" />

# Model S

**Photo in, textured 3D asset out, in about three minutes, entirely on your Mac.**

A native macOS app for Apple Silicon that turns a single image into a PBR-textured 3D mesh with Hunyuan3D-2.1, running in-process on MLX Swift. No cloud, no Python, no uploads.

<sub>Built on top of <a href="https://github.com/jfmiller52/Modelr2">Modelr2</a> by jfmiller52, a fork of <a href="https://github.com/ZimengXiong/Modelr">Modelr</a> by Zimeng Xiong.</sub>

[![macOS 14+](https://img.shields.io/badge/macOS-14%2B-111?logo=apple&logoColor=white)](#quick-start)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-only-111?logo=apple&logoColor=white)](#quick-start)
[![Swift](https://img.shields.io/badge/Swift-6-F05138?logo=swift&logoColor=white)](https://swift.org)
[![MLX](https://img.shields.io/badge/MLX-Swift-0A84FF)](https://github.com/ml-explore/mlx-swift)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E)](LICENSE)

</div>

<!-- DEMO VIDEO: after pushing, drag docs/media/demo.mp4 into this README in GitHub's web editor
     and replace this comment with the https://github.com/user-attachments/assets/... URL it inserts. -->

<br />

<p align="center">
  <img src="docs/media/showcase.jpg" width="860" alt="Loon, otter and fox: input photo → 2.1 SMD shape → PBR painted asset" />
</p>

<p align="center"><sub>Each row: one photo → ~23 s mesh → 512 px PBR paint in under 3 min. Unedited app output, rendered in Blender; M5, 24 GB.</sub></p>

---

## Why Model S

|  |  |
|---|---|
| **Fast** | 4-step distilled shape model: a full mesh in about 23 s, against several minutes for stock 30-step sampling. |
| **Private** | Everything runs locally on MLX + Metal. Your images and models stay on your machine. |
| **Production-ready output** | Watertight mesh, xatlas UVs, albedo + metallic-roughness + normal + AO maps, exported as GLB. |
| **Native** | SwiftUI app with a live 3D viewport, batch queue and on-disk caches. No Python runtime, no server. |

## Benchmarks

Apple M5, 24 GB. Times are wall-clock for one image.

### Shape

| Model | Steps | Denoise | Decode | Total | Faces |
|---|---:|---:|---:|---:|---:|
| Hunyuan3D-2.1 (stock, CFG)¹ | 30 | 336 s | 113 s | ~7.5 min | ~270k |
| **2.1 SMD**, octree 256 | **4** | **15.9 s** | **6.7 s** | **≈ 23 s** | 339k |
| 2.1 SMD, octree 384 | 4 | | | 45 s | 596k |
| 2.1 SMD, octree 512 | 4 | | | 72 s | 1.06M |
| Re-decode at 384/512 from cached latent | 0 | skipped | | seconds | |

<sub>¹ Debug build, so an upper bound. The SMD rows are Release builds.</sub>

### PBR paint (512 px, 6 views)

| Pipeline | Steps | Time |
|---|---:|---:|
| fp32 baseline | 15 | ~5 min |
| **fp16 + FasterCache (High preset)** | **12** | **~2 min 47 s**² |

<sub>² Includes a fresh xatlas UV unwrap of a 330k-face mesh. Cached unwraps finish faster.</sub>

## What's inside

<details open>
<summary><b>Shape generation</b></summary>

- **2.1 SMD, 4-step shape.** Fuses the [SMD](https://huggingface.co/zjwfufu/SMD-Hunyuan3D-2.1-Shape) LoRA adapter onto Hunyuan3D-2.1 at load time. Sampling needs no CFG.
- **Correct Hunyuan attention layout.** Q/K/V are split the same way the reference PyTorch does (a mixed head split). The standard split gives empty meshes from the distilled model.
- **Sparse MoE routing.** Only the top-2 of 8 experts run per token.
- **Cross-attention KV cache.** Image-conditioning K/V are computed once per run, not once per step.
- **FlashVDM-style decoder.** fp16 geometry decoder with adaptive top-k key selection; about 28 % faster at the same face count.
- **Fused kernels.** `MLXFast` layer/RMS norm and a compiled GELU, about 25 % faster per DiT step.
- **Latent reuse.** Re-decode at a finer octree (256 → 384 → 512) without running diffusion again.
- **Cleanup.** Floating-island removal and crease-preserving Taubin smoothing.
</details>

<details open>
<summary><b>PBR texture painting</b></summary>

- **fp16 paint pipeline.** UNet, VAE, DINOv2 and RealESRGAN run in fp16, with GroupNorm and softmax kept in fp32 internally. About 1.85× faster and half the memory.
- **FasterCache.** The unconditional branch is reused in the second half of denoising, which gives a 12-step High preset.
- **3D-locked colour match.** Generated views are matched to the reference photo's colour statistics without moving any pixels off the geometry.
- **Two-band bake.** Low-frequency colour is blended across views; high-frequency detail comes from the view that faces each surface best. Grazing angles fall off softly.
- **Auto oblique views.** ±30° views are added automatically when more than 6 % of the surface is occluded.
- **GPU normal + AO bake.** Tangent-space normals and 64-ray AO on Metal, previewed live in the viewport.
- **xatlas UVs** with 4 px bilinear gutter padding, cached on disk.
</details>

<details>
<summary><b>Workflow</b></summary>

- **Batch Generate.** Queue many images through background removal → shape → paint → GLB export, unattended.
- **Persistent caches** for fused/quantized weights and UV unwraps, so a second run starts in seconds.
- **In-app model manager** that downloads only the checkpoints you choose.
</details>

## Quick start

Requirements: an Apple Silicon Mac, macOS 14+, Xcode, [`xcodegen`](https://github.com/yonaskolb/XcodeGen), and the Metal toolchain.

```sh
brew install xcodegen
xcodebuild -downloadComponent MetalToolchain
```

```sh
git clone https://github.com/OWNER/REPO.git && cd REPO
make run        # Debug build + launch
make test       # unit test suite
make release    # Apple Silicon Release build → .derived/Build/Products/Release/Model S.app
```

On first launch, open **Settings → Models** and download the checkpoints you want. **2.1 SMD** plus **PBR paint** is the recommended pair. Models and projects are stored in `~/Library/Application Support/Modelr/`.

## Lineage & credits

Model S is built directly on **Modelr2**, which is itself a fork of **Modelr**. Everything after Modelr2 (the 2.1 SMD shape path, the fp16 + FasterCache paint, and the speed and bake work listed above) is new in Model S.

```
Modelr  ──►  Modelr2  ──►  Model S
```

- **[Modelr](https://github.com/ZimengXiong/Modelr)** and **[Hunyuan3D-Swift](https://github.com/ZimengXiong/Hunyuan3D-Swift)** by **[Zimeng Xiong](https://github.com/ZimengXiong)**: the original macOS app, its reducer architecture, and the MLX Swift shape/paint engines.
- **[Modelr2](https://github.com/jfmiller52/Modelr2)** by **[jfmiller52](https://github.com/jfmiller52)**: the Hunyuan3D-2.1 shape slot, compiled denoise steps, and model-selection fixes.
- **[SMD-Hunyuan3D-2.1-Shape](https://huggingface.co/zjwfufu/SMD-Hunyuan3D-2.1-Shape)** by zjwfufu: the 4-step distilled shape adapter.
- **[Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)** by Tencent Hunyuan: the shape and paint models.
- **[MLX Swift](https://github.com/ml-explore/mlx-swift)** by Apple ML Research, and **[xatlas](https://github.com/jpcy/xatlas)**.

## License

- **Code:** MIT. Copyright © 2026 Zimeng Xiong; Copyright © 2026 Sidharth CS (Model S modifications). See [LICENSE](LICENSE).
- **Model weights** are not included. They are downloaded at runtime and are governed by the **Tencent Hunyuan 3D Community License**, which:
  - does not cover the EU, UK or South Korea;
  - requires a separate licence from Tencent for products above 1M monthly active users.

## Star history

<a href="https://star-history.com/#OWNER/REPO&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=OWNER/REPO&type=Date&theme=dark" />
    <img alt="Star history chart" src="https://api.star-history.com/svg?repos=OWNER/REPO&type=Date" />
  </picture>
</a>
