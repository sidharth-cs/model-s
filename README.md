<div align="center">

# Model S

A native macOS Apple Silicon app that turns photos into textured PBR 3D meshes completely on-device using MLX Swift — with 4-step SMD Hunyuan3D-2.1 shape generation, fast fp16 PBR texture painting, and batch processing.

</div>

## What is this?

**Model S** builds on [Modelr](https://github.com/ZimengXiong/Modelr) by [Zimeng Xiong](https://github.com/ZimengXiong) and the [Modelr2](https://github.com/jfmiller52/Modelr2) fork by [jfmiller52](https://github.com/jfmiller52). Everything runs locally in-process with MLX Swift — your photos and 3D assets never leave your Mac.

## Credits

- **[Modelr](https://github.com/ZimengXiong/Modelr)** & **[Hunyuan3D-Swift](https://github.com/ZimengXiong/Hunyuan3D-Swift)** by **Zimeng Xiong** — original macOS app, reducer architecture, and MLX Swift shape/paint engines.
- **[Modelr2](https://github.com/jfmiller52/Modelr2)** by **jfmiller52** — Hunyuan3D-2.1 shape slot, compiled denoise steps, and model selection fixes.
- **[SMD-Hunyuan3D-2.1-Shape](https://huggingface.co/zjwfufu/SMD-Hunyuan3D-2.1-Shape)** — 4-step distilled shape adapter.

## What’s New in Model S

### Shape Generation
- **4-Step SMD Hunyuan3D-2.1 Shape (`2.1 SMD`):** Fuses the ~530 MB SMD adapter onto Hunyuan3D-2.1 Shape for ~25 s mesh generation on Apple Silicon without external CFG.
- **Sparse MoE Routing (`PlainRoutedExperts`):** Computes only the top-2 routed experts per token instead of all 8.
- **DiT Cross-Attention KV Cache:** Precomputes static cross-attention K/V once per run across all denoising steps.
- **Shape Latent Reuse:** Caches the last denoised latent in memory so re-decoding at a finer octree (e.g. `256 → 384/512`) skips diffusion and finishes in seconds.
- **Multi-View Shape Conditioning & Cleanup:** Supports optional extra reference views, floating-island removal, and crease-preserving Taubin smoothing.

### PBR Texture Painting
- **Full `float16` PBR Paint (~1.85× faster, half RAM):** Runs UNet, VAE, DINOv2, and RealESRGAN in `float16` with `float32`-internal GroupNorm and softmax, verified pixel-identical to `float32` at full precision (`quantBits = 0`).
- **FasterCache Uncond Reuse + 12-Step High Preset:** Alternates cached unconditional predictions in the second half of denoising for ~2-minute 512px PBR paints with clean side/back views.
- **3D-Locked Photo Colour Match:** Matches per-channel mean/std of all generated views to the reference photo without shifting pixels off sculpted 3D geometry.
- **Two-Band Bake, `xatlas` UV Gutter Padding & Auto Oblique Views:** Blends low-frequency colour across views with high-frequency detail from the best-facing view, adds 4 px `xatlas` bilinear padding, and automatically enables ±30° oblique views when >6% of the mesh is occluded.
- **GPU Normal & Ambient Occlusion Baking:** Bakes tangent-space normal maps and 64-ray AO maps on Metal with live preview in the 3D viewport, plus bilinear 4× upscaling for metallic-roughness maps.

### Workflow
- **Batch Generate:** Queue multiple images for one-by-one background removal, 3D shape generation, PBR painting, and optional auto-export to GLB.
- **Disk Caches:** Persistent caches for fused/quantized shape weights and `xatlas` UV unwraps.

## Quick Start

Requires an Apple Silicon Mac, macOS 14+, Xcode, `xcodegen`, and the Metal toolchain:

```sh
xcodebuild -downloadComponent MetalToolchain
```

Build and run:

```sh
make
make run
```

- `make test` runs the full unit test suite (125 tests).
- `make release` builds the Apple Silicon Release app (`Model S.app`).

Open **Settings → Models** inside the app to download the checkpoints you want. App data and models live under `~/Library/Application Support/Modelr/`.

## Licenses

- **App & Engine Code:** MIT License — Copyright (c) 2026 Zimeng Xiong; Copyright (c) 2026 Sidharth CS (Model S modifications). See [LICENSE](LICENSE).
- **Model Weights:** Downloaded Hunyuan3D checkpoints are governed by the **Tencent Hunyuan 3D Community License** (not available in the EU, UK, or South Korea; commercial deployments above 1M monthly active users require a separate license from Tencent).
