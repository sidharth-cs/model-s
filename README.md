<div align="center">

# Modelr2

A native macOS app that turns one photo into a 3D mesh on your Mac. This fork adds a downloadable Hunyuan3D 2.1 shape model, lower-memory paint, and a fix for Generate when only the large models are installed.

[![License: MIT](https://img.shields.io/github/license/jfmiller52/Modelr2?style=for-the-badge)](https://github.com/jfmiller52/Modelr2/blob/main/LICENSE)
[![Stars](https://img.shields.io/github/stars/jfmiller52/Modelr2?style=for-the-badge)](https://github.com/jfmiller52/Modelr2/stargazers)
[![Release workflow](https://img.shields.io/github/actions/workflow/status/jfmiller52/Modelr2/release.yml?style=for-the-badge)](https://github.com/jfmiller52/Modelr2/actions)

</div>

## What is this?

Modelr2 is a fork of [Modelr](https://github.com/ZimengXiong/Modelr) by [Zimeng Xiong](https://github.com/ZimengXiong). The original app runs image-to-3D shape and texture generation in-process with MLX Swift. Photos and meshes stay on the machine. Results render in SceneKit while they generate.

This fork keeps that app and its reducer architecture. It changes how a new project picks a model, how paint weights fit in memory, and which shape checkpoint you can install.

## Credit

Modelr, the MLX shape and paint packages, and the app architecture are Zimeng Xiong’s work. The MIT license in this repository is the original copyright notice. The shape and paint engines come from [Hunyuan3D-Swift](https://github.com/ZimengXiong/Hunyuan3D-Swift).

## What changed in this fork

- **Generate uses an installed model.** A new project follows the onboarding choice, then any installed shape or paint slot. Choosing “best quality” (large models only) no longer sends Generate at the missing small model and opens Settings with no explanation. If the saved slot is missing and the other one is installed, the project says so.
- **Paint can run in less memory.** Normal mode packs UNet and DINOv2 linears to 8-bit. The paint settings include a Memory control for 4-bit and full precision. Norms, embeddings, convolutions, and the VAE stay full precision. The first quantized run writes a sibling `.q4` or `.q8` file so the next launch skips the unpack.
- **Hunyuan3D 2.1 shape downloads from Models.** The third shape option installs the split MLX bundle [`dgrauet/hunyuan3d-2.1-mlx`](https://huggingface.co/dgrauet/hunyuan3d-2.1-mlx) (transformer, shape decoder, and image encoder, about 7.4 GB). The app checks each file’s hash. Onboarding’s “everything” choice still installs only the original four checkpoints.
- **Denoise steps are compiled.** Shape and paint steps go through `MLX.compile`, so each repeated step is one Metal graph.

## Models

Times for the original four slots were measured in the upstream app on an M4 Max, after mesh decimation and before paint.

| Slot | Checkpoint | Notes | Time |
|---|---|---|---|
| Shape · Small | `hunyuan3d-dit-v2-mini` (0.6B) | Fastest, lower RAM | ~52 s |
| Shape · Large | `hunyuan3d-dit-v2-0-turbo` (1.1B) | 8-step distilled | ~57 s |
| Shape · 2.1 | Hunyuan3D 2.1 MoE (3.3B) | Added in this fork. Download from Models | — |
| Paint · Color | `hunyuan3d-paint-v2-0` | RGB, 2048 atlas. 8-bit by default here | ~94 s |
| Paint · PBR | `hunyuan3d-paintpbr-v2-1` | Albedo and metallic-roughness, 4096 atlas | ~139 s |

## Quick Start

You need an Apple Silicon Mac, macOS 14 or later, Xcode, and the Metal toolchain. On Xcode 27, install that toolchain once:

```sh
xcodebuild -downloadComponent MetalToolchain
```

Clone the fork, generate the Xcode project, and build:

```sh
git clone https://github.com/jfmiller52/Modelr2.git
cd Modelr2
make
make run
```

`make` runs `xcodegen` and a Debug build. `make test` runs the unit tests. `make release` builds the Apple Silicon Release app.

Open **Settings → Models** and install the checkpoints you want. Shape 2.1 is listed there as its own install. App data stays under `~/Library/Application Support/Modelr/`.

The original author’s signed build of upstream Modelr is a separate download: [Modelr.zip](https://github.com/ZimengXiong/Modelr/releases/latest/download/Modelr.zip). That zip does not include the changes in this fork.

## How it runs

```mermaid
flowchart LR
  photo[Photo] --> cutout[Background cutout]
  cutout --> shape[Shape DiT]
  shape --> mesh[Octree SDF and marching cubes]
  mesh --> paint[Paint UNet]
  paint --> export[GLB OBJ STL PLY]
```

SwiftUI views read one app state. `AppReducer` is the only place that changes it. Downloads resume and are hash-checked. One job owns the GPU. Shape runs in `Packages/Hy3DMLX`. Paint runs in `Packages/HunyuanPaintMLX`.

## Project Structure

```
.github/
Design/
Packages/
Resources/
Sources/
Tests/
models/
scripts/
vendor/
DESIGN.md
LICENSE
Makefile
README.md
SECURITY.md
model_manifest.json
project.yml
```

`Packages/` holds the MLX engines. `Sources/Core/` holds the reducer, downloads, and model catalog. `models/shape-21/` is the config the 2.1 loader reads. `vendor/` pins MLX Swift.

## Documentation

| Resource | Description |
|----------|-------------|
| [DESIGN.md](DESIGN.md) | Reducer, job states, storage, and the original product rules |
| [SECURITY.md](SECURITY.md) | How to report a security issue |
| [models/shape-21/config.yaml](models/shape-21/config.yaml) | Architecture contract for the Hunyuan3D 2.1 shape slot |
| [LICENSE](LICENSE) | MIT license, copyright Zimeng Xiong |

## Contributing

Open an issue or a pull request on this fork. Read [DESIGN.md](DESIGN.md) before changing job state. Keep reducer changes covered by the unit tests in `Tests/`.

<a href="https://github.com/jfmiller52/Modelr2/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=jfmiller52/Modelr2" />
</a>

## License

MIT. Copyright (c) 2026 Zimeng Xiong. See [LICENSE](LICENSE).

---

<div align="center">

[![Star History Chart](https://api.star-history.com/svg?repos=jfmiller52/Modelr2&type=Date)](https://star-history.com/#jfmiller52/Modelr2&Date)

</div>
