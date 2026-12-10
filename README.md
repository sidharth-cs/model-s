<div align="center">

<img src="docs/media/icon.png" width="112" alt="Model S app icon" />

# Model S

**Turn one photo into a painted 3D model on your Mac.**

A native Apple Silicon app that runs Hunyuan3D-2.1 in-process on MLX Swift. It gives you a mesh in about 23 seconds and a full PBR texture in under three minutes, and nothing is uploaded anywhere.

<sub>Built on top of <a href="https://github.com/jfmiller52/Modelr2">Modelr2</a> by jfmiller52, a fork of <a href="https://github.com/ZimengXiong/Modelr">Modelr</a> by Zimeng Xiong.</sub>

</div>

https://github.com/user-attachments/assets/028e6927-1b3d-4a84-a0be-7475d5632a40

<p align="center"><sub>The whole run for one sea otter, recorded on an M5. Waiting is sped up 8–12×; orbiting the model plays in real time.</sub></p>

## One photo in, three characters out

<p align="center">
  <img src="docs/media/showcase.jpg" width="860" alt="Loon, otter and fox: input photo, then 2.1 SMD shape, then PBR painted asset" />
</p>

Each row is unedited app output: the photo after background removal, the 2.1 SMD mesh, and the painted model with albedo, metallic-roughness and normal maps. All three were rendered from the app's saved files in Blender.

## A mesh in 23 seconds

Stock Hunyuan3D-2.1 samples for 30 steps with classifier-free guidance. Model S fuses the [SMD](https://huggingface.co/zjwfufu/SMD-Hunyuan3D-2.1-Shape) distillation adapter into the weights at load time, so four steps with no guidance are enough.

| Shape model | Steps | Denoise | Decode | Total | Faces |
|---|---:|---:|---:|---:|---:|
| Hunyuan3D-2.1, stock, with CFG¹ | 30 | 336 s | 113 s | about 7.5 min | about 270k |
| **2.1 SMD**, octree 256 | **4** | **15.9 s** | **6.7 s** | **about 23 s** | 339k |
| 2.1 SMD, octree 384 | 4 | | | 45 s | 596k |
| 2.1 SMD, octree 512 | 4 | | | 72 s | 1.06M |
| Re-decode from the cached latent | none | skipped | | a few seconds | |

<sub>Apple M5, 24 GB, Release build. ¹ Measured on a Debug build, so read it as an upper bound.</sub>

Where the time went:

- **The attention layout now matches the reference.** Hunyuan concatenates Q, K and V before it splits heads. Splitting them the usual way gives the distilled model empty meshes, and Model S uses the reference layout.
- **Only two of eight experts run.** The mixture-of-experts layers route each token to its top two experts and skip the rest.
- **Image conditioning is computed once.** Cross-attention keys and values are cached for the whole run, not rebuilt every step.
- **The decoder looks at a third of the keys.** A FlashVDM-style top-k selection in fp16 cut decode time by 28% with the same face count.
- **Norms and GELU are fused kernels.** `MLXFast` layer and RMS norm plus a compiled GELU took about a quarter off each denoising step.
- **Finer detail costs no diffusion.** The last latent is kept, so going from octree 256 to 384 or 512 only re-runs the decoder.
- **Meshes come out clean.** Floating islands are removed, and Taubin smoothing keeps creases sharp.

## Painted in under three minutes

The paint model renders six views of the mesh, denoises them together, upscales them and bakes them into a UV texture.

| Paint pipeline, 512 px, 6 views | Steps | Time |
|---|---:|---:|
| fp32 | 15 | about 5 min |
| **fp16 with FasterCache, High preset** | **12** | **2 min 47 s**² |

<sub>² Includes a fresh xatlas unwrap of a 330k-face mesh. A cached unwrap is faster.</sub>

- **fp16 throughout, with fp32 where it counts.** The UNet, VAE, DINOv2 and RealESRGAN run in half precision, and GroupNorm and softmax stay in fp32 internally. That is about 1.85× faster and uses half the memory.
- **FasterCache.** In the second half of denoising the unconditional prediction is reused, which is what makes 12 steps enough.
- **Colours follow your photo.** Every generated view is matched to the reference photo's colour statistics, and no pixel is moved off the geometry.
- **A two-band bake.** Broad colour is averaged across views; fine detail comes from whichever view faces each surface most directly, with a soft falloff at grazing angles.
- **Hidden surfaces get their own views.** When more than 6% of the mesh is occluded, ±30° oblique views are added automatically.
- **Normal and ambient-occlusion maps are baked on the GPU.** Tangent-space normals and 64-ray AO run on Metal and show live in the viewport.
- **UVs from xatlas.** They have 4 px gutter padding and are cached on disk.

## Nothing leaves your Mac

The models, your photos and every intermediate file stay in `~/Library/Application Support/Modelr/`. There is no Python runtime, no server and no account.

- **Batch Generate** takes a folder of images through background removal, shape, paint and GLB export with no one watching.
- **Disk caches** keep fused weights and UV unwraps, so a second run starts in seconds.
- **The in-app model manager** downloads only the checkpoints you pick.
- **Export** writes GLB, OBJ, STL or PLY, with every PBR map embedded where the format allows.

## Build it

Any Apple Silicon Mac works, from M1 through M5, on macOS 14 or later. Older chips produce the same output, only more slowly. Memory is the real limit: every timing above was measured with 24 GB, and machines with less should start with the 8-bit shape model. Intel Macs are not supported, because MLX needs Apple Silicon.

To build, you need Xcode, [XcodeGen](https://github.com/yonaskolb/XcodeGen) and Xcode's Metal toolchain. Builds are ad-hoc signed, so you don't need an Apple developer account.

```sh
brew install xcodegen
xcodebuild -downloadComponent MetalToolchain
git clone https://github.com/sidharth-cs/model-s.git && cd model-s
```

```sh
make run        # Debug build, then launch
make test       # unit tests
make release    # Apple Silicon Release build in .derived/Build/Products/Release/
```

On first launch, open **Settings → Models** and download **2.1 SMD** for shape and **PBR** for paint.

## Built on Modelr2

Model S starts from [Modelr2](https://github.com/jfmiller52/Modelr2) by [jfmiller52](https://github.com/jfmiller52), which added the Hunyuan3D-2.1 shape slot, compiled denoise steps and model-selection fixes. Modelr2 is itself a fork of [Modelr](https://github.com/ZimengXiong/Modelr) by [Zimeng Xiong](https://github.com/ZimengXiong), the original macOS app. Modelr brought the reducer architecture and the MLX Swift shape and paint engines from [Hunyuan3D-Swift](https://github.com/ZimengXiong/Hunyuan3D-Swift).

Everything listed above that came after Modelr2 is new in Model S: the 2.1 SMD shape path, the fp16 and FasterCache paint, and the speed and bake work.

Model S also depends on [Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) by Tencent Hunyuan, [SMD-Hunyuan3D-2.1-Shape](https://huggingface.co/zjwfufu/SMD-Hunyuan3D-2.1-Shape) by zjwfufu, [MLX Swift](https://github.com/ml-explore/mlx-swift) by Apple, and [xatlas](https://github.com/jpcy/xatlas).

## License

The code is MIT licensed: copyright © 2026 Zimeng Xiong, and copyright © 2026 Sidharth CS for the Model S changes. See [LICENSE](LICENSE).

Model weights are not part of this repository. The app downloads them at runtime, and they are covered by the **Tencent Hunyuan 3D Community License**:

- That licence does not cover the EU, the UK or South Korea.
- A product with more than one million monthly active users needs a separate licence from Tencent.

## Star history

<a href="https://star-history.com/#sidharth-cs/model-s&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=sidharth-cs/model-s&type=Date&theme=dark" />
    <img alt="Star history chart for Model S" src="https://api.star-history.com/svg?repos=sidharth-cs/model-s&type=Date" />
  </picture>
</a>
