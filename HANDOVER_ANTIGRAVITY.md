# Model S — handover prompt for Antigravity

Paste everything below the line into Antigravity.

---

You are continuing work on **Model S**, a macOS Swift/MLX image-to-3D app (Hunyuan3D-2.1 shape + PBR paint).

## Ground rules (read first)
- Source lives at `/Users/sid/Developer/ModelS` (git worktree, branch `model-s-rebuild`, bare repo `~/.cache/modelr2-smd.git`).
- **Never run `rm -rf` on anything outside this repo**, never "clean up disk space", never touch `~/.codex`, `~/Developer`, `/private/tmp/claude-*`, or `~/Library/Application Support/Modelr` (user models + projects). A previous Antigravity cleanup deleted the entire source tree.
- **Commit after every working step** (`git add -A && git commit`). Do not push unless the user says so.
- Installed app: `~/Applications/Model S.app`. Models: `~/Library/Application Support/Modelr/models/{shape-21,shape-21-smd,paint-large}`.

## State (all committed, tests green: Hy3DMLX 12/12, app `make test` 125/125)
Last commit `c8f2dc3` adds, in `Packages/HunyuanPaintMLX`:
1. `ReferenceProjection.swift` — aligns the input photo to the rendered front silhouette (alpha-bbox fit, tries mirrored too, skips if luminance correlation < 0.25), colour-matches all generated albedo views to the photo (per-channel mean/std), feathered paste into the front view. Called in `PaintPipeline.paintPBR` before baking (`projectReference = true`).
2. `MeshRender.bakeMulti` — soft 65°→80° grazing ramp (was hard 75°), silhouette edge falloff, two-band blend (low freq = weighted mean, detail = best-facing view). New helpers `silhouette(...)`, `boxBlur(...)`.
3. CFG only on the first 60% of steps (`PaintPipeline.guidanceStepFraction = 0.6`).
4. Metallic-roughness views upscaled with bilinear ×4 instead of RealESRGAN.

**Verified on the loon mascot** (project `48B98ADC-4D26-40C2-AE09-B0A50A995B67`, `input.png` has alpha; SMD mesh 23 s, 339k faces):
- Front projection WORKS: front of the bake shows the actual photo (beanie, navy coat, buttons, face).
- CFG truncation (#3) BROKE side views (pure noise) -> disabled: `guidanceStepFraction = 1` (commit after `c8f2dc3`).
- Still bad: the generated side/back views are oversaturated (bright red hat band, rainbow noise, noisy background). This exists before projection/bake (see `*.views.png`), so it comes from diffusion.

## Next steps
0. **Fix oversaturated side/back views (highest priority).** Suspects, test one at a time on the loon with the harness below (`TEST_RUNNER_PAINT_TAG=<name>`), compare `views.png`:
   a. `PaintPipeline.perViewGuidance = false` (per-view guidance doubles CFG on sides to 6.0).
   b. Lower `guidance` (paintPBR default 3.0) to 2.0.
   c. Paint quantization: harness uses `quantBits: 8` (app default int8); try `quantBits: 0` (fp32 weights, needs ~16 GB).
   d. Seam between pasted front photo and generated sides: consider shrinking the feather or excluding grazing texels (front weight already 1 vs 0.1 sides).
   Keep whichever combination gives clean, photo-coloured sides; commit.
1. **Verify paint** with the opt-in harness (Release, real weights):
   ```bash
   S=/tmp/modelS-check; mkdir -p $S/paint
   P="$HOME/Library/Application Support/Modelr/projects/48B98ADC-4D26-40C2-AE09-B0A50A995B67"
   cd /Users/sid/Developer/ModelS/Packages/HunyuanPaintMLX
   TEST_RUNNER_RUN_LIVE_PAINT=1 TEST_RUNNER_PAINT_TAG=new TEST_RUNNER_PAINT_STEPS=15 TEST_RUNNER_PAINT_RES=512 \
   TEST_RUNNER_PAINT_MESH=/private/tmp/claude-501/s/268253040522/scratchpad/loon/smd_256.glb \
   TEST_RUNNER_PAINT_IMAGE="$P/input.png" TEST_RUNNER_PAINT_OUT=$S/paint \
   xcodebuild test -scheme HunyuanPaintMLX -configuration Release ENABLE_TESTABILITY=YES \
     -destination platform=macOS -derivedDataPath $S/dd -only-testing:HunyuanPaintMLXTests/PaintLiveCompare
   ```
   (If the mesh path is gone, regenerate it: `Packages/Hy3DMLX` test `ShapeBenchmark` with `TEST_RUNNER_RUN_LIVE_SMD_DIAG=1 TEST_RUNNER_SMD_DIAG_MODES=smd TEST_RUNNER_SMD_DIAG_OUT_DIR=<dir> TEST_RUNNER_SMD_DIAG_IMAGE="$P/input.png"`.)
   Inspect `$S/paint/paint_512_new.views.png` and `.rendercheck.png`: front must match the photo, no seams/ghosting at the silhouette, sides colour-consistent. Compare against a run with `PaintPipeline.guidanceStepFraction = 1` and `projectReference = false` to confirm each change helps; revert any that hurt and commit.
2. **fp16 paint bisect** (1.3–2× speed). `paintComputeDType` in `Pipeline.swift` is `.float32`; `.float16`/`.bfloat16` produce garbage (neon, noisy, sideways bands). GroupNorm is already fp32-internal. Make dtype per component (VAE, DINO, dual reference UNet pass, main UNet, RealESRGAN) and bisect which one must stay fp32; also try `MLX_ENABLE_TF32=0` and upcasting attention softmax / residual adds. Keep the rest in fp16 if the views match the fp32 run.
3. `make test` (expect 125/125), then Release build + install:
   ```bash
   cd /Users/sid/Developer/ModelS
   xcodebuild -project Modelr.xcodeproj -scheme Modelr -derivedDataPath .derived -configuration Release ARCHS=arm64 CODE_SIGN_IDENTITY=- CODE_SIGN_STYLE=Manual DEVELOPMENT_TEAM= build
   osascript -e 'quit app "Model S"'; ditto ".derived/Build/Products/Release/Model S.app" "/Users/sid/Applications/Model S.app.new" && rm -rf "/Users/sid/Applications/Model S.app" && mv "/Users/sid/Applications/Model S.app.new" "/Users/sid/Applications/Model S.app" && open "/Users/sid/Applications/Model S.app"
   ```
   (Release must be ad-hoc signed; there is no "Mac Development" certificate.)

## Known facts
- Paint must stay fp32 until step 2 succeeds. NAX (M5 neural accelerators) already active in vendored MLX 0.31.1.
- SMD shape: ~26–35 s per asset in Release. Research report with more ideas: `/Users/sid/Desktop/video maker/reports/On device 3D speed and fidelity.md`.

## Also pending (user request)
Prepare for GitHub publishing (do NOT push without the user's OK): keep `LICENSE` (MIT, Zimeng Xiong) and add the user's copyright line; README credits (Modelr by Zimeng Xiong, Modelr2 fork by jfmiller52, Hunyuan3D-Swift) + list of Model S changes + note that weights are under the Tencent Hunyuan Community License (no EU/UK/South Korea; >1M MAU needs licence); remove hard-coded `/Users/sid/...` paths (TrellisEngine, opt-in tests) and this handover file; optionally change bundle id from `com.zimeng.Modelr2` while keeping the `Application Support/Modelr` folder.
