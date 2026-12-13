import Foundation
import MLX
import MLXNN
import MLXRandom

/// Lets `compile` see a Sendable value while the UNet weights stay off its capture list.
final class PaintStep: @unchecked Sendable {
    let call: (MLXArray, MLXArray) -> MLXArray
    init(_ call: @escaping (MLXArray, MLXArray) -> MLXArray) { self.call = call }
}

/// Per-component compute dtypes for the paint pipeline. Verified pixel-identical to fp32 on 2.1 PBR
/// with unquantized weights (`quantBits = 0`) at ~1.85× the speed and half the memory.
public struct PaintDTypes: Sendable, Equatable {
    public var vae: DType
    public var dino: DType
    public var dual: DType
    public var unet: DType
    public var sr: DType
    public init(vae: DType = .float16, dino: DType = .float16, dual: DType = .float16,
                unet: DType = .float16, sr: DType = .float16) {
        self.vae = vae; self.dino = dino; self.dual = dual; self.unet = unet; self.sr = sr
    }
    public static func all(_ dt: DType) -> PaintDTypes {
        PaintDTypes(vae: dt, dino: dt, dual: dt, unet: dt, sr: dt)
    }
}

/// Default paint math dtype (fp16 across UNet/VAE/DINO/RealESRGAN with fp32-internal norms/softmax).
public let paintComputeDType: DType = .float16

/// Weight loading from the original torch safetensors (NCHW conv → NHWC transpose + substring renames).
public enum Weights {
    public static func loadTorch(_ path: String, dtype: DType = paintComputeDType,
                                 renames: [(String, String)] = []) throws -> [String: MLXArray] {
        let sd = try loadArrays(url: URL(fileURLWithPath: path))
        var out = [String: MLXArray]()
        for (k0, v0) in sd {
            var k = k0
            for (a, b) in renames { k = k.replacingOccurrences(of: a, with: b) }
            let t = v0.ndim == 4 ? v0.transposed(0, 2, 3, 1) : v0
            out[k] = t.dtype == dtype ? t : t.asType(dtype)
        }
        return out
    }
    /// Pack eligible 2-D linears. Norms, embeddings, and convolutions are left alone.
    public static func quantizeLinears(_ d: [String: MLXArray], bits: Int,
                                       group: Int = PaintQuant.groupSize) -> [String: MLXArray] {
        var out = d
        for (k, v) in d where v.ndim == 2 && PaintQuant.shouldQuantizeLinear(
            key: k, rank: v.ndim, inputDimension: v.dim(1), group: group) {
            let (wq, scales, biases) = quantized(v, groupSize: group, bits: bits)
            out[k] = wq
            out["\(k).scales"] = scales
            if let biases { out["\(k).biases"] = biases }
        }
        return out
    }

    /// Load a torch safetensors bundle. At 4 or 8 bits, reuse a packed sibling
    /// written by an earlier run; otherwise quantize linears and write that sibling.
    public static func loadForPaint(_ path: String, bits: Int, dtype: DType = paintComputeDType,
                                    renames: [(String, String)] = []) throws -> [String: MLXArray] {
        if bits == 4 || bits == 8 {
            let qpath = PaintQuant.quantizedSibling(fp16Path: path, bits: bits)
            if FileManager.default.fileExists(atPath: qpath) {
                let cached = try loadArrays(url: URL(fileURLWithPath: qpath))
                // Upgrade any pre-BF16 cached float32 tensors on the fly while preserving uint32 packed weights.
                return cached.mapValues { v in
                    v.dtype.isFloatingPoint && v.dtype != dtype ? v.asType(dtype) : v
                }
            }
        }
        var out = try loadTorch(path, dtype: dtype, renames: renames)
        guard bits == 4 || bits == 8 else { return out }
        out = quantizeLinears(out, bits: bits)
        eval(Array(out.values))
        MLX.Memory.clearCache()
        let qURL = URL(fileURLWithPath: PaintQuant.quantizedSibling(fp16Path: path, bits: bits))
        try? save(arrays: out, url: qURL)
        return out
    }

    public static func splitPBR(_ all: [String: MLXArray], quantBits: Int = 0,
                                mainDType: DType? = nil, dualDType: DType? = nil) -> (W, W) {
        var main = [String: MLXArray](), dual = [String: MLXArray]()
        for (k, v) in all {
            if k.hasPrefix("unet_dual.") {
                let tv = (dualDType != nil && v.dtype.isFloatingPoint && v.dtype != dualDType!) ? v.asType(dualDType!) : v
                dual[String(k.dropFirst(10))] = tv
            } else if k.hasPrefix("unet.") {
                let tv = (mainDType != nil && v.dtype.isFloatingPoint && v.dtype != mainDType!) ? v.asType(mainDType!) : v
                main[String(k.dropFirst(5))] = tv
            }
        }
        return (W(main, quantBits: quantBits), W(dual, quantBits: quantBits))
    }
}

/// Result geometry + baked texture from a paint run. Format-agnostic — the caller
/// serializes to whatever mesh format it uses (Modelr writes a `.tmesh` + PNG).
public struct PaintResult {
    public let vertices: [Float]   // flat xyz, unwrapped geometry
    public let faces: [UInt32]     // flat triangle indices
    public let uvs: [Float]        // flat uv, viewer convention (v-flipped to top-left)
    public let albedoPNG: Data     // baked base-color texture as PNG bytes
}

/// PBR paint result: same geometry contract as `PaintResult`, plus the second baked map.
/// `metallicRoughnessPNG` uses the glTF channel packing the model produces: G = roughness,
/// B = metallic (R unused). Feed both PNGs to `writeGLB` or the app's own serializer.
public struct PBRPaintResult {
    public let vertices: [Float]            // flat xyz, unwrapped geometry
    public let faces: [UInt32]              // flat triangle indices
    public let uvs: [Float]                 // flat uv, viewer convention (v-flipped to top-left)
    public let albedoPNG: Data              // baked base-color texture as PNG bytes
    public let metallicRoughnessPNG: Data   // baked MR texture as PNG bytes (G=roughness, B=metallic)
}

/// Paint pipeline in Swift: mesh + image → textured geometry. Port of run_paint*.py.
/// A class so loaded model weights stay resident across runs.
public final class PaintPipeline {
    let weightsRoot: String
    public var res: Int, steps: Int, tex: Int    // per-run knobs; do not affect which weights load
    // Audit fix (b): CFG guidance is per-model (RGB/2.0 uses 2.0, PBR/2.1 uses 3.0 — matches
    // scripts/run_paint.py and scripts/run_paint_pbr.py). It was previously hardcoded to 3.0 for
    // both paths; it is now a per-method parameter with the correct default per model.
    let sf: Float = 0.18215
    let superRes: Bool
    /// 0 keeps fp weights. 4 or 8 packs UNet and DINOv2 linears (VAE stays fp).
    let quantBits: Int
    /// Optional 8-view oblique rig (±30° elevation) for better coverage on undersides & slopes.
    public var obliqueViews: Bool = false
    private let cardinalElevs: [Float] = [0, 0, 0, 0, 90, -90]
    private let cardinalAzims: [Float] = [0, 90, 180, 270, 0, 180]
    private let cardinalVW: [Float] = [1, 0.1, 0.5, 0.1, 0.05, 0.05]
    private let obliqueElevs: [Float] = [0, 0, 0, 0, 30, -30, 90, -90]
    private let obliqueAzims: [Float] = [0, 90, 180, 270, 45, 225, 0, 180]
    private let obliqueVW: [Float] = [1, 0.2, 0.5, 0.2, 0.35, 0.35, 0.08, 0.08]
    var elevs: [Float] { obliqueViews ? obliqueElevs : cardinalElevs }
    var azims: [Float] { obliqueViews ? obliqueAzims : cardinalAzims }
    var vw: [Float] { obliqueViews ? obliqueVW : cardinalVW }
    var bakeExp: Float { obliqueViews ? 8.0 : 6.0 }

    // Resident RGB (2.0) models, loaded once on first paintRGB.
    private var rgb: (vae: PaintVAE, wrap: Paint20Wrapper, sr: RealESRGAN?, gen: MLXArray)?
    // Resident PBR (2.1) models, loaded once on first paintPBR.
    private var pbr: (vae: PaintVAE, wrap: PBRWrapper, dino: Dinov2, sr: RealESRGAN?)?

    public init(weightsRoot: String, res: Int = 512, steps: Int = 15, tex: Int = 4096,
                superRes: Bool = true, quantBits: Int = 0) {
        self.weightsRoot = weightsRoot; self.res = res; self.steps = steps; self.tex = tex
        self.superRes = superRes
        self.quantBits = (quantBits == 4 || quantBits == 8) ? quantBits : 0
        // Same cap as shape: keep the Metal buffer cache from holding every denoise step.
        MLX.Memory.cacheLimit = 256 * 1024 * 1024
    }

    private func loadRGB() throws -> (vae: PaintVAE, wrap: Paint20Wrapper, sr: RealESRGAN?, gen: MLXArray) {
        if let r = rgb { return r }
        let vae = PaintVAE(W(try Weights.loadTorch("\(weightsRoot)/hunyuan3d-paint-v2-0/vae/diffusion_pytorch_model.safetensors",
                                               renames: [(".to_out.0.", ".to_out.")])))
        let (mainW, dualW) = Weights.splitPBR(try Weights.loadForPaint("\(weightsRoot)/hunyuan3d-paint-v2-0/unet/diffusion_pytorch_model.safetensors",
                                                                bits: quantBits,
                                                                renames: [("transformer_blocks.0.transformer.", "transformer_blocks.0.")]),
                                              quantBits: quantBits)
        let wrap = Paint20Wrapper(main: mainW, dual: dualW)
        // Super-res weights are a converted (non-HF) file; if absent, paint still works
        // without the x4 upscale rather than crashing.
        var sr: RealESRGAN? = nil
        if superRes,
           let arrs = try? loadArrays(url: URL(fileURLWithPath: "\(weightsRoot)/realesrgan/rrdbnet_mlx.safetensors")) {
            sr = RealESRGAN(W(arrs.mapValues { $0.asType(paintComputeDType) }))
        }
        let r = (vae, wrap, sr, mainW.a("learned_text_clip_gen"))
        rgb = r
        return r
    }

    private func loadPBR() throws -> (vae: PaintVAE, wrap: PBRWrapper, dino: Dinov2, sr: RealESRGAN?) {
        if let r = pbr { return r }
        let dt = Self.pbrDTypes
        let vae = PaintVAE(W(try Weights.loadTorch("\(weightsRoot)/hunyuan3d-paint-v2-0/vae/diffusion_pytorch_model.safetensors",
                                               dtype: dt.vae,
                                               renames: [(".to_out.0.", ".to_out.")])))
        let rawUnet = try Weights.loadForPaint("\(weightsRoot)/hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.safetensors",
                                               bits: quantBits, dtype: dt.unet)
        let (mainW, dualW) = Weights.splitPBR(rawUnet, quantBits: quantBits,
                                              mainDType: dt.unet, dualDType: dt.dual)
        let wrap = PBRWrapper(main: mainW, dual: dualW, nPbr: 2)
        let dino = Dinov2(W(try Weights.loadForPaint("\(weightsRoot)/dinov2-giant/model.safetensors",
                                                     bits: quantBits, dtype: dt.dino), quantBits: quantBits))
        // Same graceful degrade as loadRGB: absent super-res weights skip the x4 upscale.
        var sr: RealESRGAN? = nil
        if superRes,
           let arrs = try? loadArrays(url: URL(fileURLWithPath: "\(weightsRoot)/realesrgan/rrdbnet_mlx.safetensors")) {
            sr = RealESRGAN(W(arrs.mapValues { $0.asType(dt.sr) }))
        }
        let r = (vae, wrap, dino, sr)
        pbr = r
        return r
    }

    /// CLI-shaped PBR paint: file paths in, GLB out. Thin shell over `paintPBR` — the pipeline
    /// core is shared with the app entry point; this only loads the mesh, writes the debug
    /// texture PNGs next to the output, and serializes the GLB.
    public func run(meshPath: String, imagePath: String, outGLB: String,
                    guidance: Float = 3.0) throws {
        let t0 = Date()
        func log(_ s: String) { print("[pipeline] \(s)  (\(Int(-t0.timeIntervalSinceNow))s)") }
        let mesh = loadMesh(meshPath)
        guard let r = try paintPBR(mesh: mesh, imagePath: imagePath, guidance: guidance,
                                   debugPathPrefix: outGLB,
                                   onProgress: { s, _ in log(s) }) else { return }
        // debug: the baked textures next to the GLB (same bytes that get embedded)
        try r.albedoPNG.write(to: URL(fileURLWithPath: "\(outGLB).albedo.png"))
        try r.metallicRoughnessPNG.write(to: URL(fileURLWithPath: "\(outGLB).mr.png"))
        try writeGLB(path: outGLB, vertices: r.vertices, faces: r.faces, uvs: r.uvs,
                     baseColorPNG: r.albedoPNG, metallicRoughnessPNG: r.metallicRoughnessPNG)
        log("DONE → \(outGLB)")
    }

    /// 2.0 RGB paint: geometry + reference image → unwrapped geometry + baked base-color texture.
    /// Polls `isCancelled` (returns nil if it fires); streams decoded view grids via `onViews`.
    public func paintRGB(mesh: LoadedMesh, imagePath: String, guidance: Float = 2.0,
                         seed: UInt64 = 0,
                         onProgress: ((String, Float) -> Void)? = nil,
                         isCancelled: () -> Bool = { false },
                         onViews: ((Data) -> Void)? = nil) throws -> PaintResult? {
        onProgress?("Loading paint model", 0.02)
        let (vae, wrap, srModel, gen) = try loadRGB()
        if isCancelled() { return nil }

        onProgress?("Unwrapping UVs", 0.05)
        guard let uw = xatlasUnwrapCached(vertices: mesh.vertices, vertexCount: mesh.vertexCount,
                                          faces: mesh.faces, faceCount: mesh.faceCount) else { return nil }
        var V = [Float](repeating: 0, count: uw.vertexCount * 3)
        for i in 0..<uw.vertexCount { let o = Int(uw.vmapping[i]) * 3; V[i*3] = mesh.vertices[o]; V[i*3+1] = mesh.vertices[o+1]; V[i*3+2] = mesh.vertices[o+2] }
        let R = MeshRender(); R.loadMesh(V, uw.indices); R.setUV(uw.uvs, flipV: true)
        if isCancelled() { return nil }

        onProgress?("Rendering control maps", 0.1)
        let rgbElevs = cardinalElevs, rgbAzims = cardinalAzims, rgbVW = cardinalVW
        let ctrl = zip(rgbElevs, rgbAzims).map { R.renderControl($0.0, $0.1, res) }
        let normals = ctrl.map { $0.0 }, positions = ctrl.map { $0.1 }
        func enc(_ imgs: [MLXArray]) -> MLXArray { vae.encodeMean((stacked(imgs) * 2 - 1).asType(paintComputeDType)) * sf }
        let normalLat = enc(normals).expandedDimensions(axis: 0)
        let positionLat = enc(positions).expandedDimensions(axis: 0)
        let refLat = enc([prepRGB(imagePath, res)]).expandedDimensions(axis: 0)   // [1,1,h,w,4]
        let N = rgbElevs.count, h = res / 8
        if isCancelled() { return nil }

        let (sig, ts) = uniPCSchedule(steps)
        let sched = UniPCScheduler(sigmas: sig, timesteps: ts)
        MLXRandom.seed(seed)
        var latents = MLXRandom.normal([1, N, h, h, 4])
        let ced = wrap.prepare(refLat: refLat)
        let neg = zeros(gen.shape, dtype: gen.dtype)
        let camGen = (0..<N).map { Int32($0) }
        let condStep = PaintStep { sample, tArr in
            wrap.predict(sample.asType(paintComputeDType), tArr, text: gen, normalLat: normalLat, positionLat: positionLat,
                         camGen: camGen, ced: ced, mvaScale: 1, refScale: 1).asType(.float32)
        }
        let uncondStep = PaintStep { sample, tArr in
            wrap.predict(sample.asType(paintComputeDType), tArr, text: neg, normalLat: normalLat, positionLat: positionLat,
                         camGen: camGen, ced: nil, mvaScale: 1, refScale: 0).asType(.float32)
        }
        let predictCond = compile { (sample: MLXArray, tArr: MLXArray) -> MLXArray in
            condStep.call(sample, tArr)
        }
        let predictUncond = compile { (sample: MLXArray, tArr: MLXArray) -> MLXArray in
            uncondStep.call(sample, tArr)
        }
        for (i, t) in ts.enumerated() {
            if isCancelled() { return nil }
            let tArr = MLXArray(Array(repeating: Float(t), count: N))
            let vc = predictCond(latents, tArr)
            let vu = predictUncond(latents, tArr)
            latents = sched.step(vu + guidance * (vc - vu), t, latents); eval(latents)
            onProgress?("Painting (\(i+1)/\(steps))", 0.15 + 0.6 * Float(i + 1) / Float(steps))
            if let onViews, i % 3 == 2 || i == steps - 1 {
                let prev = clip((vae.decode((latents[0] / sf).asType(paintComputeDType)).asType(.float32) + 1) / 2, min: 0, max: 1)   // [N,H,W,3]
                let grid = concatenated((0..<N).map { prev[$0] }, axis: 1)
                if let d = pngData(grid) { onViews(d) }
            }
            MLX.Memory.clearCache()                    // release per-step UNet/decode buffers
        }
        if isCancelled() { return nil }

        onProgress?("Decoding views", 0.8)
        let dd = clip((vae.decode((latents[0] / sf).asType(paintComputeDType)).asType(.float32) + 1) / 2, min: 0, max: 1)       // [N,H,W,3]
        var views = (0..<N).map { dd[$0] }
        if let sr = srModel {
            onProgress?("Super-resolving", 0.88)
            views = views.map { clip(sr($0.asType(paintComputeDType).expandedDimensions(axis: 0))[0].asType(.float32), min: 0, max: 1) }; eval(views[0])
        }
        if isCancelled() { return nil }

        onProgress?("Baking texture", 0.93)
        let (texs, covered) = R.bakeMulti([views], rgbElevs, rgbAzims, textureSize: tex, exp: 6.0, weights: rgbVW)
        let texC = MeshRender.inpaint(texs[0], covered); eval(texC)
        guard let albedoPNG = pngData(texC) else { return nil }
        var uvOut = uw.uvs
        for i in 0..<(uvOut.count / 2) { uvOut[i*2+1] = 1 - uvOut[i*2+1] }          // v-flip → viewer top-left
        onProgress?("Done", 1.0)
        return PaintResult(vertices: V, faces: uw.indices, uvs: uvOut, albedoPNG: albedoPNG)
    }

    /// 2.1 PBR paint: geometry + reference image → unwrapped geometry + baked albedo and
    /// metallic-roughness textures. Same contract as `paintRGB`: polls `isCancelled` (returns
    /// nil if it fires), streams decoded albedo view grids via `onViews`, reports stages via
    /// `onProgress`. Debug artifacts are written only when `debugPathPrefix` is set (the CLI
    /// passes the output GLB path): `<prefix>.views.png` and `<prefix>.rendercheck.png`.
    public func paintPBR(mesh: LoadedMesh, imagePath: String, guidance: Float = 3.0,
                         seed: UInt64 = 0,
                         debugPathPrefix: String? = nil,
                         onProgress: ((String, Float) -> Void)? = nil,
                         isCancelled: () -> Bool = { false },
                         onViews: ((Data) -> Void)? = nil) throws -> PBRPaintResult? {
        let tStart = Date()
        func mark(_ s: String) { print(String(format: "[paint] %6.1fs %@", Date().timeIntervalSince(tStart), s)); fflush(stdout) }
        onProgress?("Loading paint model", 0.02)
        let (vae, wrap, dino, srModel) = try loadPBR()
        mark("models loaded")
        if isCancelled() { return nil }

        onProgress?("Unwrapping UVs", 0.05)
        guard let uw = xatlasUnwrapCached(vertices: mesh.vertices, vertexCount: mesh.vertexCount,
                                          faces: mesh.faces, faceCount: mesh.faceCount) else { return nil }
        var V = [Float](repeating: 0, count: uw.vertexCount * 3)               // original geometry gathered by vmapping
        for i in 0..<uw.vertexCount { let o = Int(uw.vmapping[i]) * 3; V[i*3] = mesh.vertices[o]; V[i*3+1] = mesh.vertices[o+1]; V[i*3+2] = mesh.vertices[o+2] }
        let R = MeshRender(); R.loadMesh(V, uw.indices); R.setUV(uw.uvs, flipV: true)
        if isCancelled() { return nil }

        mark("uv unwrapped")
        onProgress?("Rendering control maps", 0.1)
        let dt = Self.pbrDTypes
        // Auto-upgrade to the 8-view oblique rig if >6% of valid UV surface is occluded from the 6 cardinal views.
        let useOblique = obliqueViews || (autoObliqueViews && R.uncoveredFraction(cardinalElevs, cardinalAzims) > Self.autoObliqueThreshold)
        let runElevs = useOblique ? obliqueElevs : cardinalElevs
        let runAzims = useOblique ? obliqueAzims : cardinalAzims
        let runVW = useOblique ? obliqueVW : cardinalVW
        let runBakeExp: Float = useOblique ? 8.0 : 6.0
        let ctrl = zip(runElevs, runAzims).map { R.renderControl($0.0, $0.1, res) }
        let normals = ctrl.map { $0.0 }, positions = ctrl.map { $0.1 }
        func enc(_ imgs: [MLXArray]) -> MLXArray { vae.encodeMean((stacked(imgs) * 2 - 1).asType(dt.vae)) * sf }
        let normalLat = enc(normals).expandedDimensions(axis: 0).asType(dt.unet)               // [1,N,h,w,4]
        let positionLat = enc(positions).expandedDimensions(axis: 0).asType(dt.unet)
        let refLat = enc([prepRGB(imagePath, res)]).expandedDimensions(axis: 0).asType(dt.dual) // [1,1,h,w,4]
        let di = imagenetNorm(prepRGB(imagePath, 518)).expandedDimensions(axis: 0).asType(dt.dino)
        let dinoHS = dino(di).asType(dt.unet)                                                   // [1,1370,1536]
        let posmap = stacked(positions).expandedDimensions(axis: 0)            // [1,N,res,res,3]
        let N = runElevs.count, h = res / 8
        eval(normalLat, positionLat, refLat, dinoHS)
        mark("conditioning ready, \(N) views")
        if isCancelled() { return nil }

        let (sig, ts) = uniPCSchedule(steps)
        let sched = UniPCScheduler(sigmas: sig, timesteps: ts)
        MLXRandom.seed(seed)
        var latents = MLXRandom.normal([1, 2, N, h, h, 4])                     // dim 1: [albedo, mr]
        let (cedRaw, dinoTok, rope) = wrap.prepare(refLat: refLat, dinoHidden: dinoHS, posmap: posmap, H: h, nGen: N)
        let ced = dt.dual == dt.unet ? cedRaw : cedRaw.mapValues { $0.asType(dt.unet) }
        let dinoZero = zeros(dinoTok.shape, dtype: dinoTok.dtype)
        let nb = 1 * 2 * N
        // Reference hunyuanpaintpbr CFG scales guidance per view by azimuth (front 1, sides/back 2).
        let viewScale = MLXArray(runAzims.map { Self.perViewGuidance ? Self.camGuidanceScale($0) : 1 })
            .reshaped([1, 1, N, 1, 1, 1])
        let condStep = PaintStep { sample, tArr in
            wrap.predict(sample.asType(dt.unet), tArr, normalLat: normalLat, positionLat: positionLat,
                         ced: ced, dino: dinoTok, rope: rope, mvaScale: 1, refScale: 1).asType(.float32)
        }
        let uncondStep = PaintStep { sample, tArr in
            wrap.predict(sample.asType(dt.unet), tArr, normalLat: normalLat, positionLat: positionLat,
                         ced: nil, dino: dinoZero, rope: rope, mvaScale: 1, refScale: 0).asType(.float32)
        }
        let predictCond = compile { (sample: MLXArray, tArr: MLXArray) -> MLXArray in
            condStep.call(sample, tArr)
        }
        let predictUncond = compile { (sample: MLXArray, tArr: MLXArray) -> MLXArray in
            uncondStep.call(sample, tArr)
        }
        var cachedVu: MLXArray? = nil
        for (i, t) in ts.enumerated() {
            if isCancelled() { return nil }
            let tArr = MLXArray(Array(repeating: Float(t), count: nb))
            let vc = predictCond(latents, tArr)
            // FasterCache-style uncond reuse: in the second half of denoising, alternate fresh and
            // cached `vu` so CFG stays active on every view while skipping ~25% of uncond passes.
            if Float(i) < Self.guidanceStepFraction * Float(ts.count) {
                let reuse = Self.fasterCacheReuse && i >= ts.count / 2 && (i % 2 == 1)
                let vu: MLXArray
                if reuse, let prev = cachedVu {
                    vu = prev
                } else {
                    vu = predictUncond(latents, tArr)
                    cachedVu = vu
                }
                latents = sched.step(vu + guidance * viewScale * (vc - vu), t, latents)
            } else {
                latents = sched.step(vc, t, latents)
            }
            eval(latents)
            mark("step \(i+1)/\(steps)")
            onProgress?("Painting (\(i+1)/\(steps))", 0.15 + 0.6 * Float(i + 1) / Float(steps))
            // Live preview costs a full 8-view VAE decode (~7 s): every 4th step only, and the
            // final frame reuses the real decode below instead of decoding twice.
            if let onViews, i % 4 == 3, i < steps - 1 {
                let prev = clip((vae.decode((latents[0, 0] / sf).asType(dt.vae)).asType(.float32) + 1) / 2, min: 0, max: 1)   // albedo [N,H,W,3]
                let grid = concatenated((0..<N).map { prev[$0] }, axis: 1)
                if let d = pngData(grid) { onViews(d) }
                mark("preview decoded")
            }
            MLX.Memory.clearCache()                    // release per-step UNet/decode buffers
        }
        if isCancelled() { return nil }

        onProgress?("Decoding views", 0.8)
        func decode(_ lat: MLXArray) -> [MLXArray] {
            let d = clip((vae.decode((lat / sf).asType(dt.vae)).asType(.float32) + 1) / 2, min: 0, max: 1)        // [N,H,W,3]
            return (0..<N).map { d[$0] }
        }
        var alb = decode(latents[0, 0]), mr = decode(latents[0, 1])
        eval(alb + mr); mark("vae decoded")
        if let onViews, let d = pngData(concatenated(alb, axis: 1)) { onViews(d) }
        if let p = debugPathPrefix { saveRGB(concatenated(alb, axis: 1), "\(p).views.png") }  // debug: albedo views grid
        if let sr = srModel {
            onProgress?("Super-resolving", 0.88)
            func up(_ v: MLXArray) -> MLXArray { clip(sr(v.asType(dt.sr).expandedDimensions(axis: 0))[0].asType(.float32), min: 0, max: 1) }
            // Metallic-roughness is low-frequency: plain bilinear x4 instead of the GAN.
            let linear4 = Upsample(scaleFactor: 4.0, mode: .linear(alignCorners: false))
            alb = alb.map(up); mr = mr.map { linear4($0.expandedDimensions(axis: 0))[0] }
            eval(alb[0])
            eval(alb + mr); mark("super-res")
        }
        if isCancelled() { return nil }

        if (matchReferenceColor || projectReference),
           let front = runElevs.indices.first(where: { runElevs[$0] == 0 && runAzims[$0] == 0 }) {
            onProgress?("Matching reference", 0.92)
            let H = alb[front].dim(0)
            alb = ReferenceProjection.apply(views: alb, front: front, silhouette: R.silhouette(0, 0, H),
                                            imagePath: imagePath, pasteFront: projectReference)
            eval(alb)
        }

        mark("views decoded, super-res, colour match")
        onProgress?("Baking textures", 0.93)
        let (texs, covered) = R.bakeMulti([alb, mr], runElevs, runAzims, textureSize: tex, exp: runBakeExp, weights: runVW)
        let texA = MeshRender.inpaint(texs[0], covered), texM = MeshRender.inpaint(texs[1], covered)
        eval(texA, texM)
        if let p = debugPathPrefix {
            // debug: render the texture back onto the mesh (bypasses GLB) at 3 angles
            let dbg = [R.renderTextured(0, 20, 420, texA), R.renderTextured(0, 140, 420, texA), R.renderTextured(0, 260, 420, texA)]
            saveRGB(concatenated(dbg, axis: 1), "\(p).rendercheck.png")
        }
        guard let albedoPNG = pngData(texA), let mrPNG = pngData(texM) else { return nil }
        mark("baked + PNG encoded")
        var uvOut = uw.uvs
        for i in 0..<(uvOut.count / 2) { uvOut[i*2+1] = 1 - uvOut[i*2+1] }          // v-flip → viewer top-left
        onProgress?("Done", 1.0)
        return PBRPaintResult(vertices: V, faces: uw.indices, uvs: uvOut,
                              albedoPNG: albedoPNG, metallicRoughnessPNG: mrPNG)
    }

    /// Per-component dtypes for PBR paint.
    nonisolated(unsafe) public static var pbrDTypes = PaintDTypes()
    /// Per-view azimuth CFG multiplier (doubles side/back CFG to 6.0 and oversaturates them; keep off).
    nonisolated(unsafe) public static var perViewGuidance = false
    /// Fraction of denoise steps that run classifier-free guidance (1 = every step).
    nonisolated(unsafe) public static var guidanceStepFraction: Float = 1  // 0.6 left side views as pure noise
    /// FasterCache-style uncond reuse on alternating steps in the second half of denoising (~15% faster).
    nonisolated(unsafe) public static var fasterCacheReuse = true
    /// Automatically add ±30° oblique views when >6% of UV surface is occluded from the 6 cardinal views.
    public var autoObliqueViews = true
    nonisolated(unsafe) public static var autoObliqueThreshold: Float = 0.06
    /// Colour-match generated views (per-channel mean/std) to the input photo without shifting pixels.
    public var matchReferenceColor = true
    /// Paste the aligned input photo onto the front view before baking (off by default: perspective
    /// 2D photos drift off orthographic 3D sculpted features like eyes/beaks/buttons).
    public var projectReference = false

    /// `cam_mapping` from hy3dpaint/hunyuanpaintpbr/pipeline.py.
    static func camGuidanceScale(_ azim: Float) -> Float {
        if azim >= 0 && azim < 90 { return azim / 90 + 1 }
        if azim >= 90 && azim < 330 { return 2 }
        return -azim / 90 + 5
    }
}
