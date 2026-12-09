import Foundation
import CoreGraphics
import CryptoKit
import MLX

/// High-level, app-facing entry point: load a 2mini checkpoint once, then turn a photo into a mesh
/// entirely on-device (MLX) — no Python, no fixtures, no network. Suitable for the iOS sandbox.
public final class ShapeGenerator {
    public let dit: DiT?
    public let plain: DiTPlain?
    public let vae: VAE
    public let dino: DINOv2
    public let numLatents: Int
    public let isSMD: Bool
    /// Last denoised shape latent, keyed by (image pixels + steps + guidance + seed + mode).
    /// Re-decoding the same shape at a finer octree (e.g. 256 → 384/512) skips DiT denoising.
    private var cachedLatent: (key: String, latent: MLXArray)?
    var guidanceEmbed: Bool { plain == nil && (dit?.guidanceEmbed ?? false) }

    /// Load a bundled 2mini checkpoint (single `.safetensors`) and build DiT + VAE + DINOv2.
    /// Weights stay in their on-disk dtype (fp16) — upcasting to fp32 would double resident memory
    /// (~3.6 GB -> ~7.6 GB) and OOM every iOS device. fp16 is also the reference activation dtype.
    /// `quantize`: 0 = fp16, or 4 / 8 for weights-only quantization of the bulk DiT + DINO linears
    /// (group size 64; VAE, norms, embedders + the projection/skip linears stay fp16). 4-bit cuts
    /// resident weights ~2.5× (≈3.6 GB -> ≈1.4 GB).
    public init(weightsURL: URL, adapterURL: URL? = nil, dtype: DType = .float16, quantize: Int = 0,
                numLatents: Int = 512, cacheLimitMB: Int = 256) throws {
        MLX.Memory.cacheLimit = cacheLimitMB * 1024 * 1024    // keep the buffer cache off the jetsam limit
        let cfg = Self.readConfig(weightsURL)                 // per-model DiT shape (mini / 2.0 / turbo / 2.1)
        let bits = (quantize == 4 || quantize == 8) ? quantize : 4, group = 64
        let cacheURL = Self.packedCacheURL(weightsURL: weightsURL, adapterURL: adapterURL, quantize: quantize)
        var dw: [String: MLXArray] = [:], vw: [String: MLXArray] = [:], nw: [String: MLXArray] = [:]

        if let cacheURL, Self.isCacheFresh(cacheURL, weightsURL: weightsURL, adapterURL: adapterURL),
           let cached = try? loadArrays(url: cacheURL), !cached.isEmpty {
            for (k, v) in cached {
                if k.hasPrefix("model.") { dw[String(k.dropFirst(6))] = v }
                else if k.hasPrefix("dino.") { nw[String(k.dropFirst(5))] = v }
            }
            let vaeWeights = try Self.loadVAEOnly(weightsURL)
            for (k, v) in vaeWeights {
                let w = v.dtype == dtype ? v : v.asType(dtype)
                if k.hasPrefix("vae.") { vw[String(k.dropFirst(4))] = w }
            }
        }

        if dw.isEmpty || vw.isEmpty || nw.isEmpty {
            dw.removeAll(); vw.removeAll(); nw.removeAll()
            let weights = try Self.loadCheckpoint(weightsURL)
            let condPrefix = "conditioner.main_image_encoder.model."
            for (k, v) in weights {
                let w = v.dtype == dtype ? v : v.asType(dtype)
                if k.hasPrefix("model.") { dw[String(k.dropFirst(6))] = w }
                else if k.hasPrefix("vae.") { vw[String(k.dropFirst(4))] = w }
                else if k.hasPrefix(condPrefix) { nw[String(k.dropFirst(condPrefix.count))] = w }
            }
            if let adapterURL {
                dw = try SMDShapeAdapter.fuse(weights: dw, adapterURL: adapterURL)
            }
            if quantize == 4 || quantize == 8 {
                let skip = cfg?.plain == nil
                    ? ["latent_in", "time_in", "cond_in", "guidance_in", "final_layer", "x_embedder"]
                    : ["x_embedder", "t_embedder", "final_layer", "norm", "gate"]
                dw = Self.quantizeWeights(dw, bits: quantize, group: group, skip: skip)
                nw = Self.quantizeWeights(nw, bits: quantize, group: group, skip: ["embeddings"])
                eval(Array(dw.values)); eval(Array(nw.values))   // materialize the packed weights, drop fp16
            }
            if let cacheURL {
                Self.writePackedCache(dw: dw, nw: nw, to: cacheURL)
            }
        }
        self.isSMD = adapterURL != nil
        if let plain = cfg?.plain {
            self.dit = nil
            self.plain = DiTPlain(weights: dw, heads: plain.heads, hidden: plain.hidden,
                                  depth: plain.depth, moeLayers: plain.moeLayers,
                                  experts: plain.experts, topK: plain.topK,
                                  bits: bits, groupSize: group)
        } else {
            self.dit = DiT(weights: dw, depth: cfg?.depth ?? 8, depthSingle: cfg?.depthSingle ?? 16,
                           guidanceEmbed: cfg?.guidanceEmbed ?? false, bits: bits, groupSize: group)
            self.plain = nil
        }
        // Audit fix (a): the ShapeVAE scale_factor is per-checkpoint (2mini 1.0188…, the whole 2.0
        // family 0.99909…, 2.1 1.00395…). It was previously hardcoded to the 2mini value, giving a
        // silent ~2% SDF-scale error on every non-mini model. Read it from config.yaml and pass it
        // through; fall back to the 2mini value when the config is absent.
        self.vae = VAE(weights: vw, scaleFactor: cfg?.scaleFactor ?? 1.0188137)
        self.dino = DINOv2(weights: nw, heads: cfg?.dinoHeads ?? 24, layers: cfg?.dinoLayers ?? 40,
                           bits: bits, groupSize: group)
        self.numLatents = cfg?.numLatents ?? numLatents
    }

    struct PlainSpec {
        let depth: Int
        let hidden: Int
        let heads: Int
        let moeLayers: Int
        let experts: Int
        let topK: Int
    }

    struct ModelConfig {
        let depth: Int
        let depthSingle: Int
        let guidanceEmbed: Bool
        let numLatents: Int
        let scaleFactor: Float
        let plain: PlainSpec?
        let dinoLayers: Int
        let dinoHeads: Int
    }

    /// Sibling cache path for fused/quantized DiT + DINO weights so cold loads skip
    /// re-quantizing or re-fusing multi-GB checkpoints. Returns nil for unquantized base models.
    public static func packedCacheURL(weightsURL: URL, adapterURL: URL?, quantize: Int) -> URL? {
        guard quantize == 4 || quantize == 8 || adapterURL != nil else { return nil }
        let stem = weightsURL.deletingPathExtension().lastPathComponent
        let adapterTag = adapterURL != nil ? ".smd" : ""
        let quantTag = (quantize == 4 || quantize == 8) ? ".q\(quantize)" : ".fp16"
        return weightsURL.deletingLastPathComponent()
            .appendingPathComponent("\(stem)\(adapterTag)\(quantTag).cache.safetensors")
    }

    static func isCacheFresh(_ cacheURL: URL, weightsURL: URL, adapterURL: URL?) -> Bool {
        let fm = FileManager.default
        guard fm.fileExists(atPath: cacheURL.path),
              let cacheDate = (try? fm.attributesOfItem(atPath: cacheURL.path)[.modificationDate]) as? Date,
              let baseDate = (try? fm.attributesOfItem(atPath: weightsURL.path)[.modificationDate]) as? Date,
              cacheDate >= baseDate else {
            return false
        }
        if let adapterURL,
           let adapterDate = (try? fm.attributesOfItem(atPath: adapterURL.path)[.modificationDate]) as? Date,
           cacheDate < adapterDate {
            return false
        }
        return true
    }

    static func writePackedCache(dw: [String: MLXArray], nw: [String: MLXArray], to url: URL) {
        var bundle: [String: MLXArray] = [:]
        bundle.reserveCapacity(dw.count + nw.count)
        for (k, v) in dw { bundle["model.\(k)"] = v }
        for (k, v) in nw { bundle["dino.\(k)"] = v }
        // MLX picks the format from the extension, so the temp file must end in .safetensors.
        let tmp = url.deletingPathExtension().appendingPathExtension("tmp.safetensors")
        try? FileManager.default.removeItem(at: tmp)
        do {
            try save(arrays: bundle, url: tmp)
            try? FileManager.default.removeItem(at: url)
            try FileManager.default.moveItem(at: tmp, to: url)
        } catch {
            try? FileManager.default.removeItem(at: tmp)
        }
    }

    /// Load only VAE weights when DiT + DINO came from the packed cache.
    static func loadVAEOnly(_ weightsURL: URL) throws -> [String: MLXArray] {
        let dir = weightsURL.deletingLastPathComponent()
        let vaeFile = dir.appendingPathComponent("vae.safetensors")
        if FileManager.default.fileExists(atPath: vaeFile.path) {
            let arrays = try loadArrays(url: vaeFile)
            var out: [String: MLXArray] = [:]
            for (key, value) in arrays {
                guard let mapped = Shape21Layout.storageKey(file: "vae.safetensors", tensor: key) else { continue }
                out[mapped] = value
            }
            return out
        }
        return try loadArrays(url: weightsURL)
    }

    /// One combined safetensors, or the split 2.1 bundle (dit + vae + image encoder)
    /// sitting next to `config.yaml`.
    static func loadCheckpoint(_ weightsURL: URL) throws -> [String: MLXArray] {
        let dir = weightsURL.deletingLastPathComponent()
        let dit = dir.appendingPathComponent("dit.safetensors")
        guard FileManager.default.fileExists(atPath: dit.path) else {
            return try loadArrays(url: weightsURL)
        }
        var merged: [String: MLXArray] = [:]
        for name in ["dit.safetensors", "vae.safetensors", "image_encoder.safetensors"] {
            let arrays = try loadArrays(url: dir.appendingPathComponent(name))
            for (key, value) in arrays {
                guard let mapped = Shape21Layout.storageKey(file: name, tensor: key) else { continue }
                merged[mapped] = value
            }
        }
        return merged
    }

    /// Parse the per-model shape params from the checkpoint's sibling `config.yaml`
    /// (so mini / 2.0 / turbo variants all load correctly). Minimal key-scan — no YAML lib.
    static func readConfig(_ weightsURL: URL) -> ModelConfig? {
        let url = weightsURL.deletingLastPathComponent().appendingPathComponent("config.yaml")
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { return nil }
        func value(_ key: String) -> String? {
            for raw in text.split(separator: "\n") {
                let line = raw.trimmingCharacters(in: .whitespaces)
                if line.hasPrefix("\(key):") {
                    return line.dropFirst(key.count + 1).trimmingCharacters(in: .whitespaces)
                }
            }
            return nil
        }
        guard let d = value("depth").flatMap({ Int($0) }),
              let nl = value("num_latents").flatMap({ Int($0) }) else { return nil }
        let moe = value("num_moe_layers").flatMap { Int($0) }
        // 2.0 / mini configs always carry depth_single_blocks. 2.1 plain does not.
        if moe == nil && value("depth_single_blocks") == nil { return nil }
        let ds = value("depth_single_blocks").flatMap { Int($0) } ?? 0
        // Audit fix (a): parse scale_factor; default to the 2mini value if the key is absent.
        let sf = value("scale_factor").flatMap { Float($0) } ?? 1.0188137142395404
        let plain = moe.map { layers in
            PlainSpec(depth: d,
                      hidden: value("hidden_size").flatMap { Int($0) } ?? 2048,
                      heads: value("num_heads").flatMap { Int($0) } ?? 16,
                      moeLayers: layers,
                      experts: value("num_experts").flatMap { Int($0) } ?? 8,
                      topK: value("moe_top_k").flatMap { Int($0) } ?? 2)
        }
        return ModelConfig(depth: d, depthSingle: ds,
                           guidanceEmbed: value("guidance_embed")?.lowercased() == "true",
                           numLatents: nl, scaleFactor: sf, plain: plain,
                           dinoLayers: value("dino_layers").flatMap { Int($0) } ?? 40,
                           dinoHeads: value("dino_heads").flatMap { Int($0) } ?? 24)
    }

    /// Quantize the 2-D linear weights of a sub-model in place, skipping any path in `skip` and any
    /// weight whose input dim isn't a multiple of the group size. Mirrors hy3dmlx.convert._quantize.
    static func quantizeWeights(_ d: [String: MLXArray], bits: Int, group: Int,
                                skip: [String]) -> [String: MLXArray] {
        var out = d
        for (k, v) in d where k.hasSuffix(".weight") && v.ndim == 2 && v.dim(1) % group == 0
            && !skip.contains(where: { k.contains($0) }) {
            let (wq, scales, biases) = quantized(v, groupSize: group, bits: bits)
            out[k] = wq
            out["\(k).scales"] = scales
            if let biases { out["\(k).biases"] = biases }
        }
        return out
    }

    public struct Progress: Sendable { public let stage: String; public let fraction: Float }

    private static func latentCacheKey(pix: MLXArray, extraPix: [MLXArray], steps: Int,
                                       guidance: Float, seed: UInt64, isSMD: Bool) -> String {
        var h = SHA256()
        var s = UInt64(steps).littleEndian, g = guidance.bitPattern.littleEndian, sd = seed.littleEndian
        var smd: UInt8 = isSMD ? 1 : 0
        withUnsafeBytes(of: &s) { h.update(bufferPointer: $0) }
        withUnsafeBytes(of: &g) { h.update(bufferPointer: $0) }
        withUnsafeBytes(of: &sd) { h.update(bufferPointer: $0) }
        withUnsafeBytes(of: &smd) { h.update(bufferPointer: $0) }
        for p in [pix] + extraPix {
            let flat = p.asType(.float16).asArray(Float16.self)
            flat.withUnsafeBytes { h.update(bufferPointer: $0) }
        }
        return h.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Full on-device pipeline: photo -> watertight mesh.
    /// `isCancelled` is polled per denoise step and at each stage boundary; returns nil if it fires.
    public func generate(image: CGImage, extraImages: [CGImage] = [],
                         steps: Int = 30, guidance: Float = 5.0,
                         seed: UInt64 = 0, resolution: Int = 256, octree: Bool = true,
                         isCancelled: () -> Bool = { false },
                         onPreview: ((Mesh) -> Void)? = nil,
                         onProgress: ((Progress) -> Void)? = nil) -> Mesh? {
        guard let pix = Preprocess.dinoPixels(cgImage: image) else { return nil }
        if isCancelled() { return nil }
        let extraPix = extraImages.compactMap { Preprocess.dinoPixels(cgImage: $0) }

        let pipe: Pipeline
        if let plain {
            pipe = Pipeline(plain: plain, vae: vae)
        } else if let dit {
            pipe = Pipeline(dit: dit, vae: vae)
        } else {
            return nil
        }

        let effectiveSteps = isSMD ? SMDShapeSchedule.steps.count : steps
        let cacheKey = Self.latentCacheKey(pix: pix, extraPix: extraPix, steps: effectiveSteps,
                                           guidance: guidance, seed: seed, isSMD: isSMD)
        let lat: MLXArray
        if let hit = cachedLatent, hit.key == cacheKey {
            lat = hit.latent
        } else {
            onProgress?(.init(stage: "Conditioning image", fraction: 0.05))
            // Multi-view conditioning: encode primary + any extra views (side/back) and
            // concatenate their token sequences along axis 1 for cross-attention.
            var viewEmbeds = [dino(pix)]
            for epix in extraPix {
                if isCancelled() { return nil }
                viewEmbeds.append(dino(epix))
            }
            let embed = viewEmbeds.count == 1 ? viewEmbeds[0] : concatenated(viewEmbeds, axis: 1)
            // Turbo/distilled and SMD models skip external CFG → conditional embedding only.
            let cond: MLXArray
            if guidanceEmbed || isSMD {
                cond = embed
            } else {
                let uncondSingle = dino.unconditional(1)
                let uncond = viewEmbeds.count == 1
                    ? uncondSingle
                    : concatenated(Array(repeating: uncondSingle, count: viewEmbeds.count), axis: 1)
                cond = concatenated([embed, uncond], axis: 0)
            }
            eval(cond)
            if isCancelled() { return nil }

            let noise = Sampler.noise(numLatents: numLatents, seed: seed)
            // Decode a coarse preview from the in-progress latent at a few steps (a meshable
            // surface emerges partway through denoising; earlier steps are skipped when empty).
            let previewSteps: Set<Int> = onPreview == nil ? []
                : Set([0.4, 0.55, 0.7, 0.85].map { Int((Float(effectiveSteps) * Float($0)).rounded()) })
            let stepCallback: (Int, Int, MLXArray) -> Void = { i, n, curLat in
                onProgress?(.init(stage: "Denoising (\(i)/\(n))", fraction: 0.1 + 0.6 * Float(i) / Float(n)))
                if previewSteps.contains(i), let onPreview {
                    let g = pipe.gridSDFOctree(latents: curLat, resolution: 48)
                    let m = MarchingCubes.extract(grid: g, level: 0.0)
                    MLX.Memory.clearCache()
                    if !m.vertices.isEmpty && !m.faces.isEmpty { onPreview(m) }
                }
            }
            if isSMD {
                lat = pipe.denoiseSMD(cond: cond, noise: noise, isCancelled: isCancelled,
                                      progress: stepCallback)
            } else {
                let sigmas = guidanceEmbed ? Sampler.consistencySigmas(steps) : Sampler.flowMatchSigmas(steps)
                lat = pipe.denoise(cond: cond, noise: noise, sigmas: sigmas, guidance: guidance,
                                   guidanceEmbed: guidanceEmbed, isCancelled: isCancelled,
                                   progress: stepCallback)
            }
            eval(lat); MLX.Memory.clearCache()        // release the denoise buffers before decode
            if isCancelled() { return nil }
            cachedLatent = (cacheKey, lat)
        }

        onProgress?(.init(stage: "Decoding shape", fraction: 0.72))
        let grid = octree ? pipe.gridSDFOctree(latents: lat, resolution: resolution)
                          : pipe.gridSDF(latents: lat, resolution: resolution)
        eval(grid); MLX.Memory.clearCache()       // release decode buffers before marching cubes
        if isCancelled() { return nil }

        onProgress?(.init(stage: "Building mesh", fraction: 0.9))
        let mesh = MarchingCubes.extract(grid: grid, level: 0.0)
        onProgress?(.init(stage: "Done", fraction: 1.0))
        return mesh
    }

    /// Generate and write a `.glb`; returns vertex/face counts.
    @discardableResult
    public func generateGLB(image: CGImage, to url: URL, steps: Int = 30, guidance: Float = 5.0,
                            seed: UInt64 = 0, resolution: Int = 256, octree: Bool = true,
                            onProgress: ((Progress) -> Void)? = nil) throws -> (verts: Int, faces: Int) {
        guard let mesh = generate(image: image, steps: steps, guidance: guidance, seed: seed,
                                  resolution: resolution, octree: octree, onProgress: onProgress) else {
            throw NSError(domain: "Hy3DMLX", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "image preprocessing failed"])
        }
        try GLB.write(mesh, to: url)
        return (mesh.vertices.count, mesh.faces.count)
    }
}
