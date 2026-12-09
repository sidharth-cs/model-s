import CoreGraphics
import Foundation
import ImageIO
import MLX
import XCTest
@testable import Hy3DMLX

/// Opt-in stage timing for stock 2.1 vs SMD on installed weights:
/// `RUN_LIVE_SMD_DIAG=1 SMD_DIAG_IMAGE=... SMD_DIAG_OUT_DIR=... xcodebuild test ... -only-testing:Hy3DMLXTests/ShapeBenchmark`
final class ShapeBenchmark: XCTestCase {
    func testStageTimings() throws {
        let env = ProcessInfo.processInfo.environment
        guard env["RUN_LIVE_SMD_DIAG"] == "1" else { return }
        let root = URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support/Modelr/models")
        let weights = root.appendingPathComponent("shape-21/dit.safetensors")
        let adapter = root.appendingPathComponent("shape-21-smd/lora/lora.safetensors")
        let src = try XCTUnwrap(CGImageSourceCreateWithURL(URL(fileURLWithPath: try XCTUnwrap(env["SMD_DIAG_IMAGE"])) as CFURL, nil))
        let cg = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))
        let outDir = env["SMD_DIAG_OUT_DIR"]
        let res = Int(env["SMD_DIAG_RES"] ?? "256") ?? 256
        let modes = (env["SMD_DIAG_MODES"] ?? "smd,stock").split(separator: ",").map(String.init)

        if let f = env["SMD_DIAG_KEEP"].flatMap(Float.init) { VAE.flashVDMKeepFraction = f }
        for mode in modes {
            let smd = mode == "smd"
            let gen = try ShapeGenerator(weightsURL: weights, adapterURL: smd ? adapter : nil, quantize: Int(env["SMD_DIAG_QUANT"] ?? "8") ?? 8)
            var t = Date()
            func lap() -> String { let s = String(format: "%.1fs", Date().timeIntervalSince(t)); t = Date(); return s }
            let pix = try XCTUnwrap(Preprocess.dinoPixels(cgImage: cg))
            let embed = gen.dino(pix)
            let cond = smd ? embed : concatenated([embed, gen.dino.unconditional(1)], axis: 0)
            eval(cond); let tCond = lap()
            let pipe = Pipeline(plain: try XCTUnwrap(gen.plain), vae: gen.vae)
            let noise = Sampler.noise(numLatents: gen.numLatents, seed: 42)
            if env["SMD_DIAG_STEPS"] != nil && smd {
                for run in 0 ..< 2 {
                    var st = Date()
                    _ = pipe.denoiseSMD(cond: cond, noise: noise, progress: { i, _, _ in
                        print("STEP run\(run) \(i) \(String(format: "%.2f", Date().timeIntervalSince(st)))s"); st = Date()
                    })
                }
                t = Date()
            }
            let lat = smd ? pipe.denoiseSMD(cond: cond, noise: noise)
                          : pipe.denoise(cond: cond, noise: noise, sigmas: Sampler.flowMatchSigmas(30), guidance: 5)
            eval(lat); let tDen = lap()
            let grid = pipe.gridSDFOctree(latents: lat, resolution: res); eval(grid); let tDec = lap()
            let mesh = MarchingCubes.extract(grid: grid, level: 0); let tMC = lap()
            print("BENCH \(mode) res=\(res) cond=\(tCond) denoise=\(tDen) decode=\(tDec) mc=\(tMC) faces=\(mesh.faces.count)")
            fflush(stdout)
            if let outDir { try GLB.write(mesh, to: URL(fileURLWithPath: "\(outDir)/\(mode)_\(res).glb")) }
            MLX.Memory.clearCache()
        }
    }
}
