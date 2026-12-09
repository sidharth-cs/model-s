import CoreGraphics
import Foundation
import ImageIO
import MLX
import XCTest
@testable import Hy3DMLX

final class SMDLiveDiagTest: XCTestCase {
    func testLiveSMDLoadAndGenerate() throws {
        guard ProcessInfo.processInfo.environment["RUN_LIVE_SMD_DIAG"] == "1" else { return }
        let weights = URL(fileURLWithPath: "/Users/sid/Library/Application Support/Modelr/models/shape-21/dit.safetensors")
        let imgURL = URL(fileURLWithPath: "/Users/sid/Library/Application Support/Modelr/projects/CE21CE3B-6BEE-4EC2-A816-0FE83F807C41/input.png")
        let src = try XCTUnwrap(CGImageSourceCreateWithURL(imgURL as CFURL, nil))
        let cg = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))
        let pix = try XCTUnwrap(Preprocess.dinoPixels(cgImage: cg))

        func stats(_ name: String, _ a: MLXArray) {
            let f = a.asType(.float32); eval(f)
            let arr = f.asArray(Float.self)
            let fin = arr.filter(\.isFinite)
            let mn = fin.min() ?? 0, mx = fin.max() ?? 0
            let pos = fin.filter { $0 > 0 }.count
            print("\(name): min=\(mn) max=\(mx) pos=\(pos)/\(fin.count)")
            fflush(stdout)
        }

        let genStock = try ShapeGenerator(weightsURL: weights, adapterURL: nil, quantize: 8)
        let emb = genStock.dino(pix)
        let cond = concatenated([emb, genStock.dino.unconditional(1)], axis: 0); eval(cond)
        let pipe = Pipeline(plain: try XCTUnwrap(genStock.plain), vae: genStock.vae)
        let noise = Sampler.noise(numLatents: genStock.numLatents, seed: 42)
        let sig = Sampler.flowMatchSigmas(12)
        let lat = pipe.denoise(cond: cond, noise: noise, sigmas: sig, guidance: 5.0, guidanceEmbed: false)
        stats("Stock 2.1 (12 steps) lat", lat)
        let sdf = pipe.gridSDF(latents: lat, resolution: 32)
        let m = MarchingCubes.extract(grid: sdf, level: 0.0)
        stats("Stock 2.1 (12 steps) sdf32 (verts=\(m.vertices.count) faces=\(m.faces.count))", sdf)
    }
}
