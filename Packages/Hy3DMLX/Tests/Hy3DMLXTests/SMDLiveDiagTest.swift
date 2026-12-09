import CoreGraphics
import Foundation
import ImageIO
import MLX
import XCTest
@testable import Hy3DMLX

/// Opt-in live check against the installed 2.1 + SMD weights:
/// `RUN_LIVE_SMD_DIAG=1 SMD_DIAG_IMAGE=/path/input.png swift test --filter SMDLiveDiagTest`
final class SMDLiveDiagTest: XCTestCase {
    func testLiveSMDGeneratesMesh() throws {
        let env = ProcessInfo.processInfo.environment
        guard env["RUN_LIVE_SMD_DIAG"] == "1" else { return }
        let root = URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent("Library/Application Support/Modelr/models")
        let weights = root.appendingPathComponent("shape-21/dit.safetensors")
        let adapter = root.appendingPathComponent("shape-21-smd/lora/lora.safetensors")
        let imgURL = URL(fileURLWithPath: try XCTUnwrap(env["SMD_DIAG_IMAGE"]))
        let quant = Int(env["SMD_DIAG_QUANT"] ?? "0") ?? 0
        let src = try XCTUnwrap(CGImageSourceCreateWithURL(imgURL as CFURL, nil))
        let cg = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))

        let t0 = Date()
        let gen = try ShapeGenerator(weightsURL: weights, adapterURL: adapter, quantize: quant)
        let t1 = Date()
        let mesh = try XCTUnwrap(gen.generate(image: cg, seed: 42, resolution: 256))
        print("SMD q\(quant) load=\(Int(t1.timeIntervalSince(t0)))s gen=\(Int(Date().timeIntervalSince(t1)))s "
              + "verts=\(mesh.vertices.count) faces=\(mesh.faces.count)")
        if let out = env["SMD_DIAG_OUT"] { try GLB.write(mesh, to: URL(fileURLWithPath: out)) }
        XCTAssertGreaterThan(mesh.faces.count, 10_000)
    }
}
