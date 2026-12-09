import Foundation
import XCTest
@testable import HunyuanPaintMLX

/// Opt-in live paint run on installed weights; writes view grids + render checks:
/// `RUN_LIVE_PAINT=1 PAINT_MESH=... PAINT_IMAGE=... PAINT_OUT=... PAINT_RES=512,768`
final class PaintLiveCompare: XCTestCase {
    func testPaintResolutions() throws {
        let env = ProcessInfo.processInfo.environment
        guard env["RUN_LIVE_PAINT"] == "1" else { return }
        let root = NSHomeDirectory() + "/Library/Application Support/Modelr/models/.compat/paint-large"
        let mesh = loadMesh(try XCTUnwrap(env["PAINT_MESH"]))
        let image = try XCTUnwrap(env["PAINT_IMAGE"]), out = try XCTUnwrap(env["PAINT_OUT"])
        let quant = Int(env["PAINT_QUANT"] ?? "0") ?? 0
        let guidance = Float(env["PAINT_GUIDANCE"] ?? "3.0") ?? 3.0
        let pipe = PaintPipeline(weightsRoot: root, steps: Int(env["PAINT_STEPS"] ?? "20") ?? 20, tex: 4096, superRes: true, quantBits: quant)
        pipe.projectReference = env["PAINT_PROJ"] != "0"
        for res in (env["PAINT_RES"] ?? "512,768").split(separator: ",").compactMap({ Int($0) }) {
            pipe.res = res
            PaintPipeline.perViewGuidance = env["PAINT_VIEWSCALE"] == "1"

            let t = Date()
            let r = try pipe.paintPBR(mesh: mesh, imagePath: image, guidance: guidance, seed: 7, debugPathPrefix: "\(out)/paint_\(res)_\(env["PAINT_TAG"] ?? "run")")
            XCTAssertNotNil(r)
            print("PAINT res=\(res) quant=\(quant) guidance=\(guidance) viewScale=\(PaintPipeline.perViewGuidance) proj=\(pipe.projectReference) time=\(Int(Date().timeIntervalSince(t)))s")
            fflush(stdout)
        }
    }
}
