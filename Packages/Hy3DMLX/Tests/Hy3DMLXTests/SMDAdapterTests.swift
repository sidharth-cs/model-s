import Foundation
import MLX
import XCTest
@testable import Hy3DMLX

final class SMDAdapterTests: XCTestCase {
    func testMergeWeightMatchesBF16Reference() {
        Device.withDefaultDevice(.cpu) {
            let base = MLXArray([Float16(0.25), -0.5, 0.75, 1.0, -0.125, 0.375], [2, 3])
            let a = MLXArray([Float(0.5), -0.25, 0.125, -0.5, 0.75, 0.25], [2, 3])
            let b = MLXArray([Float(0.25), 0.5, -0.25, 0.125], [2, 2])

            let fused = SMDShapeAdapter.mergeWeight(base: base, a: a, b: b)
            eval(fused)

            XCTAssertEqual(fused.shape, base.shape)
            XCTAssertEqual(fused.dtype, .float16)

            // Reference: bf16(bf16(base) + bf16(b @ a)) cast back to base dtype.
            let delta = matmul(b, a).asType(.bfloat16).asType(.float32)
            let expected = (base.asType(.bfloat16).asType(.float32) + delta)
                .asType(.bfloat16)
                .asType(.float16)
            eval(expected)

            XCTAssertLessThan(abs(fused.asType(.float32) - expected.asType(.float32)).max().item(Float.self), 1e-6)
        }
    }

    func testScheduleValues() {
        XCTAssertEqual(SMDShapeSchedule.sigmas, [0.999, 0.75, 0.5, 0.25, 0])
        XCTAssertEqual(SMDShapeSchedule.steps.count, 4)
        XCTAssertEqual(SMDShapeSchedule.steps[0].time, 0.001, accuracy: 1e-6)
        XCTAssertEqual(SMDShapeSchedule.steps[0].stepSize, 0.249, accuracy: 1e-6)
        XCTAssertEqual(SMDShapeSchedule.steps[3].time, 0.75, accuracy: 1e-6)
        XCTAssertEqual(SMDShapeSchedule.steps[3].stepSize, 0.25, accuracy: 1e-6)
    }

    func testPackedCacheURLNaming() {
        let base = URL(fileURLWithPath: "/tmp/shape-21/dit.safetensors")
        let adapter = URL(fileURLWithPath: "/tmp/shape-21-smd/lora/lora.safetensors")
        XCTAssertNil(ShapeGenerator.packedCacheURL(weightsURL: base, adapterURL: nil, quantize: 0))
        XCTAssertEqual(
            ShapeGenerator.packedCacheURL(weightsURL: base, adapterURL: nil, quantize: 8)?.lastPathComponent,
            "dit.q8.cache.safetensors"
        )
        XCTAssertEqual(
            ShapeGenerator.packedCacheURL(weightsURL: base, adapterURL: adapter, quantize: 8)?.lastPathComponent,
            "dit.smd.q8.cache.safetensors"
        )
        XCTAssertEqual(
            ShapeGenerator.packedCacheURL(weightsURL: base, adapterURL: adapter, quantize: 0)?.lastPathComponent,
            "dit.smd.fp16.cache.safetensors"
        )
    }

    func testParallelOctreeMaskAndDilate() {
        let n = 8
        var g = [Float](repeating: 2.0, count: n * n * n)
        // Put a negative interior voxel at (3, 3, 3) and a NaN at (0, 0, 0).
        g[(3 * n + 3) * n + 3] = -2.0
        g[0] = .nan
        let mask = Pipeline.nearSurfaceMask(g, n, 0.0)
        XCTAssertFalse(mask[0], "NaN voxel must stay false")
        XCTAssertTrue(mask[(3 * n + 3) * n + 3], "center sign-change voxel must be near surface")
        XCTAssertTrue(mask[(4 * n + 3) * n + 3], "6-neighbor across sign change must be near surface")
        XCTAssertFalse(mask[(7 * n + 7) * n + 7], "far exterior voxel must stay false")

        let dilated = Pipeline.dilate(mask, n)
        XCTAssertTrue(dilated[(5 * n + 4) * n + 4], "26-neighbor of near-surface voxel must be dilated")
        XCTAssertFalse(dilated[(7 * n + 7) * n + 7], "distant corner stays false after 1 dilation")
    }

    func testParallelMarchingCubesSphere() {
        Device.withDefaultDevice(.cpu) {
            let n = 16
            var g = [Float](repeating: 0, count: n * n * n)
            for i in 0 ..< n {
                let x = -1.0 + 2.0 * Float(i) / Float(n - 1)
                for j in 0 ..< n {
                    let y = -1.0 + 2.0 * Float(j) / Float(n - 1)
                    for k in 0 ..< n {
                        let z = -1.0 + 2.0 * Float(k) / Float(n - 1)
                        g[(i * n + j) * n + k] = (x * x + y * y + z * z).squareRoot() - 0.55
                    }
                }
            }
            let mesh = MarchingCubes.extract(grid: MLXArray(g, [n, n, n]), level: 0.0)
            XCTAssertGreaterThan(mesh.vertices.count, 100)
            XCTAssertGreaterThan(mesh.faces.count, 100)
            XCTAssertTrue(mesh.vertices.allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite })
        }
    }

    /// Hunyuan 2.1 views cat(q, k, v) as [.., heads, 3 * d] before splitting, so with
    /// C = 4, heads = 2 head 0 reads q[0..<4] as (q,k)-halves: q0 = q[0..<2], k0 = q[2..<4].
    func testMixedHeadSplitMatchesHunyuanLayout() {
        Device.withDefaultDevice(.cpu) {
            let q = MLXArray((0 ..< 4).map(Float.init), [1, 1, 4])
            let k = MLXArray((10 ..< 14).map(Float.init), [1, 1, 4])
            let v = MLXArray((20 ..< 24).map(Float.init), [1, 1, 4])
            let (mq, mk, mv) = DiTPlain.splitHeads([q, k, v], heads: 2, mixed: true)
            XCTAssertEqual(mq.reshaped([-1]).asArray(Float.self), [0, 1, 12, 13])
            XCTAssertEqual(mk.reshaped([-1]).asArray(Float.self), [2, 3, 20, 21])
            XCTAssertEqual(mv.reshaped([-1]).asArray(Float.self), [10, 11, 22, 23])
            let (sq, _, _) = DiTPlain.splitHeads([q, k, v], heads: 2, mixed: false)
            XCTAssertEqual(sq.reshaped([-1]).asArray(Float.self), [0, 1, 2, 3])
        }
    }

    /// FlashVDM selection keeps the keys queries actually attend to: with 10 of 30 keys dominant,
    /// attending over the kept third matches full attention.
    func testFlashVDMSelectionMatchesFullAttentionOnDominantKeys() {
        Device.withDefaultDevice(.cpu) {
            let d = 8
            let q = MLXRandom.normal([1, 1, 1000, d], key: MLXRandom.key(1)) * 0.1 + 1
            let hot = MLXArray.ones([1, 1, 10, d]) * 3
            let cold = MLXArray.ones([1, 1, 20, d]) * -3
            let k = concatenated([cold[0..., 0..., ..<10], hot, cold[0..., 0..., 10...]], axis: 2)
            let v = MLXRandom.normal([1, 1, 30, d], key: MLXRandom.key(2))
            let full = Layers.sdpa(q, k, v)
            let picked = VAE.flashVDMAttention(q, k, v)
            XCTAssertLessThan(abs(full - picked).max().item(Float.self), 1e-3)
        }
    }
}
