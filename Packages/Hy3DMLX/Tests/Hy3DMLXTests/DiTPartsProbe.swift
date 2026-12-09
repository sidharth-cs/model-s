import Foundation
import MLX
import MLXFast
import XCTest
@testable import Hy3DMLX

/// Opt-in: times DiTPlain building blocks at real 2.1 sizes (4097 tokens, 2048 wide, fp16).
final class DiTPartsProbe: XCTestCase {
    func time(_ label: String, reps: Int = 10, _ f: () -> MLXArray) {
        for _ in 0 ..< 2 { eval(f()) }
        let t = Date()
        for _ in 0 ..< reps { eval(f()) }
        print("PART \(label) \(String(format: "%.1f", Date().timeIntervalSince(t) / Double(reps) * 1000)) ms")
    }

    func testParts() {
        guard ProcessInfo.processInfo.environment["RUN_LIVE_SMD_DIAG"] == "1" else { return }
        let N = 4097, C = 2048, F = 8192, E = 8
        let x = MLXRandom.normal([N, C]).asType(.float16)
        func w(_ o: Int, _ i: Int) -> MLXArray { (MLXRandom.normal([o, i]) * 0.02).asType(.float16) }
        let fc1 = w(F, C), fc2 = w(C, F)
        time("dense MLP") { matmul(Layers.geluErf(matmul(x, fc1.T)), fc2.T) }
        let q = MLXRandom.normal([1, 16, N, 128]).asType(.float16)
        time("self sdpa") { Layers.sdpa(q, q, q) }
        let kc = MLXRandom.normal([1, 16, 1370, 128]).asType(.float16)
        time("cross sdpa") { Layers.sdpa(q, kc, kc) }
        let qkv = w(C, C)
        time("4x proj") { matmul(matmul(matmul(matmul(x, qkv.T), qkv.T), qkv.T), qkv.T) }
        // MoE pieces
        var weights: [String: MLXArray] = [:]
        for e in 0 ..< E {
            weights["m.experts.\(e).net.0.proj.weight"] = w(F, C); weights["m.experts.\(e).net.0.proj.bias"] = zeros([F]).asType(.float16)
            weights["m.experts.\(e).net.2.weight"] = w(C, F); weights["m.experts.\(e).net.2.bias"] = zeros([C]).asType(.float16)
        }
        let routed = PlainRoutedExperts(weights: weights, prefix: "m", count: E)!
        let gate = w(E, C)
        func route() -> (MLXArray, MLXArray) {
            let scores = softmax(matmul(x, gate.T), axis: -1)
            let idx = argSort(scores, axis: -1)[0..., (E - 2)...]
            return (idx, takeAlong(scores, idx, axis: -1))
        }
        time("moe gate+topk") { let (i, s) = route(); return i.asType(.float16) + s }
        let (idx, sc) = route(); eval(idx, sc)
        time("moe routed experts") { routed(x, indices: idx, weights: sc, bits: 8, groupSize: 64) }
        // dense-equivalent: 2 experts' worth of plain matmul
        time("2x dense MLP (ideal routed)") { let h = matmul(Layers.geluErf(matmul(x, fc1.T)), fc2.T); return h + matmul(Layers.geluErf(matmul(x, fc1.T)), fc2.T) }
        let lw = zeros([C]).asType(.float16) + 1, lb = zeros([C]).asType(.float16)
        time("layerNorm MLXFast") { MLXFast.layerNorm(x, weight: lw, bias: lb, eps: 1e-6) }
        let cLN = compile { (a: MLXArray) -> MLXArray in Layers.layerNorm(a, lw, lb) }
        time("layerNorm ours compiled") { cLN(x) }
        let rw = zeros([128]).asType(.float16) + 1
        time("rmsNorm ours [1,16,N,128]") { Layers.rmsNorm(q, rw) }
        time("rmsNorm MLXFast") { MLXFast.rmsNorm(q, weight: rw, eps: 1e-6) }
        time("geluErf ours [N,8192]") { Layers.geluErf(matmul(x, fc1.T)) }
        // diff check
        let d = abs(MLXFast.layerNorm(x, weight: lw, bias: lb, eps: 1e-6).asType(.float32) - Layers.layerNorm(x, lw, lb).asType(.float32)).max()
        let r = abs(MLXFast.rmsNorm(q, weight: rw, eps: 1e-6).asType(.float32) - Layers.rmsNorm(q, rw).asType(.float32)).max()
        print("PART maxdiff LN \(d.item(Float.self)) RMS \(r.item(Float.self))")
        time("layerNorm fp32-internal") { Layers.layerNorm(x, zeros([C]).asType(.float16) + 1, zeros([C]).asType(.float16)) }
    }
}
