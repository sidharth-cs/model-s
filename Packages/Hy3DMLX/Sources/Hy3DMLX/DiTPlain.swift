import Foundation
import MLX

/// HunYuanDiTPlain (Hunyuan3D-2.1 shape): self-attention, cross-attention to DINOv2,
/// skip connections across the midpoint, and MoE in the last `numMoELayers` blocks.
/// Weight keys match the PyTorch module (`blocks.i.*`, `t_embedder.mlp.*`, `x_embedder`).
public struct DiTPlain {
    let w: [String: MLXArray]
    private let routedExperts: [String: PlainRoutedExperts]
    let heads: Int
    let hidden: Int
    let depth: Int
    let moeLayers: Int
    let experts: Int
    let topK: Int
    let bits: Int
    let groupSize: Int
    public let guidanceEmbed = false

    public init(weights: [String: MLXArray], heads: Int = 16, hidden: Int = 2048,
                depth: Int = 21, moeLayers: Int = 6, experts: Int = 8, topK: Int = 2,
                bits: Int = 4, groupSize: Int = 64) {
        var remaining = weights
        var routedExperts: [String: PlainRoutedExperts] = [:]
        for layer in 0 ..< depth where PlainDiTSchedule.usesMoE(
            layer: layer, depth: depth, moeLayers: moeLayers
        ) {
            let prefix = "blocks.\(layer).moe"
            guard let routed = PlainRoutedExperts(weights: remaining, prefix: prefix, count: experts)
            else { continue }
            routedExperts[prefix] = routed
            for expert in 0 ..< experts {
                for projection in ["net.0.proj", "net.2"] {
                    let key = "\(prefix).experts.\(expert).\(projection)"
                    for parameter in ["weight", "weight.scales", "weight.biases", "bias"] {
                        remaining.removeValue(forKey: "\(key).\(parameter)")
                    }
                }
            }
        }
        self.w = remaining
        self.routedExperts = routedExperts
        self.heads = heads
        self.hidden = hidden
        self.depth = depth
        self.moeLayers = moeLayers
        self.experts = experts
        self.topK = topK
        self.bits = bits
        self.groupSize = groupSize
    }

    private func g(_ k: String) -> MLXArray { w[k]! }
    private func lin(_ x: MLXArray, _ p: String) -> MLXArray {
        let wk = "\(p).weight"
        if let s = w["\(wk).scales"], let b = w["\(wk).biases"] {
            return Layers.qlinear(x, g(wk), scales: s, biases: b, bias: w["\(p).bias"],
                                  bits: bits, groupSize: groupSize)
        }
        return Layers.linear(x, g(wk), w["\(p).bias"])
    }
    private func ln(_ x: MLXArray, _ p: String) -> MLXArray {
        Layers.layerNorm(x, g("\(p).weight"), w["\(p).bias"], eps: 1e-6)
    }

    /// diffusers Timesteps: max_period 10000, no extra scale on t.
    private func timeFreq(_ t: MLXArray, dim: Int) -> MLXArray {
        let half = dim / 2
        let exponent = -log(Float(10000)) * MLXArray(0 ..< half).asType(.float32) / Float(half)
        let emb = t.asType(.float32).reshaped([t.dim(0), 1]) * exp(exponent).reshaped([1, half])
        return concatenated([sin(emb), cos(emb)], axis: -1)
    }

    private func timeEmbed(_ t: MLXArray) -> MLXArray {
        let freq = timeFreq(t, dim: hidden)
        let hiddenT = Layers.geluErf(lin(freq, "t_embedder.mlp.0"))
        return lin(hiddenT, "t_embedder.mlp.2").expandedDimensions(axis: 1)   // [B,1,H]
    }

    private func headsOf(_ t: MLXArray) -> MLXArray {
        t.reshaped([t.dim(0), t.dim(1), heads, -1]).transposed(0, 2, 1, 3)
    }

    private func selfAttn(_ x: MLXArray, _ p: String) -> MLXArray {
        let B = x.dim(0), N = x.dim(1)
        var q = headsOf(lin(x, "\(p).to_q"))
        var k = headsOf(lin(x, "\(p).to_k"))
        let v = headsOf(lin(x, "\(p).to_v"))
        q = Layers.rmsNorm(q, g("\(p).q_norm.weight"))
        k = Layers.rmsNorm(k, g("\(p).k_norm.weight"))
        let o = Layers.sdpa(q, k, v).transposed(0, 2, 1, 3).reshaped([B, N, -1])
        return lin(o, "\(p).out_proj")
    }

    /// Precompute per-block cross-attention `(K, V)` from the static image conditioning `cond`
    /// once before the denoise loop, avoiding redundant `to_k`/`to_v`/`k_norm` projections per step.
    public func precomputeCrossKV(_ cond: MLXArray) -> [(k: MLXArray, v: MLXArray)] {
        let B = cond.dim(0), M = cond.dim(1)
        var out: [(k: MLXArray, v: MLXArray)] = []
        out.reserveCapacity(depth)
        for i in 0 ..< depth {
            let p = "blocks.\(i).attn2"
            var k = lin(cond, "\(p).to_k").reshaped([B, M, heads, -1]).transposed(0, 2, 1, 3)
            let v = lin(cond, "\(p).to_v").reshaped([B, M, heads, -1]).transposed(0, 2, 1, 3)
            k = Layers.rmsNorm(k, g("\(p).k_norm.weight"))
            out.append((k, v))
        }
        return out
    }

    private func crossAttn(_ x: MLXArray, _ y: MLXArray, _ p: String,
                           cachedKV: (k: MLXArray, v: MLXArray)? = nil) -> MLXArray {
        let B = x.dim(0), N = x.dim(1)
        var q = lin(x, "\(p).to_q").reshaped([B, N, heads, -1]).transposed(0, 2, 1, 3)
        q = Layers.rmsNorm(q, g("\(p).q_norm.weight"))
        let k: MLXArray
        let v: MLXArray
        if let cachedKV {
            k = cachedKV.k
            v = cachedKV.v
        } else {
            let M = y.dim(1)
            k = Layers.rmsNorm(
                lin(y, "\(p).to_k").reshaped([B, M, heads, -1]).transposed(0, 2, 1, 3),
                g("\(p).k_norm.weight")
            )
            v = lin(y, "\(p).to_v").reshaped([B, M, heads, -1]).transposed(0, 2, 1, 3)
        }
        let o = Layers.sdpa(q, k, v).transposed(0, 2, 1, 3).reshaped([B, N, -1])
        return lin(o, "\(p).out_proj")
    }

    private func geluFF(_ x: MLXArray, _ p: String) -> MLXArray {
        lin(Layers.geluErf(lin(x, "\(p).net.0.proj")), "\(p).net.2")
    }

    /// Inference MoE: softmax gate, top-k (not renormalized), plus the shared expert.
    private func moe(_ x: MLXArray, _ p: String) -> MLXArray {
        let B = x.dim(0), N = x.dim(1), D = x.dim(2)
        let flat = x.reshaped([B * N, D])
        let logits = lin(flat, "\(p).gate")
        let scores = softmax(logits, axis: -1)
        let order = argSort(scores, axis: -1)
        let topIdx = order[0..., (experts - topK)...]
        let topW = takeAlong(scores, topIdx, axis: -1)
        let shared = geluFF(flat, "\(p).shared_experts")
        if let routed = routedExperts[p] {
            let mixed = routed(flat, indices: topIdx, weights: topW, bits: bits, groupSize: groupSize)
            return (mixed + shared).reshaped([B, N, D])
        }

        // Legacy or custom checkpoints can mix projection layouts across experts.
        var routedW = zeros(like: scores)
        for slot in 0 ..< topK {
            routedW = putAlong(routedW, topIdx[0..., slot].reshaped([B * N, 1]),
                               values: topW[0..., slot].reshaped([B * N, 1]), axis: -1)
        }
        var mixed = zeros(like: flat)
        for e in 0 ..< experts {
            let out = geluFF(flat, "\(p).experts.\(e)")
            let weight = routedW[0..., e].reshaped([B * N, 1])
            mixed = mixed + out * weight
        }
        return (mixed + shared).reshaped([B, N, D])
    }

    private func block(_ x: MLXArray, _ cond: MLXArray, _ i: Int, skip: MLXArray?,
                       cachedKV: (k: MLXArray, v: MLXArray)? = nil) -> MLXArray {
        let p = "blocks.\(i)"
        var h = x
        if let skip {
            h = ln(lin(concatenated([skip, h], axis: -1), "\(p).skip_linear"), "\(p).skip_norm")
        }
        h = h + selfAttn(ln(h, "\(p).norm1"), "\(p).attn1")
        h = h + crossAttn(ln(h, "\(p).norm2"), cond, "\(p).attn2", cachedKV: cachedKV)
        let ffIn = ln(h, "\(p).norm3")
        if PlainDiTSchedule.usesMoE(layer: i, depth: depth, moeLayers: moeLayers) {
            h = h + moe(ffIn, "\(p).moe")
        } else {
            h = h + lin(Layers.geluErf(lin(ffIn, "\(p).mlp.fc1")), "\(p).mlp.fc2")
        }
        return h
    }

    public func callAsFunction(_ x: MLXArray, _ t: MLXArray, _ cond: MLXArray,
                               guidance: MLXArray? = nil,
                               cachedKV: [(k: MLXArray, v: MLXArray)]? = nil) -> MLXArray {
        _ = guidance
        let c = timeEmbed(t)
        var h = concatenated([c, lin(x, "x_embedder")], axis: 1)
        var skips: [MLXArray] = []
        for i in 0 ..< depth {
            let skipIn: MLXArray?
            switch PlainDiTSchedule.skip(layer: i, depth: depth) {
            case .pop: skipIn = skips.popLast()
            case .push, .midpoint: skipIn = nil
            }
            h = block(h, cond, i, skip: skipIn, cachedKV: cachedKV?[i])
            if PlainDiTSchedule.skip(layer: i, depth: depth) == .push { skips.append(h) }
        }
        h = ln(h, "final_layer.norm_final")
        h = h[0..., 1...]
        return lin(h, "final_layer.linear")
    }
}
