import Foundation
import MLX
import XCTest
@testable import Hy3DMLX

final class RoutedExpertsTests: XCTestCase {
    func testMatchesAllExpertsForDenseAndQuantizedWeights() throws {
        let useGPU = ProcessInfo.processInfo.environment["MODELR_TEST_GPU"] == "1"
        try Device.withDefaultDevice(useGPU ? .gpu : .cpu) {
            for quantize in [false, true] {
                try checkParity(quantize: quantize)
            }
        }
    }

    private func checkParity(quantize: Bool) throws {
        let prefix = "blocks.0.moe"
        let count = 80
        let width = 64
        let topK = 2
        let tokens = (sin(MLXArray(0 ..< count * width).asType(.float32) / 17)
                      .reshaped([count, width])) * 0.5
        let axes = MLXArray(0 ..< width * width).asType(.float32).reshaped([width, width])
        var source: [String: MLXArray] = [:]

        func setProjection(_ name: String, raw: MLXArray) {
            if quantize {
                let params = quantized(raw, groupSize: 64, bits: 4)
                source["\(name).weight"] = params.wq
                source["\(name).weight.scales"] = params.scales
                source["\(name).weight.biases"] = params.biases
            } else {
                source["\(name).weight"] = raw
            }
        }

        // Eight distinct experts and deliberately varying selections exercise
        // the sorted route batches and restoration to original token order.
        for e in 0 ..< 8 {
            let key = "\(prefix).experts.\(e)"
            setProjection("\(key).net.0.proj", raw: sin(axes / Float(17 + e)) * 0.08)
            setProjection("\(key).net.2", raw: cos(axes / Float(11 + e)) * 0.11)
            source["\(key).net.0.proj.bias"] = full([width], values: MLXArray(Float(e) / 20))
            source["\(key).net.2.bias"] = full([width], values: MLXArray(Float(e) / 60))
        }
        let routeList = (0 ..< count).flatMap { row in [row % 8, (row + 3) % 8] }
        let indices = MLXArray(routeList).reshaped([count, topK])
        let weightList: [Float] = (0 ..< count).flatMap { row in
            [0.13 + Float(row % 5) / 20, 0.27 - Float(row % 3) / 20]
        }
        let weights = MLXArray(weightList).reshaped([count, topK])
        let routed = try XCTUnwrap(PlainRoutedExperts(weights: source, prefix: prefix, count: 8))
        let actual = routed(tokens, indices: indices, weights: weights, bits: 4, groupSize: 64)

        func linear(_ input: MLXArray, _ name: String) throws -> MLXArray {
            let weight = try XCTUnwrap(source["\(name).weight"])
            let bias = source["\(name).bias"]
            if quantize {
                return Layers.qlinear(
                    input, weight, scales: try XCTUnwrap(source["\(name).weight.scales"]),
                    biases: try XCTUnwrap(source["\(name).weight.biases"]),
                    bias: bias, bits: 4, groupSize: 64
                )
            }
            return Layers.linear(input, weight, bias)
        }

        var expected = zeros(like: tokens)
        for e in 0 ..< 8 {
            let key = "\(prefix).experts.\(e)"
            let hidden = Layers.geluErf(try linear(tokens, "\(key).net.0.proj"))
            let output = try linear(hidden, "\(key).net.2")
            let coefficients = zip(routeList, weightList).map { $0.0 == e ? $0.1 : 0 }
            let perToken = MLXArray(coefficients).reshaped([count, topK]).sum(axis: 1, keepDims: true)
            expected = expected + output * perToken
        }
        XCTAssertEqual(actual.shape, expected.shape)
        XCTAssertLessThan(abs(actual - expected).max().item(Float.self), 0.0002,
                          "quantized weights: \(quantize)")
    }
}
