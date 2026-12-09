import MLX

/// Each routed projection stores one matrix per expert. Grouping the token routes by
/// expert lets MLX reuse the selected matrix across rows without gathering its weights.
struct PlainRoutedExperts {
    private let expand: Projection
    private let contract: Projection

    init?(weights: [String: MLXArray], prefix: String, count: Int) {
        let experts = (0 ..< count).map { "\(prefix).experts.\($0)" }
        guard let expand = Projection(weights, experts.map { "\($0).net.0.proj" }),
              let contract = Projection(weights, experts.map { "\($0).net.2" }) else {
            return nil
        }
        self.expand = expand
        self.contract = contract
    }

    func callAsFunction(_ tokens: MLXArray, indices: MLXArray, weights: MLXArray,
                        bits: Int, groupSize: Int) -> MLXArray {
        let count = tokens.dim(0)
        let topK = indices.dim(1)
        let routes = indices.reshaped([-1])
        let order = argSort(routes, axis: 0)
        let sortedExperts = routes[order]
        let tokenNumbers = MLXArray(0 ..< count).reshaped([count, 1])
        let tokenByRoute = (tokenNumbers + zeros([1, topK], dtype: .int32)).reshaped([-1])
        // The sorted GPU kernel reads left-hand rows in order and uses
        // a.strides()[ndim - 2] as lda, so reshape (not expandDims) to guarantee
        // a non-zero stride equal to the hidden width.
        let width = tokens.dim(1)
        let sortedInputs = tokens[tokenByRoute[order]].reshaped([count * topK, 1, width])
        let expanded = expand(sortedInputs, sortedExperts, bits: bits, groupSize: groupSize)
        let output = contract(
            Layers.geluErf(expanded), sortedExperts, bits: bits, groupSize: groupSize
        )
        let unsorted = output[argSort(order, axis: 0)].reshaped([count, topK, -1])
        return (unsorted * weights.expandedDimensions(axis: -1)).sum(axis: 1)
    }

    private struct Projection {
        let weight: MLXArray
        let scales: MLXArray?
        let offsets: MLXArray?
        let bias: MLXArray?

        init?(_ source: [String: MLXArray], _ prefixes: [String]) {
            let weights = prefixes.compactMap { source["\($0).weight"] }
            let scales = prefixes.compactMap { source["\($0).weight.scales"] }
            let offsets = prefixes.compactMap { source["\($0).weight.biases"] }
            let biases = prefixes.compactMap { source["\($0).bias"] }
            guard weights.count == prefixes.count,
                  let first = weights.first,
                  weights.allSatisfy({ $0.shape == first.shape && $0.dtype == first.dtype }),
                  (scales.isEmpty && offsets.isEmpty) ||
                    (scales.count == weights.count && offsets.count == weights.count),
                  biases.isEmpty || biases.count == weights.count else {
                return nil
            }
            self.weight = stacked(weights)
            self.scales = scales.isEmpty ? nil : stacked(scales)
            self.offsets = offsets.isEmpty ? nil : stacked(offsets)
            self.bias = biases.isEmpty ? nil : stacked(biases)
        }

        func callAsFunction(_ input: MLXArray, _ experts: MLXArray,
                            bits: Int, groupSize: Int) -> MLXArray {
            var output: MLXArray
            if let scales, let offsets {
                output = gatherQuantizedMM(
                    input, weight, scales: scales, biases: offsets, rhsIndices: experts,
                    groupSize: groupSize, bits: bits, sortedIndices: true
                )
            } else {
                output = gatherMM(
                    input, weight.transposed(0, 2, 1), rhsIndices: experts, sortedIndices: true
                )
            }
            if let bias {
                output = output + bias[experts].expandedDimensions(axis: 1)
            }
            return output
        }
    }
}
