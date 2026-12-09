import CryptoKit
import Foundation
import MLX

/// Fuses the published SMD student adapter into Modelr2's full-precision 2.1 DiT.
public enum SMDShapeAdapter {
    public static let fileName = "smd-lora.safetensors"
    public static let byteCount: Int64 = 526_987_400
    public static let sha256 = "34b0a76befebebc1cda761e814aba56f6607f0f1e09d00c1df10227f7264b24f"
    public static let modelURL = URL(string:
        "https://huggingface.co/zjwfufu/SMD-Hunyuan3D-2.1-Shape/resolve/4dbc1aab4bdd85a86910f0aef311aabdafec6a70/lora/lora.safetensors"
    )!

    private static let replacementNames: Set<String> = [
        "final_layer.norm_final.weight",
        "final_layer.norm_final.bias",
    ]

    public static func validateFile(at url: URL) throws {
        let attributes = try url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
        guard attributes.isRegularFile == true, attributes.fileSize == Int(byteCount) else {
            throw AdapterError.invalidFile
        }

        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        var hash = SHA256()
        while let bytes = try file.read(upToCount: 1_048_576), !bytes.isEmpty {
            hash.update(data: bytes)
        }
        let actual = hash.finalize().map { String(format: "%02x", $0) }.joined()
        guard actual == sha256 else { throw AdapterError.invalidFile }
    }

    public static func fuse(weights: [String: MLXArray], adapterURL: URL) throws -> [String: MLXArray] {
        try validateFile(at: adapterURL)
        let adapter = try loadArrays(url: adapterURL)
        let suffix = ".lora_A.weight"
        let aNames = adapter.keys.filter { $0.hasSuffix(suffix) }.sorted()
        guard aNames.count == 306, adapter.count == 614 else {
            throw AdapterError.invalidFile
        }

        var fused = weights
        for name in aNames {
            let prefix = String(name.dropLast(suffix.count))
            let target = prefix + ".weight"
            guard let a = adapter[name], let b = adapter[prefix + ".lora_B.weight"],
                  let base = weights[target], a.ndim == 2, b.ndim == 2,
                  a.dim(0) == 128, b.dim(1) == 128,
                  base.shape == [b.dim(0), a.dim(1)],
                  base.dtype == .float16 || base.dtype == .bfloat16 || base.dtype == .float32 else {
                throw AdapterError.incompatibleTensor(target)
            }
            let value = mergeWeight(base: base, a: a, b: b)
            // Limit the live FP32 intermediates to one layer while fusing.
            eval(value)
            fused[target] = value
        }

        for name in replacementNames {
            guard let tensor = adapter[name], let base = weights[name], base.shape == tensor.shape else {
                throw AdapterError.incompatibleTensor(name)
            }
            fused[name] = tensor.asType(.bfloat16).asType(base.dtype)
        }
        return fused
    }

    static func mergeWeight(base: MLXArray, a: MLXArray, b: MLXArray) -> MLXArray {
        // The published rank and alpha are 128, so the B × A delta has scale 1.
        // Match the release's BF16 rounding of the base, delta and fused result.
        let delta = matmul(b.asType(.float32), a.asType(.float32)).asType(.bfloat16).asType(.float32)
        let roundedBase = base.asType(.bfloat16).asType(.float32)
        return (roundedBase + delta).asType(.bfloat16).asType(base.dtype)
    }

    private enum AdapterError: LocalizedError {
        case invalidFile
        case incompatibleTensor(String)

        var errorDescription: String? {
            switch self {
            case .invalidFile:
                "The SMD adapter file does not match the published weights. Download the adapter again."
            case .incompatibleTensor(let name):
                "The SMD adapter does not match the installed Hunyuan 2.1 weight \(name)."
            }
        }
    }
}
