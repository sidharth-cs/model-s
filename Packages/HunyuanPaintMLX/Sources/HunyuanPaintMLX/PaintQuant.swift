import Foundation

/// Which paint tensors are safe to pack to 4-bit or 8-bit. UNet and DINOv2
/// linears qualify. Norms, embeddings, convolutions, and the VAE stay fp16 —
/// the VAE is a separate weight dict and is never passed through this check.
public enum PaintQuant {
    public static let groupSize = 64

    public static func shouldQuantizeLinear(key: String, rank: Int, inputDimension: Int,
                                            group: Int = groupSize) -> Bool {
        guard key.hasSuffix(".weight"), rank == 2, inputDimension > 0, inputDimension % group == 0 else {
            return false
        }
        if key.contains("norm") || key.contains("embeddings") || key.contains("layer_scale") {
            return false
        }
        return true
    }

    /// Sibling of an fp16 safetensors file, written after the first quantize so
    /// the next launch loads packed weights instead of unpacking fp16 into fp32.
    public static func quantizedSibling(fp16Path: String, bits: Int) -> String {
        let url = URL(fileURLWithPath: fp16Path)
        let stem = url.deletingPathExtension().lastPathComponent
        return url.deletingLastPathComponent()
            .appendingPathComponent("\(stem).q\(bits).safetensors").path
    }
}
