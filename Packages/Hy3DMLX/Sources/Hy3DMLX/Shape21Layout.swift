import Foundation

/// Maps the split Hugging Face bundle `dgrauet/hunyuan3d-2.1-mlx` onto the
/// single-checkpoint prefixes `ShapeGenerator` already understands.
public enum Shape21Layout {
    public static func storageKey(file: String, tensor: String) -> String? {
        switch file {
        case "dit.safetensors":
            let rest = tensor.hasPrefix("dit.") ? String(tensor.dropFirst(4)) : tensor
            return "model." + rest
        case "vae.safetensors":
            return tensor.hasPrefix("vae.") ? tensor : "vae." + tensor
        case "image_encoder.safetensors":
            let prefix = "image_encoder."
            let rest = tensor.hasPrefix(prefix) ? String(tensor.dropFirst(prefix.count)) : tensor
            return "conditioner.main_image_encoder.model." + rest
        default:
            return nil
        }
    }
}
