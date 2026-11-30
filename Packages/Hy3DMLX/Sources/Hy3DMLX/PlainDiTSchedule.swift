import Foundation

/// Which HunYuanDiTPlain blocks push a skip, pop one, or sit on the midpoint,
/// and which of the last blocks replace the MLP with MoE.
/// Matches `HunYuanDiTPlain.forward`: `layer <= depth/2` has no skip input,
/// `layer < depth/2` records a skip, and `depth - layer <= num_moe_layers` is MoE.
public enum PlainDiTSchedule {
    public enum Skip: Equatable {
        case push
        case pop
        case midpoint
    }

    public static func skip(layer: Int, depth: Int) -> Skip {
        let half = depth / 2
        if layer > half { return .pop }
        if layer < half { return .push }
        return .midpoint
    }

    public static func usesMoE(layer: Int, depth: Int, moeLayers: Int) -> Bool {
        depth - layer <= moeLayers
    }
}
