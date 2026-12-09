import Foundation

/// Which installed checkpoint a project should run, before the reducer ever
/// sees the request. An unset project follows the onboarding preference, then
/// the first installed slot. A saved slot that is missing does not silently
/// switch, and it does not open Settings when another slot of the same kind
/// is already installed.
enum ModelChoice {
    enum Decision: Equatable {
        /// `persist` is true when the project had no saved choice and the UI
        /// should write this slot so the toolbar matches the run.
        case run(ModelID, persist: Bool)
        /// `openManager` is true only when nothing of this kind is installed.
        case unavailable(message: String, openManager: Bool)
    }

    static func shape(storedRaw: String?, installed: Set<ModelID>, preferred: ModelID?) -> Decision {
        resolve(kind: .shape,
                explicit: storedRaw.map { ShapeModel(legacyRaw: $0).modelID },
                storedWasSet: storedRaw != nil,
                installed: installed,
                preferred: preferred,
                noun: "shape")
    }

    static func paint(storedRaw: String?, installed: Set<ModelID>, preferred: ModelID?) -> Decision {
        resolve(kind: .paint,
                explicit: storedRaw.map { PaintModel(legacyRaw: $0).modelID },
                storedWasSet: storedRaw != nil,
                installed: installed,
                preferred: preferred,
                noun: "paint")
    }

    /// The one model of `kind` in an onboarding selection, or nil when the
    /// user picked both or neither.
    static func singleSlot(in selection: Set<ModelID>, kind: EngineKind) -> ModelID? {
        let hits = ModelID.allCases.filter { $0.kind == kind && selection.contains($0) }
        return hits.count == 1 ? hits[0] : nil
    }

    private static func isReady(_ id: ModelID, installed: Set<ModelID>) -> Bool {
        guard installed.contains(id) else { return false }
        if let base = id.baseModel {
            return installed.contains(base)
        }
        return true
    }

    private static func resolve(kind: EngineKind, explicit: ModelID?, storedWasSet: Bool,
                                installed: Set<ModelID>, preferred: ModelID?,
                                noun: String) -> Decision {
        let slots = ModelID.allCases.filter { $0.kind == kind }
        if storedWasSet, let explicit, explicit.kind == kind {
            if isReady(explicit, installed: installed) {
                return .run(explicit, persist: false)
            }
            let other = slots.first(where: { $0 != explicit && isReady($0, installed: installed) })
            if installed.contains(explicit), let base = explicit.baseModel, !installed.contains(base) {
                if let other {
                    return .unavailable(
                        message: "\(label(explicit)) requires \(label(base)). Switch to \(label(other)) or install \(label(base)).",
                        openManager: false)
                }
                return .unavailable(
                    message: "\(label(explicit)) requires \(label(base)). Install \(label(base)) in Models.",
                    openManager: true)
            }
            if let other {
                return .unavailable(
                    message: "\(label(explicit)) \(noun) model isn't installed. Switch to \(label(other)) or install it.",
                    openManager: false)
            }
            return .unavailable(message: "No \(noun) model is installed.", openManager: true)
        }
        if let preferred, preferred.kind == kind, isReady(preferred, installed: installed) {
            return .run(preferred, persist: true)
        }
        if let first = slots.first(where: { isReady($0, installed: installed) }) {
            return .run(first, persist: true)
        }
        return .unavailable(message: "No \(noun) model is installed.", openManager: true)
    }

    private static func label(_ id: ModelID) -> String {
        switch id {
        case .shapeSmall: return ShapeModel.small.label
        case .shapeLarge: return ShapeModel.large.label
        case .shape21: return ShapeModel.v21.label
        case .shape21SMD: return ShapeModel.v21smd.label
        case .paintSmall: return PaintModel.small.label
        case .paintLarge: return PaintModel.large.label
        }
    }
}
