import Foundation

/// Fixed 4-step student schedule published by `zjwfufu/SMD-Hunyuan3D-2.1-Shape`.
/// Maps each student sigma onto Hunyuan's native embedding time (`1 - sigma`)
/// and positive Euler step size (`sigma - nextSigma`).
public enum SMDShapeSchedule {
    public struct Step: Equatable, Sendable {
        public let time: Float
        public let stepSize: Float

        public init(time: Float, stepSize: Float) {
            self.time = time
            self.stepSize = stepSize
        }
    }

    public static let sigmas: [Float] = [0.999, 0.75, 0.5, 0.25, 0]

    public static var initialNoiseScale: Float { sigmas[0] }

    public static let steps: [Step] = zip(sigmas, sigmas.dropFirst()).map { sigma, nextSigma in
        Step(time: 1 - sigma, stepSize: sigma - nextSigma)
    }
}
