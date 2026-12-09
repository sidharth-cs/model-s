import Foundation
import MLX
import XCTest

/// Opt-in GPU matmul throughput probe: `RUN_LIVE_SMD_DIAG=1 ... -only-testing:Hy3DMLXTests/MatmulThroughput`
final class MatmulThroughput: XCTestCase {
    func testThroughput() {
        guard ProcessInfo.processInfo.environment["RUN_LIVE_SMD_DIAG"] == "1" else { return }
        let n = 4096
        for dt in [DType.float16, .bfloat16, .float32] {
            let a = MLXRandom.normal([n, n]).asType(dt), b = MLXRandom.normal([n, n]).asType(dt)
            eval(a, b)
            for _ in 0 ..< 3 { eval(matmul(a, b)) }
            let reps = 20, t = Date()
            for _ in 0 ..< reps { eval(matmul(a, b)) }
            let s = Date().timeIntervalSince(t)
            print("MATMUL \(dt) \(String(format: "%.1f", 2 * pow(Double(n), 3) * Double(reps) / s / 1e12)) TFLOPS")
        }
    }
}
