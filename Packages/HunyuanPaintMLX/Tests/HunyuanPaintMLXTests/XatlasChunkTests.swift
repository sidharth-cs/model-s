import XCTest
@testable import HunyuanPaintMLX

/// The shim splits big meshes into spatial chunks for parallel chart computation.
/// Every output corner must still point at the original vertex of the original face.
final class XatlasChunkTests: XCTestCase {
    func testChunkedUnwrapKeepsFaceOrderAndVertexMapping() throws {
        // 160x160 grid bent into a half-cylinder: 51,200 faces, enough for all 8 chunks.
        let n = 160
        var v: [Float] = [], f: [UInt32] = []
        for j in 0...n { for i in 0...n {
            let a = Float(i) / Float(n) * .pi
            v += [cos(a), Float(j) / Float(n) * 2, sin(a)]
        } }
        for j in 0..<n { for i in 0..<n {
            let p = UInt32(j * (n + 1) + i), q = p + UInt32(n + 1)
            f += [p, p + 1, q, p + 1, q + 1, q]
        } }
        let faceCount = f.count / 3
        let uw = try XCTUnwrap(xatlasUnwrap(vertices: v, vertexCount: v.count / 3, faces: f, faceCount: faceCount))
        XCTAssertEqual(uw.indices.count, f.count)
        for c in 0..<f.count {
            XCTAssertEqual(uw.vmapping[Int(uw.indices[c])], f[c], "corner \(c) remapped to the wrong vertex")
        }
        XCTAssertTrue(uw.uvs.allSatisfy { $0 >= 0 && $0 <= 1 })
    }
}
