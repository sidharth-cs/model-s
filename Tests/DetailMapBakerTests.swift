import Foundation
import simd
import XCTest

final class DetailMapBakerTests: XCTestCase {
    func testBakeProducesValidNormalAndAOPNGsAndGLBExportEmbedsThem() throws {
        // Simple unit quad in XY plane (2 triangles) as both high-poly and low-poly.
        let verts: [Float] = [
            -1, -1, 0,
             1, -1, 0,
             1,  1, 0,
            -1,  1, 0,
        ]
        let normals: [Float] = [
            0, 0, 1,
            0, 0, 1,
            0, 0, 1,
            0, 0, 1,
        ]
        let uvs: [Float] = [
            0.1, 0.1,
            0.9, 0.1,
            0.9, 0.9,
            0.1, 0.9,
        ]
        let faces: [UInt32] = [0, 1, 2, 0, 2, 3]

        let result = try XCTUnwrap(DetailMapBaker.bake(
            highVerts: verts, highNormals: normals, highFaces: faces,
            lowVerts: verts, lowFaces: faces, lowUVs: uvs,
            resolution: 32, aoSamples: 8
        ))
        // PNG magic bytes: 89 50 4E 47
        XCTAssertEqual(Array(result.normalPNG.prefix(4)), [0x89, 0x50, 0x4E, 0x47])
        XCTAssertEqual(Array(result.aoPNG.prefix(4)), [0x89, 0x50, 0x4E, 0x47])

        // Verify MeshExporter.encodeGLB embeds normalTexture + occlusionTexture when present.
        func rawData<T>(_ array: [T]) -> Data {
            array.withUnsafeBytes { Data($0) }
        }
        let meshData = MeshExporter.MeshData(
            vertCount: 4, faceCount: 2,
            verts: verts, normals: normals, uvs: uvs, indices: faces,
            rawVerts: rawData(verts), rawNormals: rawData(normals),
            rawUVs: rawData(uvs), rawFaces: rawData(faces),
            texturePNG: result.aoPNG,
            metallicRoughnessPNG: nil,
            normalPNG: result.normalPNG,
            aoPNG: result.aoPNG
        )
        let glb = MeshExporter.encodeGLB(meshData)
        XCTAssertGreaterThan(glb.count, 100)
        // Parse JSON chunk out of GLB (bytes 12..<20 are chunkLen + chunkType).
        let jsonLen = Int(glb.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 12, as: UInt32.self) })
        let jsonData = glb.subdata(in: 20 ..< (20 + jsonLen))
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: jsonData) as? [String: Any])
        let materials = try XCTUnwrap(json["materials"] as? [[String: Any]])
        let mat = try XCTUnwrap(materials.first)
        XCTAssertNotNil(mat["normalTexture"], "GLB material should embed normalTexture")
        XCTAssertNotNil(mat["occlusionTexture"], "GLB material should embed occlusionTexture")
        let images = try XCTUnwrap(json["images"] as? [[String: Any]])
        XCTAssertEqual(images.count, 3) // baseColor + normal + occlusion
    }

    func testReorientedNormalBlendAndTaubinSmoothAnd768Preset() {
        let flat = SIMD3<Float>(0, 0, 1)
        let tilted = simd_normalize(SIMD3<Float>(0.3, -0.2, 0.9))
        let b1 = DetailMapBaker.reorientedNormalBlend(base: flat, detail: tilted)
        let b2 = DetailMapBaker.reorientedNormalBlend(base: tilted, detail: flat)
        XCTAssertLessThan(simd_distance(b1, tilted), 1e-4)
        XCTAssertLessThan(simd_distance(b2, tilted), 1e-4)

        // Open 3x3 grid mesh with a bumped center vertex: boundary stays pinned, center smooths.
        var pos: [SIMD3<Float>] = []
        for y in 0..<3 {
            for x in 0..<3 {
                let z: Float = (x == 1 && y == 1) ? 0.2 : 0.0
                pos.append(SIMD3<Float>(Float(x), Float(y), z))
            }
        }
        var faces: [SIMD3<UInt32>] = []
        for y in 0..<2 {
            for x in 0..<2 {
                let a = UInt32(y * 3 + x), b = a + 1, c = a + 3, d = a + 4
                faces.append(SIMD3<UInt32>(a, b, d))
                faces.append(SIMD3<UInt32>(a, d, c))
            }
        }
        let smoothed = MeshDecimator.taubinSmooth(positions: pos, faces: faces, iterations: 2)
        XCTAssertEqual(smoothed.count, pos.count)
        XCTAssertEqual(smoothed[0], pos[0], "open boundary vertex must remain pinned")
        XCTAssertLessThan(smoothed[4].z, pos[4].z, "interior spike should smooth down")
        XCTAssertTrue(smoothed.allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite })

        // 90° fold through the middle row: the crease vertex (1,1,0) stays put.
        var fold = pos.map { SIMD3<Float>($0.x, $0.y, 0) }
        for x in 0..<3 { fold[6 + x] = SIMD3<Float>(Float(x), 1, 1) }
        let folded = MeshDecimator.taubinSmooth(positions: fold, faces: faces, iterations: 2)
        XCTAssertEqual(folded[4], fold[4], "crease vertex must stay pinned")

        XCTAssertEqual(PaintQuality.max.res, 768)
    }

    func testFloatingIslandRemovalAndNormalizeGround() {
        // Main 100-triangle strip + 1 detached floating speck (1% threshold drops the 1-tri speck).
        var pos: [SIMD3<Float>] = []
        var faces: [SIMD3<UInt32>] = []
        for i in 0...100 {
            pos.append(SIMD3<Float>(Float(i), 0, 0))
            pos.append(SIMD3<Float>(Float(i), 1, 0))
        }
        for i in 0..<100 {
            let a = UInt32(i * 2), b = a + 1, c = a + 2, d = a + 3
            faces.append(SIMD3<UInt32>(a, b, c))
            faces.append(SIMD3<UInt32>(b, d, c))
        }
        // Add 1 detached speck triangle far away.
        let base = UInt32(pos.count)
        pos.append(SIMD3<Float>(50, 50, 50))
        pos.append(SIMD3<Float>(51, 50, 50))
        pos.append(SIMD3<Float>(50, 51, 50))
        faces.append(SIMD3<UInt32>(base, base + 1, base + 2))

        let cleaned = MeshDecimator.removeFloatingIslands(positions: pos, faces: faces, minFaceFraction: 0.01)
        XCTAssertEqual(cleaned.faces.count, 200, "1-triangle detached speck should be removed")
        XCTAssertEqual(cleaned.positions.count, pos.count - 3)

        // Normalize & ground an off-center box [2..6, 3..5, -4..-2] (max extent = 4).
        let rawV: [Float] = [2, 3, -4, 6, 3, -4, 6, 5, -2]
        let rawN: [Float] = [0, 0, 1, 0, 0, 1, 0, 0, 1]
        let rawF: [UInt32] = [0, 1, 2]
        let md = MeshExporter.MeshData(
            vertCount: 3, faceCount: 1,
            verts: rawV, normals: rawN, uvs: nil, indices: rawF,
            rawVerts: rawV.withUnsafeBytes { Data($0) },
            rawNormals: rawN.withUnsafeBytes { Data($0) },
            rawUVs: nil,
            rawFaces: rawF.withUnsafeBytes { Data($0) },
            texturePNG: nil, metallicRoughnessPNG: nil, normalPNG: nil, aoPNG: nil
        )
        let norm = MeshExporter.normalizeAndGround(md)
        var minY = Float.greatestFiniteMagnitude, maxY = -Float.greatestFiniteMagnitude
        var minX = Float.greatestFiniteMagnitude, maxX = -Float.greatestFiniteMagnitude
        for i in 0..<norm.vertCount {
            minX = min(minX, norm.verts[i * 3]); maxX = max(maxX, norm.verts[i * 3])
            minY = min(minY, norm.verts[i * 3 + 1]); maxY = max(maxY, norm.verts[i * 3 + 1])
        }
        XCTAssertEqual(minY, 0.0, accuracy: 1e-5, "bottom must rest on Y = 0")
        XCTAssertEqual((minX + maxX) * 0.5, 0.0, accuracy: 1e-5, "X must be centered at 0")
        XCTAssertEqual(maxX - minX, 1.0, accuracy: 1e-5, "largest extent must normalize to 1.0")
    }

    func testImageDelighterProducesValidImage() throws {
        let w = 32, h = 32
        var rgba = [UInt8](repeating: 255, count: w * h * 4)
        for y in 0..<h {
            for x in 0..<w {
                let i = (y * w + x) * 4
                rgba[i] = UInt8(x * 7)
                rgba[i + 1] = UInt8(y * 7)
                rgba[i + 2] = 128
                rgba[i + 3] = 255
            }
        }
        let data = Data(rgba)
        let provider = try XCTUnwrap(CGDataProvider(data: data as CFData))
        let cg = try XCTUnwrap(CGImage(
            width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let delighted = try XCTUnwrap(ImageDelighter.delight(cgImage: cg, strength: 0.65))
        XCTAssertEqual(delighted.width, w)
        XCTAssertEqual(delighted.height, h)
    }
}
