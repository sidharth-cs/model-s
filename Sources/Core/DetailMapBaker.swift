import CoreGraphics
import Foundation
import ImageIO
import simd
import UniformTypeIdentifiers

/// Bakes tangent-space Normal and Ambient Occlusion (AO) maps from a high-poly
/// shape mesh onto a decimated, UV-unwrapped low-poly mesh.
enum DetailMapBaker {
    struct BakeResult {
        let normalPNG: Data
        let aoPNG: Data
    }

    /// Convenience entry point for PaintEngine: loads the high-poly `.mesh` file,
    /// bakes tangent-space normal + AO maps onto the low-poly unwrapped mesh, and
    /// writes both PNGs. Non-throwing / returns false on invalid input.
    @discardableResult
    static func bakeToFiles(highPolyURL: URL,
                            lowVerts: [Float], lowFaces: [UInt32], lowUVs: [Float],
                            albedoPNG: Data? = nil,
                            resolution: Int,
                            normalURL: URL, aoURL: URL) -> Bool {
        guard let high = loadShapeMesh(highPolyURL) else { return false }
        guard let result = bake(
            highVerts: high.verts, highNormals: high.normals, highFaces: high.faces,
            lowVerts: lowVerts, lowFaces: lowFaces, lowUVs: lowUVs,
            albedoPNG: albedoPNG,
            resolution: resolution
        ) else { return false }
        do {
            try result.normalPNG.write(to: normalURL, options: .atomic)
            try result.aoPNG.write(to: aoURL, options: .atomic)
            return true
        } catch {
            try? FileManager.default.removeItem(at: normalURL)
            try? FileManager.default.removeItem(at: aoURL)
            return false
        }
    }

    static func bake(highVerts: [Float], highNormals: [Float], highFaces: [UInt32],
                     lowVerts: [Float], lowFaces: [UInt32], lowUVs: [Float],
                     albedoPNG: Data? = nil,
                     microNormalStrength: Float = 0.35,
                     resolution: Int, aoSamples: Int = 12) -> BakeResult? {
        let hVertCount = highVerts.count / 3
        let hFaceCount = highFaces.count / 3
        let lVertCount = lowVerts.count / 3
        let lFaceCount = lowFaces.count / 3
        guard hVertCount > 0, hFaceCount > 0, lVertCount > 0, lFaceCount > 0,
              lowUVs.count >= lVertCount * 2, resolution >= 16 else { return nil }

        // 1. Unpack high-poly geometry & build uniform 3D spatial grid.
        var hPos = [SIMD3<Float>](repeating: .zero, count: hVertCount)
        var hNrm = [SIMD3<Float>](repeating: SIMD3<Float>(0, 0, 1), count: hVertCount)
        var bmin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var bmax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for i in 0..<hVertCount {
            let p = SIMD3<Float>(highVerts[i*3], highVerts[i*3+1], highVerts[i*3+2])
            hPos[i] = p
            bmin = simd_min(bmin, p)
            bmax = simd_max(bmax, p)
            if highNormals.count >= hVertCount * 3 {
                let n = SIMD3<Float>(highNormals[i*3], highNormals[i*3+1], highNormals[i*3+2])
                let l = simd_length(n)
                hNrm[i] = l > 1e-12 ? n / l : SIMD3<Float>(0, 0, 1)
            }
        }
        let extent = simd_max(bmax - bmin, SIMD3<Float>(repeating: 1e-4))
        let diag = simd_length(extent)
        let gridDim = 24
        let grid = SpatialGrid(verts: hPos, faces: highFaces, faceCount: hFaceCount,
                               bmin: bmin - extent * 0.02, bmax: bmax + extent * 0.02, dim: gridDim)

        // 2. Compute low-poly smooth normals & tangent frames (T, B, N).
        var lPos = [SIMD3<Float>](repeating: .zero, count: lVertCount)
        var lUV = [SIMD2<Float>](repeating: .zero, count: lVertCount)
        for i in 0..<lVertCount {
            lPos[i] = SIMD3<Float>(lowVerts[i*3], lowVerts[i*3+1], lowVerts[i*3+2])
            lUV[i] = SIMD2<Float>(lowUVs[i*2], lowUVs[i*2+1])
        }
        let (lNrm, lTan, lBit) = computeTangentBasis(pos: lPos, uv: lUV, faces: lowFaces, faceCount: lFaceCount)

        // 3. Rasterize low-poly UV triangles to collect covered texels (pos, N, T, B).
        let W = resolution, H = resolution
        let total = W * H
        var covered = [Bool](repeating: false, count: total)
        var texPos = [SIMD3<Float>](repeating: .zero, count: total)
        var texN = [SIMD3<Float>](repeating: SIMD3<Float>(0, 0, 1), count: total)
        var texT = [SIMD3<Float>](repeating: SIMD3<Float>(1, 0, 0), count: total)
        var texB = [SIMD3<Float>](repeating: SIMD3<Float>(0, 1, 0), count: total)

        let wf = Float(W), hf = Float(H)
        for f in 0..<lFaceCount {
            let i0 = Int(lowFaces[f*3]), i1 = Int(lowFaces[f*3+1]), i2 = Int(lowFaces[f*3+2])
            guard i0 < lVertCount, i1 < lVertCount, i2 < lVertCount else { continue }
            let uv0 = SIMD2<Float>(lUV[i0].x * wf, lUV[i0].y * hf)
            let uv1 = SIMD2<Float>(lUV[i1].x * wf, lUV[i1].y * hf)
            let uv2 = SIMD2<Float>(lUV[i2].x * wf, lUV[i2].y * hf)

            let e1 = uv1 - uv0, e2 = uv2 - uv0
            let area = e1.x * e2.y - e1.y * e2.x
            if abs(area) < 1e-8 { continue }
            let invArea = 1.0 / area

            let x0 = max(0, Int(floor(min(uv0.x, min(uv1.x, uv2.x)))))
            let x1 = min(W - 1, Int(ceil(max(uv0.x, max(uv1.x, uv2.x)))))
            let y0 = max(0, Int(floor(min(uv0.y, min(uv1.y, uv2.y)))))
            let y1 = min(H - 1, Int(ceil(max(uv0.y, max(uv1.y, uv2.y)))))
            if x0 > x1 || y0 > y1 { continue }

            for py in y0...y1 {
                let sy = Float(py) + 0.5
                for px in x0...x1 {
                    let sx = Float(px) + 0.5
                    let d = SIMD2<Float>(sx - uv0.x, sy - uv0.y)
                    let u = (d.x * e2.y - d.y * e2.x) * invArea
                    let v = (e1.x * d.y - e1.y * d.x) * invArea
                    let w = 1 - u - v
                    if w < -1e-4 || u < -1e-4 || v < -1e-4 { continue }
                    let idx = py * W + px
                    covered[idx] = true
                    texPos[idx] = lPos[i0] * w + lPos[i1] * u + lPos[i2] * v
                    texN[idx] = safeNormalize(lNrm[i0] * w + lNrm[i1] * u + lNrm[i2] * v, fallback: SIMD3<Float>(0, 0, 1))
                    texT[idx] = safeNormalize(lTan[i0] * w + lTan[i1] * u + lTan[i2] * v, fallback: SIMD3<Float>(1, 0, 0))
                    texB[idx] = safeNormalize(lBit[i0] * w + lBit[i1] * u + lBit[i2] * v, fallback: SIMD3<Float>(0, 1, 0))
                }
            }
        }

        // 4. Parallel per-row projection (high-poly closest normal + optional albedo micro-normal RNM + hemisphere AO).
        let albedoLuma = albedoPNG.flatMap { decodeLuminance(pngData: $0, width: W, height: H) }
        var normalRGB = [UInt8](repeating: 0, count: total * 3)
        var aoRGB = [UInt8](repeating: 255, count: total * 3)
        for i in 0..<total {
            normalRGB[i*3] = 128
            normalRGB[i*3 + 1] = 128
            normalRGB[i*3 + 2] = 255
        }

        let hemiDirs = cosineHemisphereDirections(count: max(aoSamples, 4))
        let gpuHemiDirs = cosineHemisphereDirections(count: 64)
        let aoRadius = diag * 0.14
        let rayBias = diag * 0.0015

        // Try 64-ray Metal GPU compute first (<0.2s); fall back to multi-core CPU if unavailable.
        let gpuRan = DetailMapBakerGPU.bake(
            hPos: hPos, hNrm: hNrm, hFaces: highFaces,
            gridOffsets: grid.offsets, gridTriList: grid.triList, gridDim: grid.dim,
            bmin: grid.bmin, cellSize: grid.cellSize, invCell: grid.invCell,
            texPos: texPos, texN: texN, texT: texT, texB: texB,
            covered: covered, albedoLuma: albedoLuma, microStrength: microNormalStrength,
            hemiDirs: gpuHemiDirs, aoRadius: aoRadius, rayBias: rayBias,
            width: W, height: H, normalRGB: &normalRGB, aoRGB: &aoRGB
        )
        if !gpuRan {
        normalRGB.withUnsafeMutableBufferPointer { nBuf in
            aoRGB.withUnsafeMutableBufferPointer { aoBuf in
                let nPtr = nBuf.baseAddress!
                let aoPtr = aoBuf.baseAddress!
                DispatchQueue.concurrentPerform(iterations: H) { py in
                    let rowBase = py * W
                    let ym = max(0, py - 1), yp = min(H - 1, py + 1)
                    for px in 0..<W {
                        let idx = rowBase + px
                        guard covered[idx] else { continue }
                        let p = texPos[idx]
                        let nLow = texN[idx]
                        let tLow = texT[idx]
                        let bLow = texB[idx]

                        let nHigh = grid.closestNormal(point: p, verts: hPos, normals: hNrm, faces: highFaces) ?? nLow
                        // Tangent-space normal encoding (OpenGL/glTF: +X right, +Y up, +Z out).
                        var ts = safeNormalize(
                            SIMD3<Float>(simd_dot(nHigh, tLow), simd_dot(nHigh, bLow), max(simd_dot(nHigh, nLow), 0.05)),
                            fallback: SIMD3<Float>(0, 0, 1)
                        )
                        // Reoriented Normal Mapping (RNM) blending of Scharr albedo micro-relief.
                        if let luma = albedoLuma, microNormalStrength > 0 {
                            let xm = max(0, px - 1), xp = min(W - 1, px + 1)
                            let tl = luma[ym * W + xm], tc = luma[ym * W + px], tr = luma[ym * W + xp]
                            let ml = luma[py * W + xm],                         mr = luma[py * W + xp]
                            let bl = luma[yp * W + xm], bc = luma[yp * W + px], br = luma[yp * W + xp]
                            let gx = (3 * (tr - tl) + 10 * (mr - ml) + 3 * (br - bl)) * (1.0 / 16.0)
                            let gy = (3 * (bl - tl) + 10 * (bc - tc) + 3 * (br - tr)) * (1.0 / 16.0)
                            let detail = safeNormalize(
                                SIMD3<Float>(-gx * microNormalStrength, gy * microNormalStrength, 1.0),
                                fallback: SIMD3<Float>(0, 0, 1)
                            )
                            ts = reorientedNormalBlend(base: ts, detail: detail)
                        }
                        nPtr[idx * 3 + 0] = UInt8(min(max((ts.x * 0.5 + 0.5) * 255.0 + 0.5, 0), 255))
                        nPtr[idx * 3 + 1] = UInt8(min(max((ts.y * 0.5 + 0.5) * 255.0 + 0.5, 0), 255))
                        nPtr[idx * 3 + 2] = UInt8(min(max((ts.z * 0.5 + 0.5) * 255.0 + 0.5, 0), 255))

                        // Fast hemisphere AO against high-poly surface.
                        let aoBaseN = nHigh
                        let up = abs(aoBaseN.y) < 0.9 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
                        let aoT = safeNormalize(simd_cross(up, aoBaseN), fallback: SIMD3<Float>(1, 0, 0))
                        let aoB = simd_cross(aoBaseN, aoT)
                        let origin = p + aoBaseN * rayBias
                        var unoccluded: Float = 0
                        for d in hemiDirs {
                            let dir = aoT * d.x + aoB * d.y + aoBaseN * d.z
                            if !grid.rayOccluded(origin: origin, dir: dir, maxDist: aoRadius,
                                                 verts: hPos, faces: highFaces) {
                                unoccluded += 1
                            }
                        }
                        let aoVal = UInt8(min(max((unoccluded / Float(hemiDirs.count)) * 255.0 + 0.5, 0), 255))
                        aoPtr[idx * 3 + 0] = aoVal
                        aoPtr[idx * 3 + 1] = aoVal
                        aoPtr[idx * 3 + 2] = aoVal
                    }
                }
            }
        }
        }

        // 5. Seam padding (8-pixel dilation so mipmaps don't bleed flat/black borders).
        dilateRGB(rgb: &normalRGB, covered: covered, width: W, height: H, iterations: 8)
        dilateRGB(rgb: &aoRGB, covered: covered, width: W, height: H, iterations: 8)

        guard let normalPNG = encodePNG(rgb: normalRGB, width: W, height: H),
              let aoPNG = encodePNG(rgb: aoRGB, width: W, height: H) else { return nil }
        return BakeResult(normalPNG: normalPNG, aoPNG: aoPNG)
    }

    // MARK: - Helpers

    private static func safeNormalize(_ v: SIMD3<Float>, fallback: SIMD3<Float>) -> SIMD3<Float> {
        let l = simd_length(v)
        return l > 1e-10 ? v / l : fallback
    }

    /// Reoriented Normal Mapping (RNM) — blends a micro-detail tangent-space normal
    /// onto a base geometric tangent-space normal without flattening curvature.
    static func reorientedNormalBlend(base n1: SIMD3<Float>, detail n2: SIMD3<Float>) -> SIMD3<Float> {
        let t = SIMD3<Float>(n1.x, n1.y, n1.z + 1.0)
        let u = SIMD3<Float>(-n2.x, -n2.y, n2.z)
        return safeNormalize(t * simd_dot(t, u) - u * t.z, fallback: n1)
    }

    /// Decode a PNG into a normalized `[0, 1]` luminance grid at `width × height`.
    private static func decodeLuminance(pngData: Data, width: Int, height: Int) -> [Float]? {
        guard let src = CGImageSourceCreateWithData(pngData as CFData, nil),
              let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        guard let ctx = CGContext(data: &rgba, width: width, height: height,
                                  bitsPerComponent: 8, bytesPerRow: width * 4,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        ctx.interpolationQuality = .high
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: width, height: height))
        var luma = [Float](repeating: 0, count: width * height)
        let scale: Float = 1.0 / 255.0
        for i in 0..<(width * height) {
            let r = Float(rgba[i*4]) * scale
            let g = Float(rgba[i*4 + 1]) * scale
            let b = Float(rgba[i*4 + 2]) * scale
            luma[i] = 0.299 * r + 0.587 * g + 0.114 * b
        }
        return luma
    }

    private static func computeTangentBasis(pos: [SIMD3<Float>], uv: [SIMD2<Float>],
                                            faces: [UInt32], faceCount: Int)
        -> ([SIMD3<Float>], [SIMD3<Float>], [SIMD3<Float>]) {
        let n = pos.count
        var nrm = [SIMD3<Float>](repeating: .zero, count: n)
        var tan = [SIMD3<Float>](repeating: .zero, count: n)
        var bit = [SIMD3<Float>](repeating: .zero, count: n)
        for f in 0..<faceCount {
            let i0 = Int(faces[f*3]), i1 = Int(faces[f*3+1]), i2 = Int(faces[f*3+2])
            guard i0 < n, i1 < n, i2 < n else { continue }
            let e1 = pos[i1] - pos[i0], e2 = pos[i2] - pos[i0]
            let fn = simd_cross(e1, e2)
            nrm[i0] += fn; nrm[i1] += fn; nrm[i2] += fn

            let d1 = uv[i1] - uv[i0], d2 = uv[i2] - uv[i0]
            let det = d1.x * d2.y - d1.y * d2.x
            if abs(det) > 1e-10 {
                let r = 1.0 / det
                let t = (e1 * d2.y - e2 * d1.y) * r
                let b = (e2 * d1.x - e1 * d2.x) * r
                tan[i0] += t; tan[i1] += t; tan[i2] += t
                bit[i0] += b; bit[i1] += b; bit[i2] += b
            }
        }
        for i in 0..<n {
            let ni = safeNormalize(nrm[i], fallback: SIMD3<Float>(0, 0, 1))
            nrm[i] = ni
            let rawT = tan[i] - ni * simd_dot(ni, tan[i])
            let ti: SIMD3<Float>
            if simd_length_squared(rawT) > 1e-10 {
                ti = simd_normalize(rawT)
            } else {
                let up = abs(ni.y) < 0.9 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
                ti = safeNormalize(simd_cross(up, ni), fallback: SIMD3<Float>(1, 0, 0))
            }
            tan[i] = ti
            let handed = simd_dot(simd_cross(ni, ti), bit[i]) < 0 ? Float(-1) : Float(1)
            bit[i] = simd_cross(ni, ti) * handed
        }
        return (nrm, tan, bit)
    }

    private static func cosineHemisphereDirections(count: Int) -> [SIMD3<Float>] {
        let goldenAngle: Float = 2.3999632297
        return (0..<count).map { i in
            let r2 = (Float(i) + 0.5) / Float(count)
            let r = sqrt(r2)
            let theta = Float(i) * goldenAngle
            let z = sqrt(max(1 - r2, 0.01))
            return SIMD3<Float>(r * cos(theta), r * sin(theta), z)
        }
    }

    private static func dilateRGB(rgb: inout [UInt8], covered: [Bool], width: Int, height: Int, iterations: Int) {
        var mask = covered
        var nextRGB = rgb
        var nextMask = mask
        let offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)]
        for _ in 0..<iterations {
            var changed = false
            for y in 0..<height {
                for x in 0..<width {
                    let idx = y * width + x
                    if mask[idx] { continue }
                    var sr = 0, sg = 0, sb = 0, c = 0
                    for (dx, dy) in offsets {
                        let nx = x + dx, ny = y + dy
                        if nx >= 0, nx < width, ny >= 0, ny < height {
                            let nidx = ny * width + nx
                            if mask[nidx] {
                                sr += Int(rgb[nidx * 3])
                                sg += Int(rgb[nidx * 3 + 1])
                                sb += Int(rgb[nidx * 3 + 2])
                                c += 1
                            }
                        }
                    }
                    if c > 0 {
                        nextRGB[idx * 3] = UInt8(sr / c)
                        nextRGB[idx * 3 + 1] = UInt8(sg / c)
                        nextRGB[idx * 3 + 2] = UInt8(sb / c)
                        nextMask[idx] = true
                        changed = true
                    }
                }
            }
            rgb = nextRGB
            mask = nextMask
            if !changed { break }
        }
    }

    private static func encodePNG(rgb: [UInt8], width: Int, height: Int) -> Data? {
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        for i in 0..<(width * height) {
            rgba[i*4] = rgb[i*3]
            rgba[i*4 + 1] = rgb[i*3 + 1]
            rgba[i*4 + 2] = rgb[i*3 + 2]
        }
        let data = Data(rgba)
        guard let provider = CGDataProvider(data: data as CFData),
              let cg = CGImage(
                width: width, height: height,
                bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
              ) else { return nil }
        let out = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil) else {
            return nil
        }
        CGImageDestinationAddImage(dest, cg, nil)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return out as Data
    }

    private static func loadShapeMesh(_ url: URL) -> (verts: [Float], normals: [Float], faces: [UInt32])? {
        guard let data = try? Data(contentsOf: url), data.count >= 8 else { return nil }
        let n = Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 0, as: Int32.self) })
        let m = Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: Int32.self) })
        guard n > 0, m > 0 else { return nil }
        let vBytes = n * 12, nBytes = n * 12, fBytes = m * 12
        guard data.count >= 8 + vBytes + nBytes + fBytes else { return nil }
        var verts = [Float](repeating: 0, count: n * 3)
        var normals = [Float](repeating: 0, count: n * 3)
        var faces = [UInt32](repeating: 0, count: m * 3)
        data.withUnsafeBytes { raw in
            let base = raw.baseAddress!
            verts.withUnsafeMutableBytes { memcpy($0.baseAddress!, base + 8, vBytes) }
            normals.withUnsafeMutableBytes { memcpy($0.baseAddress!, base + 8 + vBytes, nBytes) }
            faces.withUnsafeMutableBytes { memcpy($0.baseAddress!, base + 8 + vBytes + nBytes, fBytes) }
        }
        return (verts, normals, faces)
    }

    // MARK: - Uniform 3D Spatial Grid for Closest-Point + Ray-Occlusion

    private final class SpatialGrid: @unchecked Sendable {
        let bmin: SIMD3<Float>
        let cellSize: SIMD3<Float>
        let invCell: SIMD3<Float>
        let dim: Int
        let offsets: [Int]
        let triList: [Int32]

        init(verts: [SIMD3<Float>], faces: [UInt32], faceCount: Int,
             bmin: SIMD3<Float>, bmax: SIMD3<Float>, dim: Int) {
            self.bmin = bmin
            self.dim = dim
            let ext = simd_max(bmax - bmin, SIMD3<Float>(repeating: 1e-4))
            let cellSize = ext / Float(dim)
            let invCell = 1.0 / cellSize
            self.cellSize = cellSize
            self.invCell = invCell
            let totalCells = dim * dim * dim

            @inline(__always) func coord(_ p: SIMD3<Float>) -> SIMD3<Int> {
                let rel = (p - bmin) * invCell
                return SIMD3<Int>(
                    min(max(Int(floor(rel.x)), 0), dim - 1),
                    min(max(Int(floor(rel.y)), 0), dim - 1),
                    min(max(Int(floor(rel.z)), 0), dim - 1)
                )
            }

            var counts = [Int](repeating: 0, count: totalCells)
            let vCount = verts.count
            for f in 0..<faceCount {
                let i0 = Int(faces[f*3]), i1 = Int(faces[f*3+1]), i2 = Int(faces[f*3+2])
                guard i0 < vCount, i1 < vCount, i2 < vCount else { continue }
                let mn = simd_min(verts[i0], simd_min(verts[i1], verts[i2]))
                let mx = simd_max(verts[i0], simd_max(verts[i1], verts[i2]))
                let c0 = coord(mn), c1 = coord(mx)
                for z in c0.z...c1.z {
                    for y in c0.y...c1.y {
                        for x in c0.x...c1.x {
                            counts[(z * dim + y) * dim + x] += 1
                        }
                    }
                }
            }
            var offsets = [Int](repeating: 0, count: totalCells + 1)
            for i in 0..<totalCells { offsets[i + 1] = offsets[i] + counts[i] }
            var cursor = offsets
            var list = [Int32](repeating: 0, count: offsets[totalCells])
            for f in 0..<faceCount {
                let i0 = Int(faces[f*3]), i1 = Int(faces[f*3+1]), i2 = Int(faces[f*3+2])
                guard i0 < vCount, i1 < vCount, i2 < vCount else { continue }
                let mn = simd_min(verts[i0], simd_min(verts[i1], verts[i2]))
                let mx = simd_max(verts[i0], simd_max(verts[i1], verts[i2]))
                let c0 = coord(mn), c1 = coord(mx)
                for z in c0.z...c1.z {
                    for y in c0.y...c1.y {
                        for x in c0.x...c1.x {
                            let ci = (z * dim + y) * dim + x
                            list[cursor[ci]] = Int32(f)
                            cursor[ci] += 1
                        }
                    }
                }
            }
            self.offsets = offsets
            self.triList = list
        }

        @inline(__always)
        private func cellCoord(_ p: SIMD3<Float>) -> SIMD3<Int> {
            let rel = (p - bmin) * invCell
            return SIMD3<Int>(
                min(max(Int(floor(rel.x)), 0), dim - 1),
                min(max(Int(floor(rel.y)), 0), dim - 1),
                min(max(Int(floor(rel.z)), 0), dim - 1)
            )
        }

        func closestNormal(point p: SIMD3<Float>, verts: [SIMD3<Float>],
                           normals: [SIMD3<Float>], faces: [UInt32]) -> SIMD3<Float>? {
            let center = cellCoord(p)
            var bestDist2 = Float.greatestFiniteMagnitude
            var bestNormal: SIMD3<Float>? = nil

            for radius in 0...3 {
                let x0 = max(0, center.x - radius), x1 = min(dim - 1, center.x + radius)
                let y0 = max(0, center.y - radius), y1 = min(dim - 1, center.y + radius)
                let z0 = max(0, center.z - radius), z1 = min(dim - 1, center.z + radius)
                for z in z0...z1 {
                    for y in y0...y1 {
                        for x in x0...x1 {
                            if radius > 0 && abs(x - center.x) < radius && abs(y - center.y) < radius && abs(z - center.z) < radius {
                                continue
                            }
                            let ci = (z * dim + y) * dim + x
                            let s = offsets[ci], e = offsets[ci + 1]
                            if s == e { continue }
                            for k in s..<e {
                                let f = Int(triList[k])
                                let i0 = Int(faces[f*3]), i1 = Int(faces[f*3+1]), i2 = Int(faces[f*3+2])
                                let (cp, bary) = Self.closestPointOnTriangle(p, verts[i0], verts[i1], verts[i2])
                                let d2 = simd_distance_squared(p, cp)
                                if d2 < bestDist2 {
                                    bestDist2 = d2
                                    let n = normals[i0] * bary.x + normals[i1] * bary.y + normals[i2] * bary.z
                                    let len = simd_length(n)
                                    bestNormal = len > 1e-10 ? n / len : nil
                                }
                            }
                        }
                    }
                }
                if bestNormal != nil { break }
            }
            return bestNormal
        }

        func rayOccluded(origin: SIMD3<Float>, dir: SIMD3<Float>, maxDist: Float,
                         verts: [SIMD3<Float>], faces: [UInt32]) -> Bool {
            // Short 3D DDA traversal along the grid cells up to maxDist.
            var c = cellCoord(origin)
            let stepX = dir.x >= 0 ? 1 : -1
            let stepY = dir.y >= 0 ? 1 : -1
            let stepZ = dir.z >= 0 ? 1 : -1
            let tDeltaX = abs(dir.x) > 1e-8 ? abs(cellSize.x / dir.x) : Float.greatestFiniteMagnitude
            let tDeltaY = abs(dir.y) > 1e-8 ? abs(cellSize.y / dir.y) : Float.greatestFiniteMagnitude
            let tDeltaZ = abs(dir.z) > 1e-8 ? abs(cellSize.z / dir.z) : Float.greatestFiniteMagnitude

            let nextBX = bmin.x + Float(c.x + (stepX > 0 ? 1 : 0)) * cellSize.x
            let nextBY = bmin.y + Float(c.y + (stepY > 0 ? 1 : 0)) * cellSize.y
            let nextBZ = bmin.z + Float(c.z + (stepZ > 0 ? 1 : 0)) * cellSize.z
            var tMaxX = abs(dir.x) > 1e-8 ? (nextBX - origin.x) / dir.x : Float.greatestFiniteMagnitude
            var tMaxY = abs(dir.y) > 1e-8 ? (nextBY - origin.y) / dir.y : Float.greatestFiniteMagnitude
            var tMaxZ = abs(dir.z) > 1e-8 ? (nextBZ - origin.z) / dir.z : Float.greatestFiniteMagnitude

            var tCur: Float = 0
            for _ in 0..<12 {
                if c.x < 0 || c.x >= dim || c.y < 0 || c.y >= dim || c.z < 0 || c.z >= dim || tCur > maxDist {
                    return false
                }
                let ci = (c.z * dim + c.y) * dim + c.x
                let s = offsets[ci], e = offsets[ci + 1]
                for k in s..<e {
                    let f = Int(triList[k])
                    let i0 = Int(faces[f*3]), i1 = Int(faces[f*3+1]), i2 = Int(faces[f*3+2])
                    if Self.rayIntersectsTriangle(origin, dir, verts[i0], verts[i1], verts[i2], maxDist: maxDist) {
                        return true
                    }
                }
                if tMaxX < tMaxY {
                    if tMaxX < tMaxZ { tCur = tMaxX; tMaxX += tDeltaX; c.x += stepX }
                    else { tCur = tMaxZ; tMaxZ += tDeltaZ; c.z += stepZ }
                } else {
                    if tMaxY < tMaxZ { tCur = tMaxY; tMaxY += tDeltaY; c.y += stepY }
                    else { tCur = tMaxZ; tMaxZ += tDeltaZ; c.z += stepZ }
                }
            }
            return false
        }

        /// Ericson Real-Time Collision Detection closest point on triangle + barycentric weights.
        private static func closestPointOnTriangle(_ p: SIMD3<Float>, _ a: SIMD3<Float>,
                                                   _ b: SIMD3<Float>, _ c: SIMD3<Float>)
            -> (SIMD3<Float>, SIMD3<Float>) {
            let ab = b - a, ac = c - a, ap = p - a
            let d1 = simd_dot(ab, ap), d2 = simd_dot(ac, ap)
            if d1 <= 0 && d2 <= 0 { return (a, SIMD3<Float>(1, 0, 0)) }

            let bp = p - b
            let d3 = simd_dot(ab, bp), d4 = simd_dot(ac, bp)
            if d3 >= 0 && d4 <= d3 { return (b, SIMD3<Float>(0, 1, 0)) }

            let vc = d1 * d4 - d3 * d2
            if vc <= 0 && d1 >= 0 && d3 <= 0 {
                let v = d1 / (d1 - d3)
                return (a + v * ab, SIMD3<Float>(1 - v, v, 0))
            }

            let cp = p - c
            let d5 = simd_dot(ab, cp), d6 = simd_dot(ac, cp)
            if d6 >= 0 && d5 <= d6 { return (c, SIMD3<Float>(0, 0, 1)) }

            let vb = d5 * d2 - d1 * d6
            if vb <= 0 && d2 >= 0 && d6 <= 0 {
                let w = d2 / (d2 - d6)
                return (a + w * ac, SIMD3<Float>(1 - w, 0, w))
            }

            let va = d3 * d6 - d5 * d4
            if va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0 {
                let w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
                return (b + w * (c - b), SIMD3<Float>(0, 1 - w, w))
            }

            let denom = 1.0 / (va + vb + vc)
            let v = vb * denom, w = vc * denom
            return (a + ab * v + ac * w, SIMD3<Float>(1 - v - w, v, w))
        }

        /// Möller-Trumbore ray-triangle intersection in (0, maxDist].
        private static func rayIntersectsTriangle(_ orig: SIMD3<Float>, _ dir: SIMD3<Float>,
                                                  _ v0: SIMD3<Float>, _ v1: SIMD3<Float>, _ v2: SIMD3<Float>,
                                                  maxDist: Float) -> Bool {
            let e1 = v1 - v0, e2 = v2 - v0
            let h = simd_cross(dir, e2)
            let a = simd_dot(e1, h)
            if abs(a) < 1e-7 { return false }
            let f = 1.0 / a
            let s = orig - v0
            let u = f * simd_dot(s, h)
            if u < 0 || u > 1 { return false }
            let q = simd_cross(s, e1)
            let v = f * simd_dot(dir, q)
            if v < 0 || u + v > 1 { return false }
            let t = f * simd_dot(e2, q)
            return t > 1e-5 && t <= maxDist
        }
    }
}
