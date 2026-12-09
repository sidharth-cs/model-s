import Foundation
import MLX

/// A triangle mesh in world space.
public struct Mesh {
    public var vertices: [SIMD3<Float>]
    public var faces: [(UInt32, UInt32, UInt32)]
}

/// Marching cubes over an (n,n,n) SDF grid using lewiner-derived tables (MCTables, generated from
/// skimage). Vertices interpolated at `level`, deduped by grid edge => watertight, smooth surface
/// matching the Python reference. Parallelized per X-slice across CPU cores.
public enum MarchingCubes {
    @inline(__always)
    private static func corner(_ c: Int) -> (Int, Int, Int) { (c & 1, (c >> 1) & 1, (c >> 2) & 1) }

    private struct SliceOutput {
        var verts: [SIMD3<Float>] = []
        var keys: [Int64] = []
        var faces: [(UInt32, UInt32, UInt32)] = []
    }

    public static func extract(grid: MLXArray, level: Float = 0.0,
                               bboxMin: Float = -1.01, bboxMax: Float = 1.01) -> Mesh {
        let n = grid.dim(0)
        guard n >= 2 else { return Mesh(vertices: [], faces: []) }
        let g = grid.asType(.float32).asArray(Float.self)
        let edgeCorners = MCTables.edgeCorners
        let triTable = MCTables.triTable
        let nnn = Int64(n * n * n)
        let sliceCount = n - 1

        // Phase 1: scan all cells in parallel per X-slice, keeping per-slice edge dedup.
        var slices = [SliceOutput](repeating: SliceOutput(), count: sliceCount)
        slices.withUnsafeMutableBufferPointer { sliceBuf in
            let ptr = sliceBuf.baseAddress!
            DispatchQueue.concurrentPerform(iterations: sliceCount) { i in
                var localVerts: [SIMD3<Float>] = []
                var localKeys: [Int64] = []
                var localFaces: [(UInt32, UInt32, UInt32)] = []
                var localCache: [Int64: UInt32] = [:]

                @inline(__always) func idx(_ x: Int, _ y: Int, _ z: Int) -> Int { (x * n + y) * n + z }

                @inline(__always)
                func edgeVertex(_ ax: Int, _ ay: Int, _ az: Int,
                                _ bx: Int, _ by: Int, _ bz: Int,
                                _ fa: Float, _ fb: Float) -> UInt32 {
                    let ga = Int64(idx(ax, ay, az)), gb = Int64(idx(bx, by, bz))
                    let key = ga < gb ? ga * nnn + gb : gb * nnn + ga
                    if let v = localCache[key] { return v }
                    let t = (level - fa) / (fb - fa)
                    let p = SIMD3<Float>(Float(ax) + t * Float(bx - ax),
                                         Float(ay) + t * Float(by - ay),
                                         Float(az) + t * Float(bz - az))
                    let v = UInt32(localVerts.count)
                    localVerts.append(p)
                    localKeys.append(key)
                    localCache[key] = v
                    return v
                }

                var cx = (0, 0, 0, 0, 0, 0, 0, 0)
                var cy = (0, 0, 0, 0, 0, 0, 0, 0)
                var cz = (0, 0, 0, 0, 0, 0, 0, 0)
                var cv = (Float(0), Float(0), Float(0), Float(0), Float(0), Float(0), Float(0), Float(0))
                _ = (cx, cy, cz, cv)

                var cc = [(Int, Int, Int)](repeating: (0, 0, 0), count: 8)
                var vals = [Float](repeating: 0, count: 8)
                for j in 0 ..< (n - 1) {
                    for k in 0 ..< (n - 1) {
                        var config = 0
                        var hasNaN = false
                        for c in 0 ..< 8 {
                            let (dx, dy, dz) = corner(c)
                            let x = i + dx, y = j + dy, z = k + dz
                            cc[c] = (x, y, z)
                            let v = g[idx(x, y, z)]
                            vals[c] = v
                            if v.isNaN { hasNaN = true; break }
                            if v < level { config |= 1 << c }
                        }
                        if hasNaN { continue }
                        let tris = triTable[config]
                        if tris.isEmpty { continue }
                        var m = 0
                        while m < tris.count {
                            let (a0, b0) = edgeCorners[tris[m]]
                            let (a1, b1) = edgeCorners[tris[m + 1]]
                            let (a2, b2) = edgeCorners[tris[m + 2]]
                            let v0 = edgeVertex(cc[a0].0, cc[a0].1, cc[a0].2, cc[b0].0, cc[b0].1, cc[b0].2, vals[a0], vals[b0])
                            let v1 = edgeVertex(cc[a1].0, cc[a1].1, cc[a1].2, cc[b1].0, cc[b1].1, cc[b1].2, vals[a1], vals[b1])
                            let v2 = edgeVertex(cc[a2].0, cc[a2].1, cc[a2].2, cc[b2].0, cc[b2].1, cc[b2].2, vals[a2], vals[b2])
                            localFaces.append((v0, v1, v2))
                            m += 3
                        }
                    }
                }
                if !localFaces.isEmpty {
                    ptr[i] = SliceOutput(verts: localVerts, keys: localKeys, faces: localFaces)
                }
            }
        }

        // Phase 2: merge active slices in order, deduplicating shared boundary edges.
        let totalVertsEst = slices.reduce(0) { $0 + $1.verts.count }
        let totalFacesEst = slices.reduce(0) { $0 + $1.faces.count }
        var verts: [SIMD3<Float>] = []
        verts.reserveCapacity(totalVertsEst)
        var faces: [(UInt32, UInt32, UInt32)] = []
        faces.reserveCapacity(totalFacesEst)
        var globalCache: [Int64: UInt32] = [:]
        globalCache.reserveCapacity(totalVertsEst)

        let s = (bboxMax - bboxMin) / Float(n - 1)
        for slice in slices where !slice.faces.isEmpty {
            var remap = [UInt32](repeating: 0, count: slice.verts.count)
            for lv in 0 ..< slice.verts.count {
                let key = slice.keys[lv]
                if let existing = globalCache[key] {
                    remap[lv] = existing
                } else {
                    let p = slice.verts[lv]
                    let gv = UInt32(verts.count)
                    verts.append(SIMD3<Float>(p.x * s + bboxMin, p.y * s + bboxMin, p.z * s + bboxMin))
                    globalCache[key] = gv
                    remap[lv] = gv
                }
            }
            for f in slice.faces {
                faces.append((remap[Int(f.0)], remap[Int(f.1)], remap[Int(f.2)]))
            }
        }
        return Mesh(vertices: verts, faces: faces)
    }
}
