import CryptoKit
import Foundation
import CXatlas

/// xatlas UV unwrap result. `vmapping[i]` is the original vertex index for unwrapped vertex i;
/// `uvs` are [vertexCount*2] in [0,1]; `indices` are [faceCount*3] into the unwrapped vertices.
public struct UVUnwrap {
    public let vmapping: [UInt32]
    public let uvs: [Float]
    public let indices: [UInt32]
    public let vertexCount: Int

    public init(vmapping: [UInt32], uvs: [Float], indices: [UInt32], vertexCount: Int) {
        self.vmapping = vmapping
        self.uvs = uvs
        self.indices = indices
        self.vertexCount = vertexCount
    }
}

/// Unwrap a mesh with xatlas (vendored C++). vertices: flat [vertexCount*3]; faces: flat [faceCount*3].
/// Returns nil on empty/degenerate/non-manifold input (xatlas rejects out-of-range indices etc.)
/// so the caller can fail the job gracefully instead of crashing.
public func xatlasUnwrap(vertices: [Float], vertexCount: Int, faces: [UInt32], faceCount: Int) -> UVUnwrap? {
    guard vertexCount > 0, faceCount > 0,
          vertices.count >= vertexCount * 3, faces.count >= faceCount * 3 else { return nil }
    let res = vertices.withUnsafeBufferPointer { vp in
        faces.withUnsafeBufferPointer { fp in
            xatlas_unwrap(vp.baseAddress, UInt32(vertexCount), fp.baseAddress, UInt32(faceCount))
        }
    }
    guard let r = res else { return nil }
    let vc = Int(r.pointee.vertexCount), ic = Int(r.pointee.indexCount)
    let uvs = Array(UnsafeBufferPointer(start: r.pointee.uv, count: vc * 2))
    let xref = Array(UnsafeBufferPointer(start: r.pointee.xref, count: vc))
    let idx = Array(UnsafeBufferPointer(start: r.pointee.indices, count: ic))
    xatlas_free(r)
    return UVUnwrap(vmapping: xref, uvs: uvs, indices: idx, vertexCount: vc)
}

/// Disk-cached xatlas unwrap keyed by SHA-256 of the geometry buffers.
/// Re-painting the same shape mesh (e.g. changing seed, resolution, or PBR/Color) skips CPU xatlas.
public func xatlasUnwrapCached(vertices: [Float], vertexCount: Int, faces: [UInt32], faceCount: Int,
                               cacheDir: URL? = nil) -> UVUnwrap? {
    guard vertexCount > 0, faceCount > 0,
          vertices.count >= vertexCount * 3, faces.count >= faceCount * 3 else { return nil }

    let dir = cacheDir ?? FileManager.default
        .urls(for: .cachesDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("com.zimeng.Modelr2/uv-cache", isDirectory: true)
    let key = uvCacheKey(vertices: vertices, vertexCount: vertexCount, faces: faces, faceCount: faceCount)
    let file = dir.appendingPathComponent("\(key).uvcache")

    if let hit = loadUVCache(from: file) {
        return hit
    }
    guard let uw = xatlasUnwrap(vertices: vertices, vertexCount: vertexCount,
                                faces: faces, faceCount: faceCount) else { return nil }
    saveUVCache(uw, to: file)
    return uw
}

private let uvCacheMagic: UInt32 = 0x3243_5655 // "UVC2" (padding=6, bilinear, blockAlign, res=2048)

private func uvCacheKey(vertices: [Float], vertexCount: Int, faces: [UInt32], faceCount: Int) -> String {
    var hasher = SHA256()
    var vc = UInt32(vertexCount).littleEndian
    var fc = UInt32(faceCount).littleEndian
    withUnsafeBytes(of: &vc) { hasher.update(bufferPointer: $0) }
    withUnsafeBytes(of: &fc) { hasher.update(bufferPointer: $0) }
    vertices.withUnsafeBytes { buf in
        hasher.update(bufferPointer: UnsafeRawBufferPointer(rebasing: buf.prefix(vertexCount * 3 * MemoryLayout<Float>.size)))
    }
    faces.withUnsafeBytes { buf in
        hasher.update(bufferPointer: UnsafeRawBufferPointer(rebasing: buf.prefix(faceCount * 3 * MemoryLayout<UInt32>.size)))
    }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}

private func loadUVCache(from url: URL) -> UVUnwrap? {
    guard let data = try? Data(contentsOf: url), data.count >= 12 else { return nil }
    let magic = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 0, as: UInt32.self).littleEndian }
    let vc = Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: UInt32.self).littleEndian })
    let ic = Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self).littleEndian })
    guard magic == uvCacheMagic, vc > 0, ic > 0 else { return nil }
    let vmapBytes = vc * MemoryLayout<UInt32>.size
    let uvBytes = vc * 2 * MemoryLayout<Float>.size
    let idxBytes = ic * MemoryLayout<UInt32>.size
    guard data.count == 12 + vmapBytes + uvBytes + idxBytes else { return nil }

    var vmapping = [UInt32](repeating: 0, count: vc)
    var uvs = [Float](repeating: 0, count: vc * 2)
    var indices = [UInt32](repeating: 0, count: ic)
    data.withUnsafeBytes { raw in
        let base = raw.baseAddress!
        vmapping.withUnsafeMutableBytes { memcpy($0.baseAddress!, base + 12, vmapBytes) }
        uvs.withUnsafeMutableBytes { memcpy($0.baseAddress!, base + 12 + vmapBytes, uvBytes) }
        indices.withUnsafeMutableBytes { memcpy($0.baseAddress!, base + 12 + vmapBytes + uvBytes, idxBytes) }
    }
    return UVUnwrap(vmapping: vmapping, uvs: uvs, indices: indices, vertexCount: vc)
}

private func saveUVCache(_ uw: UVUnwrap, to url: URL) {
    let fm = FileManager.default
    try? fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    let vmapBytes = uw.vmapping.count * MemoryLayout<UInt32>.size
    let uvBytes = uw.uvs.count * MemoryLayout<Float>.size
    let idxBytes = uw.indices.count * MemoryLayout<UInt32>.size
    var data = Data(capacity: 12 + vmapBytes + uvBytes + idxBytes)
    var magic = uvCacheMagic.littleEndian
    var vc = UInt32(uw.vertexCount).littleEndian
    var ic = UInt32(uw.indices.count).littleEndian
    withUnsafeBytes(of: &magic) { data.append(contentsOf: $0) }
    withUnsafeBytes(of: &vc) { data.append(contentsOf: $0) }
    withUnsafeBytes(of: &ic) { data.append(contentsOf: $0) }
    uw.vmapping.withUnsafeBytes { data.append(contentsOf: $0) }
    uw.uvs.withUnsafeBytes { data.append(contentsOf: $0) }
    uw.indices.withUnsafeBytes { data.append(contentsOf: $0) }

    let tmp = url.appendingPathExtension("tmp")
    do {
        try data.write(to: tmp, options: .atomic)
        try? fm.removeItem(at: url)
        try fm.moveItem(at: tmp, to: url)
    } catch {
        try? fm.removeItem(at: tmp)
    }
}
