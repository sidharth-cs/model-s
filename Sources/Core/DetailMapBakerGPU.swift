import Foundation
import Metal
import simd

/// Metal GPU compute accelerator for `DetailMapBaker`: runs closest-point high-poly
/// normal projection + RNM albedo micro-normal blending + 64-ray hemisphere AO in <0.2s.
enum DetailMapBakerGPU {
    private static let shaderSource = #"""
    #include <metal_stdlib>
    using namespace metal;

    struct Params {
        int width;
        int height;
        int gridDim;
        int aoCount;
        int hasAlbedo;
        float microStrength;
        float aoRadius;
        float rayBias;
        float3 bmin;
        float3 cellSize;
        float3 invCell;
    };

    inline float3 safeNormalize(float3 v, float3 fallback) {
        float l = length(v);
        return l > 1e-10f ? v / l : fallback;
    }

    inline float3 rnmBlend(float3 n1, float3 n2) {
        float3 t = float3(n1.x, n1.y, n1.z + 1.0f);
        float3 u = float3(-n2.x, -n2.y, n2.z);
        return safeNormalize(t * dot(t, u) - u * t.z, n1);
    }

    inline int3 cellCoord(float3 p, float3 bmin, float3 invCell, int dim) {
        float3 rel = (p - bmin) * invCell;
        return int3(
            clamp(int(floor(rel.x)), 0, dim - 1),
            clamp(int(floor(rel.y)), 0, dim - 1),
            clamp(int(floor(rel.z)), 0, dim - 1)
        );
    }

    inline float3 closestPointBary(float3 p, float3 a, float3 b, float3 c, thread float3 &cp) {
        float3 ab = b - a, ac = c - a, ap = p - a;
        float d1 = dot(ab, ap), d2 = dot(ac, ap);
        if (d1 <= 0.0f && d2 <= 0.0f) { cp = a; return float3(1.0f, 0.0f, 0.0f); }

        float3 bp = p - b;
        float d3 = dot(ab, bp), d4 = dot(ac, bp);
        if (d3 >= 0.0f && d4 <= d3) { cp = b; return float3(0.0f, 1.0f, 0.0f); }

        float vc = d1 * d4 - d3 * d2;
        if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
            float v = d1 / (d1 - d3);
            cp = a + v * ab;
            return float3(1.0f - v, v, 0.0f);
        }

        float3 cpv = p - c;
        float d5 = dot(ab, cpv), d6 = dot(ac, cpv);
        if (d6 >= 0.0f && d5 <= d6) { cp = c; return float3(0.0f, 0.0f, 1.0f); }

        float vb = d5 * d2 - d1 * d6;
        if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
            float w = d2 / (d2 - d6);
            cp = a + w * ac;
            return float3(1.0f - w, 0.0f, w);
        }

        float va = d3 * d6 - d5 * d4;
        if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
            float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            cp = b + w * (c - b);
            return float3(0.0f, 1.0f - w, w);
        }

        float denom = 1.0f / (va + vb + vc);
        float v = vb * denom, w = vc * denom;
        cp = a + ab * v + ac * w;
        return float3(1.0f - v - w, v, w);
    }

    inline bool rayTri(float3 orig, float3 dir, float3 v0, float3 v1, float3 v2, float maxDist) {
        float3 e1 = v1 - v0, e2 = v2 - v0;
        float3 h = cross(dir, e2);
        float a = dot(e1, h);
        if (fabs(a) < 1e-7f) return false;
        float f = 1.0f / a;
        float3 s = orig - v0;
        float u = f * dot(s, h);
        if (u < 0.0f || u > 1.0f) return false;
        float3 q = cross(s, e1);
        float v = f * dot(dir, q);
        if (v < 0.0f || u + v > 1.0f) return false;
        float t = f * dot(e2, q);
        return t > 1e-5f && t <= maxDist;
    }

    kernel void bake_detail_maps(
        device const float3* hPos [[buffer(0)]],
        device const float3* hNrm [[buffer(1)]],
        device const uint* hFaces [[buffer(2)]],
        device const int* gridOffsets [[buffer(3)]],
        device const int* gridTriList [[buffer(4)]],
        device const float3* texPos [[buffer(5)]],
        device const float3* texN [[buffer(6)]],
        device const float3* texT [[buffer(7)]],
        device const float3* texB [[buffer(8)]],
        device const uchar* covered [[buffer(9)]],
        device const float* albedoLuma [[buffer(10)]],
        device const float3* hemiDirs [[buffer(11)]],
        device uchar* outNormalRGB [[buffer(12)]],
        device uchar* outAORGB [[buffer(13)]],
        constant Params& P [[buffer(14)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        int px = int(gid.x), py = int(gid.y);
        if (px >= P.width || py >= P.height) return;
        int idx = py * P.width + px;
        if (covered[idx] == 0) return;

        float3 p = texPos[idx];
        float3 nLow = texN[idx];
        float3 tLow = texT[idx];
        float3 bLow = texB[idx];

        // 1. Closest-point high-poly normal via 3D grid shells.
        int dim = P.gridDim;
        int3 center = cellCoord(p, P.bmin, P.invCell, dim);
        float bestDist2 = 1e30f;
        float3 bestN = nLow;
        bool found = false;
        for (int radius = 0; radius <= 3 && !found; ++radius) {
            int x0 = max(0, center.x - radius), x1 = min(dim - 1, center.x + radius);
            int y0 = max(0, center.y - radius), y1 = min(dim - 1, center.y + radius);
            int z0 = max(0, center.z - radius), z1 = min(dim - 1, center.z + radius);
            for (int z = z0; z <= z1; ++z) {
                for (int y = y0; y <= y1; ++y) {
                    for (int x = x0; x <= x1; ++x) {
                        if (radius > 0 && abs(x - center.x) < radius && abs(y - center.y) < radius && abs(z - center.z) < radius) continue;
                        int ci = (z * dim + y) * dim + x;
                        int s = gridOffsets[ci], e = gridOffsets[ci + 1];
                        for (int k = s; k < e; ++k) {
                            int f = gridTriList[k];
                            uint i0 = hFaces[f * 3], i1 = hFaces[f * 3 + 1], i2 = hFaces[f * 3 + 2];
                            float3 cp;
                            float3 bary = closestPointBary(p, hPos[i0], hPos[i1], hPos[i2], cp);
                            float3 diff = p - cp;
                            float d2 = dot(diff, diff);
                            if (d2 < bestDist2) {
                                bestDist2 = d2;
                                bestN = safeNormalize(hNrm[i0] * bary.x + hNrm[i1] * bary.y + hNrm[i2] * bary.z, nLow);
                                found = true;
                            }
                        }
                    }
                }
            }
        }

        float3 ts = safeNormalize(float3(dot(bestN, tLow), dot(bestN, bLow), max(dot(bestN, nLow), 0.05f)), float3(0, 0, 1));
        if (P.hasAlbedo != 0 && P.microStrength > 0.0f) {
            int xm = max(0, px - 1), xp = min(P.width - 1, px + 1);
            int ym = max(0, py - 1), yp = min(P.height - 1, py + 1);
            float tl = albedoLuma[ym * P.width + xm], tc = albedoLuma[ym * P.width + px], tr = albedoLuma[ym * P.width + xp];
            float ml = albedoLuma[py * P.width + xm],                                     mr = albedoLuma[py * P.width + xp];
            float bl = albedoLuma[yp * P.width + xm], bc = albedoLuma[yp * P.width + px], br = albedoLuma[yp * P.width + xp];
            float gx = (3.0f * (tr - tl) + 10.0f * (mr - ml) + 3.0f * (br - bl)) * (1.0f / 16.0f);
            float gy = (3.0f * (bl - tl) + 10.0f * (bc - tc) + 3.0f * (br - tr)) * (1.0f / 16.0f);
            float3 detail = safeNormalize(float3(-gx * P.microStrength, gy * P.microStrength, 1.0f), float3(0, 0, 1));
            ts = rnmBlend(ts, detail);
        }
        outNormalRGB[idx * 3 + 0] = uchar(clamp((ts.x * 0.5f + 0.5f) * 255.0f + 0.5f, 0.0f, 255.0f));
        outNormalRGB[idx * 3 + 1] = uchar(clamp((ts.y * 0.5f + 0.5f) * 255.0f + 0.5f, 0.0f, 255.0f));
        outNormalRGB[idx * 3 + 2] = uchar(clamp((ts.z * 0.5f + 0.5f) * 255.0f + 0.5f, 0.0f, 255.0f));

        // 2. 64-ray hemisphere AO via 3D DDA traversal.
        float3 aoN = bestN;
        float3 up = fabs(aoN.y) < 0.9f ? float3(0, 1, 0) : float3(1, 0, 0);
        float3 aoT = safeNormalize(cross(up, aoN), float3(1, 0, 0));
        float3 aoB = cross(aoN, aoT);
        float3 origin = p + aoN * P.rayBias;
        float unoccluded = 0.0f;
        for (int r = 0; r < P.aoCount; ++r) {
            float3 d = hemiDirs[r];
            float3 dir = aoT * d.x + aoB * d.y + aoN * d.z;
            int3 c = cellCoord(origin, P.bmin, P.invCell, dim);
            int stepX = dir.x >= 0.0f ? 1 : -1;
            int stepY = dir.y >= 0.0f ? 1 : -1;
            int stepZ = dir.z >= 0.0f ? 1 : -1;
            float tDeltaX = fabs(dir.x) > 1e-8f ? fabs(P.cellSize.x / dir.x) : 1e30f;
            float tDeltaY = fabs(dir.y) > 1e-8f ? fabs(P.cellSize.y / dir.y) : 1e30f;
            float tDeltaZ = fabs(dir.z) > 1e-8f ? fabs(P.cellSize.z / dir.z) : 1e30f;
            float nextBX = P.bmin.x + float(c.x + (stepX > 0 ? 1 : 0)) * P.cellSize.x;
            float nextBY = P.bmin.y + float(c.y + (stepY > 0 ? 1 : 0)) * P.cellSize.y;
            float nextBZ = P.bmin.z + float(c.z + (stepZ > 0 ? 1 : 0)) * P.cellSize.z;
            float tMaxX = fabs(dir.x) > 1e-8f ? (nextBX - origin.x) / dir.x : 1e30f;
            float tMaxY = fabs(dir.y) > 1e-8f ? (nextBY - origin.y) / dir.y : 1e30f;
            float tMaxZ = fabs(dir.z) > 1e-8f ? (nextBZ - origin.z) / dir.z : 1e30f;
            float tCur = 0.0f;
            bool hit = false;
            for (int step = 0; step < 12 && !hit; ++step) {
                if (c.x < 0 || c.x >= dim || c.y < 0 || c.y >= dim || c.z < 0 || c.z >= dim || tCur > P.aoRadius) break;
                int ci = (c.z * dim + c.y) * dim + c.x;
                int s = gridOffsets[ci], e = gridOffsets[ci + 1];
                for (int k = s; k < e; ++k) {
                    int f = gridTriList[k];
                    uint i0 = hFaces[f * 3], i1 = hFaces[f * 3 + 1], i2 = hFaces[f * 3 + 2];
                    if (rayTri(origin, dir, hPos[i0], hPos[i1], hPos[i2], P.aoRadius)) { hit = true; break; }
                }
                if (tMaxX < tMaxY) {
                    if (tMaxX < tMaxZ) { tCur = tMaxX; tMaxX += tDeltaX; c.x += stepX; }
                    else { tCur = tMaxZ; tMaxZ += tDeltaZ; c.z += stepZ; }
                } else {
                    if (tMaxY < tMaxZ) { tCur = tMaxY; tMaxY += tDeltaY; c.y += stepY; }
                    else { tCur = tMaxZ; tMaxZ += tDeltaZ; c.z += stepZ; }
                }
            }
            if (!hit) unoccluded += 1.0f;
        }
        uchar aoVal = uchar(clamp((unoccluded / float(P.aoCount)) * 255.0f + 0.5f, 0.0f, 255.0f));
        outAORGB[idx * 3 + 0] = aoVal;
        outAORGB[idx * 3 + 1] = aoVal;
        outAORGB[idx * 3 + 2] = aoVal;
    }
    """#

    private struct GPUParams {
        var width: Int32
        var height: Int32
        var gridDim: Int32
        var aoCount: Int32
        var hasAlbedo: Int32
        var microStrength: Float
        var aoRadius: Float
        var rayBias: Float
        var bmin: SIMD3<Float>
        var cellSize: SIMD3<Float>
        var invCell: SIMD3<Float>
    }

    private static let pipelineState: (MTLDevice, MTLCommandQueue, MTLComputePipelineState)? = {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue(),
              let lib = try? dev.makeLibrary(source: shaderSource, options: nil),
              let fn = lib.makeFunction(name: "bake_detail_maps"),
              let pso = try? dev.makeComputePipelineState(function: fn) else {
            return nil
        }
        return (dev, queue, pso)
    }()

    static func bake(
        hPos: [SIMD3<Float>], hNrm: [SIMD3<Float>], hFaces: [UInt32],
        gridOffsets: [Int], gridTriList: [Int32], gridDim: Int,
        bmin: SIMD3<Float>, cellSize: SIMD3<Float>, invCell: SIMD3<Float>,
        texPos: [SIMD3<Float>], texN: [SIMD3<Float>], texT: [SIMD3<Float>], texB: [SIMD3<Float>],
        covered: [Bool], albedoLuma: [Float]?, microStrength: Float,
        hemiDirs: [SIMD3<Float>], aoRadius: Float, rayBias: Float,
        width: Int, height: Int,
        normalRGB: inout [UInt8], aoRGB: inout [UInt8]
    ) -> Bool {
        guard let (dev, queue, pso) = pipelineState,
              !gridTriList.isEmpty, !hPos.isEmpty else { return false }

        let offsets32 = gridOffsets.map { Int32($0) }
        let covU8 = covered.map { UInt8($0 ? 1 : 0) }
        let lumaArr = albedoLuma ?? [Float](repeating: 0, count: 1)

        func makeBuf<T>(_ arr: [T]) -> MTLBuffer? {
            arr.withUnsafeBytes { raw in
                guard let base = raw.baseAddress, raw.count > 0 else { return nil }
                return dev.makeBuffer(bytes: base, length: raw.count, options: .storageModeShared)
            }
        }

        guard let bHPos = makeBuf(hPos),
              let bHNrm = makeBuf(hNrm),
              let bHFaces = makeBuf(hFaces),
              let bOffsets = makeBuf(offsets32),
              let bTriList = makeBuf(gridTriList),
              let bTexPos = makeBuf(texPos),
              let bTexN = makeBuf(texN),
              let bTexT = makeBuf(texT),
              let bTexB = makeBuf(texB),
              let bCov = makeBuf(covU8),
              let bLuma = makeBuf(lumaArr),
              let bHemi = makeBuf(hemiDirs),
              let bOutN = makeBuf(normalRGB),
              let bOutAO = makeBuf(aoRGB),
              let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else { return false }

        var params = GPUParams(
            width: Int32(width), height: Int32(height), gridDim: Int32(gridDim),
            aoCount: Int32(hemiDirs.count), hasAlbedo: albedoLuma != nil ? 1 : 0,
            microStrength: microStrength, aoRadius: aoRadius, rayBias: rayBias,
            bmin: bmin, cellSize: cellSize, invCell: invCell
        )

        enc.setComputePipelineState(pso)
        enc.setBuffer(bHPos, offset: 0, index: 0)
        enc.setBuffer(bHNrm, offset: 0, index: 1)
        enc.setBuffer(bHFaces, offset: 0, index: 2)
        enc.setBuffer(bOffsets, offset: 0, index: 3)
        enc.setBuffer(bTriList, offset: 0, index: 4)
        enc.setBuffer(bTexPos, offset: 0, index: 5)
        enc.setBuffer(bTexN, offset: 0, index: 6)
        enc.setBuffer(bTexT, offset: 0, index: 7)
        enc.setBuffer(bTexB, offset: 0, index: 8)
        enc.setBuffer(bCov, offset: 0, index: 9)
        enc.setBuffer(bLuma, offset: 0, index: 10)
        enc.setBuffer(bHemi, offset: 0, index: 11)
        enc.setBuffer(bOutN, offset: 0, index: 12)
        enc.setBuffer(bOutAO, offset: 0, index: 13)
        enc.setBytes(&params, length: MemoryLayout<GPUParams>.stride, index: 14)

        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: width, height: height, depth: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else { return false }

        normalRGB.withUnsafeMutableBytes { memcpy($0.baseAddress!, bOutN.contents(), $0.count) }
        aoRGB.withUnsafeMutableBytes { memcpy($0.baseAddress!, bOutAO.contents(), $0.count) }
        return true
    }
}
