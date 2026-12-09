import Foundation
import MLX

/// Pastes the input photo onto the generated front view so the baked front matches the reference,
/// and colour-matches the other generated views to it. Hunyuan's paint model only sees the photo
/// through reference attention, so its front view drifts from the photo; this pins it.
///
/// Alignment: the photo's alpha bounding box is fitted onto the rendered front silhouette. The
/// mirrored photo is tried too, and whichever correlates better with the generated front view wins;
/// below `minCorrelation` the photo is not used at all (wrong framing, odd camera, etc).
enum ReferenceProjection {
    static let minCorrelation: Float = 0.25

    /// views: albedo views [H,W,3] in [0,1]; index `front` is the azimuth-0 / elevation-0 view.
    /// silhouette: rendered mesh mask [H,W] for that view. Returns adjusted views (unchanged on skip).
    /// When `pasteFront` is false, only per-channel mean/std colour matching is applied across all
    /// views — preserving exact 3D geometry alignment with zero perspective ghosting.
    static func apply(views: [MLXArray], front: Int, silhouette: MLXArray, imagePath: String,
                      pasteFront: Bool = false) -> [MLXArray] {
        guard let dec = ImageX.decodeStraightRGBA(imagePath) else { return views }
        let H = views[front].dim(0), W = views[front].dim(1)
        let mask = silhouette.asType(.float32).reshaped([H * W]).asArray(Float.self)
        guard let mb = bbox(H: H, W: W, { mask[$0] > 0.5 }) else { return views }
        let pw = dec.width, ph = dec.height
        let pb = dec.hasAlpha ? bbox(H: ph, W: pw, { dec.rgba[$0 * 4 + 3] > 0.5 }) : (0, pw - 1, 0, ph - 1)
        guard let pb else { return views }

        // Resample the photo's object box onto the silhouette box (bilinear), RGBA.
        func aligned(mirror: Bool) -> [Float] {
            var out = [Float](repeating: 0, count: H * W * 4)
            let bw = Float(mb.1 - mb.0 + 1), bh = Float(mb.3 - mb.2 + 1)
            let sw = Float(pb.1 - pb.0 + 1), sh = Float(pb.3 - pb.2 + 1)
            for y in mb.2 ... mb.3 {
                let sy = Float(pb.2) + (Float(y - mb.2) + 0.5) / bh * sh - 0.5
                for x in mb.0 ... mb.1 {
                    var u = (Float(x - mb.0) + 0.5) / bw
                    if mirror { u = 1 - u }
                    let sx = Float(pb.0) + u * sw - 0.5
                    let x0 = max(0, min(pw - 1, Int(sx.rounded(.down)))), y0 = max(0, min(ph - 1, Int(sy.rounded(.down))))
                    let x1 = min(pw - 1, x0 + 1), y1 = min(ph - 1, y0 + 1)
                    let fx = max(0, min(1, sx - Float(x0))), fy = max(0, min(1, sy - Float(y0)))
                    for c in 0 ..< 4 {
                        let a = dec.rgba[(y0 * pw + x0) * 4 + c], b = dec.rgba[(y0 * pw + x1) * 4 + c]
                        let d = dec.rgba[(y1 * pw + x0) * 4 + c], e = dec.rgba[(y1 * pw + x1) * 4 + c]
                        out[(y * W + x) * 4 + c] = (a * (1 - fx) + b * fx) * (1 - fy) + (d * (1 - fx) + e * fx) * fy
                    }
                    if !dec.hasAlpha { out[(y * W + x) * 4 + 3] = 1 }
                }
            }
            return out
        }

        let gen = views[front].asType(.float32).reshaped([H * W * 3]).asArray(Float.self)
        func correlation(_ ph: [Float]) -> Float {
            var sx: Float = 0, sy: Float = 0, sxx: Float = 0, syy: Float = 0, sxy: Float = 0, n: Float = 0
            for i in 0 ..< H * W where mask[i] > 0.5 && ph[i * 4 + 3] > 0.5 {
                let a = (gen[i * 3] + gen[i * 3 + 1] + gen[i * 3 + 2]) / 3
                let b = (ph[i * 4] + ph[i * 4 + 1] + ph[i * 4 + 2]) / 3
                sx += a; sy += b; sxx += a * a; syy += b * b; sxy += a * b; n += 1
            }
            guard n > 100 else { return 0 }
            let cov = sxy / n - sx / n * sy / n
            let va = sxx / n - (sx / n) * (sx / n), vb = syy / n - (sy / n) * (sy / n)
            return cov / max(1e-8, (va * vb).squareRoot())
        }
        let straight = aligned(mirror: false), mirrored = aligned(mirror: true)
        let cs = correlation(straight), cm = correlation(mirrored)
        let photo = cm > cs ? mirrored : straight
        guard max(cs, cm) >= minCorrelation else { return views }

        // Per-channel mean/std of generated front vs photo inside the overlap.
        var mg = [Float](repeating: 0, count: 3), mp = mg, vg = mg, vp = mg
        var n: Float = 0
        for i in 0 ..< H * W where mask[i] > 0.5 && photo[i * 4 + 3] > 0.5 {
            for c in 0 ..< 3 {
                let g = gen[i * 3 + c], p = photo[i * 4 + c]
                mg[c] += g; mp[c] += p; vg[c] += g * g; vp[c] += p * p
            }
            n += 1
        }
        for c in 0 ..< 3 {
            mg[c] /= n; mp[c] /= n
            vg[c] = max(1e-6, vg[c] / n - mg[c] * mg[c]).squareRoot()
            vp[c] = max(1e-6, vp[c] / n - mp[c] * mp[c]).squareRoot()
        }
        let gain = MLXArray((0 ..< 3).map { min(3, vp[$0] / vg[$0]) }).reshaped([1, 1, 3])
        let mgA = MLXArray(mg).reshaped([1, 1, 3]), mpA = MLXArray(mp).reshaped([1, 1, 3])

        var out = views.map { v -> MLXArray in clip((v - mgA) * gain + mpA, min: 0, max: 1) }
        if pasteFront {
            // Feather: silhouette coverage box-blurred, so the paste fades out before the outline.
            let r = max(2, H / 128)
            let soft = MeshRender.boxBlur(silhouette.asType(.float32).reshaped([H, W, 1]), r)
            let feather = clip((soft - 0.5) * 2, min: 0, max: 1)
            let pa = MLXArray(photo, [H, W, 4])
            let alpha = pa[0..., 0..., 3...] * feather
            out[front] = out[front] * (1 - alpha) + pa[0..., 0..., ..<3] * alpha
        }
        return out
    }

    /// Inclusive bounding box (xmin, xmax, ymin, ymax) of pixels where `inside(index)`.
    static func bbox(H: Int, W: Int, _ inside: (Int) -> Bool) -> (Int, Int, Int, Int)? {
        var x0 = W, x1 = -1, y0 = H, y1 = -1
        for y in 0 ..< H {
            for x in 0 ..< W where inside(y * W + x) {
                x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y)
            }
        }
        return x1 < 0 ? nil : (x0, x1, y0, y1)
    }
}
