import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Pre-paint reference image delighter: flattens harsh directional shadows and
/// specular glare using a Retinex / low-frequency illumination normalization pass
/// while preserving chromaticity and alpha transparency.
enum ImageDelighter {
    /// Delight `sourceURL` and write a clean RGBA PNG to `destURL`.
    /// Returns true on success; callers can fall back to `sourceURL` on failure.
    @discardableResult
    static func delight(imageURL sourceURL: URL, to destURL: URL, strength: Float = 0.65) -> Bool {
        guard let src = CGImageSourceCreateWithURL(sourceURL as CFURL, nil),
              let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return false }
        guard let outCG = delight(cgImage: cg, strength: strength) else { return false }
        let outData = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(outData, UTType.png.identifier as CFString, 1, nil) else {
            return false
        }
        CGImageDestinationAddImage(dest, outCG, nil)
        guard CGImageDestinationFinalize(dest) else { return false }
        do {
            try (outData as Data).write(to: destURL, options: .atomic)
            return true
        } catch {
            return false
        }
    }

    static func delight(cgImage: CGImage, strength: Float = 0.65) -> CGImage? {
        let w = cgImage.width, h = cgImage.height
        guard w > 4, h > 4 else { return cgImage }
        let s = min(max(strength, 0), 1)
        guard s > 0.01 else { return cgImage }

        let ci = CIImage(cgImage: cgImage)
        let extent = ci.extent
        let radius = max(12.0, Double(min(w, h)) * 0.08)

        // 1. Estimate smooth low-frequency illumination via clamped Gaussian blur.
        let blurred = ci.clampedToExtent()
            .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: radius])
            .cropped(to: extent)

        // 2. Lift shadows & roll off harsh highlights while preserving hue/saturation.
        let shadowHighlight = ci.applyingFilter("CIHighlightShadowAdjust", parameters: [
            "inputShadowAmount": Double(0.55 * s),
            "inputHighlightAmount": Double(1.0 - 0.35 * s),
        ])

        // 3. Softly normalize luminance against the blurred illumination field in CPU buffer
        //    so alpha stays 100% exact and chromaticity never shifts.
        let ctx = CIContext(options: [.useSoftwareRenderer: false])
        guard let baseCG = ctx.createCGImage(shadowHighlight, from: extent),
              let blurCG = ctx.createCGImage(blurred, from: extent) else {
            return ctx.createCGImage(shadowHighlight, from: extent)
        }

        let count = w * h
        var baseRGBA = [UInt8](repeating: 0, count: count * 4)
        var blurRGBA = [UInt8](repeating: 0, count: count * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        let info = CGImageAlphaInfo.premultipliedLast.rawValue
        guard let bCtx = CGContext(data: &baseRGBA, width: w, height: h, bitsPerComponent: 8,
                                   bytesPerRow: w * 4, space: cs, bitmapInfo: info),
              let lCtx = CGContext(data: &blurRGBA, width: w, height: h, bitsPerComponent: 8,
                                   bytesPerRow: w * 4, space: cs, bitmapInfo: info) else {
            return baseCG
        }
        bCtx.draw(baseCG, in: CGRect(x: 0, y: 0, width: w, height: h))
        lCtx.draw(blurCG, in: CGRect(x: 0, y: 0, width: w, height: h))

        // Compute mean foreground luminance as the target neutral illumination.
        var lumaSum: Double = 0
        var fgCount: Double = 0
        for i in 0..<count where baseRGBA[i * 4 + 3] > 16 {
            let r = Double(baseRGBA[i * 4]) / 255.0
            let g = Double(baseRGBA[i * 4 + 1]) / 255.0
            let b = Double(baseRGBA[i * 4 + 2]) / 255.0
            lumaSum += 0.299 * r + 0.587 * g + 0.114 * b
            fgCount += 1
        }
        let targetLuma = Float(fgCount > 0 ? lumaSum / fgCount : 0.5)
        let blend = s * 0.45

        for i in 0..<count {
            let a = baseRGBA[i * 4 + 3]
            if a == 0 { continue }
            let br = Float(blurRGBA[i * 4]) / 255.0
            let bg = Float(blurRGBA[i * 4 + 1]) / 255.0
            let bb = Float(blurRGBA[i * 4 + 2]) / 255.0
            let localLuma = max(0.08, 0.299 * br + 0.587 * bg + 0.114 * bb)
            let gain = 1.0 + blend * (min(max(targetLuma / localLuma, 0.65), 1.55) - 1.0)
            for ch in 0..<3 {
                let v = Float(baseRGBA[i * 4 + ch]) * gain
                baseRGBA[i * 4 + ch] = UInt8(min(max(v + 0.5, 0), 255))
            }
        }

        let data = Data(baseRGBA)
        guard let provider = CGDataProvider(data: data as CFData) else { return baseCG }
        return CGImage(
            width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
            space: cs, bitmapInfo: CGBitmapInfo(rawValue: info),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ) ?? baseCG
    }
}
