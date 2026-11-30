import Foundation

struct CheckFailure: Error, CustomStringConvertible {
    let file: StaticString
    let line: UInt
    let message: String
    var description: String { "\(file):\(line): \(message)" }
}

func checkEqual<T: Equatable>(_ actual: T, _ expected: T,
                              _ message: String = "",
                              file: StaticString = #filePath, line: UInt = #line) throws {
    if actual != expected {
        throw CheckFailure(file: file, line: line,
                           message: "\(message) expected \(expected), got \(actual)")
    }
}

func check(_ condition: @autoclosure () -> Bool, _ message: String,
           file: StaticString = #filePath, line: UInt = #line) throws {
    if !condition() {
        throw CheckFailure(file: file, line: line, message: message)
    }
}

func runModelChoiceChecks() throws {
    try checkEqual(
        ModelChoice.shape(storedRaw: nil, installed: [.shapeLarge, .paintLarge], preferred: .shapeLarge),
        .run(.shapeLarge, persist: true))

    try checkEqual(
        ModelChoice.shape(storedRaw: nil, installed: [.shapeSmall, .shapeLarge], preferred: .shapeLarge),
        .run(.shapeLarge, persist: true))

    try checkEqual(
        ModelChoice.shape(storedRaw: nil, installed: [.shapeSmall, .shapeLarge], preferred: nil),
        .run(.shapeSmall, persist: true))

    try checkEqual(
        ModelChoice.shape(storedRaw: nil, installed: [.shapeLarge], preferred: .shapeSmall),
        .run(.shapeLarge, persist: true))

    try checkEqual(
        ModelChoice.shape(storedRaw: "small", installed: [.shapeLarge], preferred: nil),
        .unavailable(
            message: "Small shape model isn't installed. Switch to Large or install it.",
            openManager: false))

    let none = ModelChoice.shape(storedRaw: "small", installed: [], preferred: nil)
    guard case .unavailable(_, true) = none else {
        throw CheckFailure(file: #filePath, line: #line, message: "expected the model manager, got \(none)")
    }

    try checkEqual(
        ModelChoice.shape(storedRaw: "large", installed: [.shapeLarge], preferred: .shapeSmall),
        .run(.shapeLarge, persist: false))

    try checkEqual(
        ModelChoice.paint(storedRaw: nil, installed: [.shapeLarge, .paintLarge], preferred: .paintLarge),
        .run(.paintLarge, persist: true))

    try checkEqual(
        ModelChoice.paint(storedRaw: "small", installed: [.paintLarge], preferred: nil),
        .unavailable(
            message: "Color paint model isn't installed. Switch to PBR or install it.",
            openManager: false))

    var state = AppState()
    _ = AppReducer.reduce(&state, .bootScanned(legacyLayoutDetected: false, report: BootReport()))
    _ = AppReducer.reduce(&state, .onboardingAdvanced)
    let effects = AppReducer.reduce(&state, .onboardingStartDownload(ModelCatalog.bestQuality))
    try checkEqual(state.preferredShape, .shapeLarge)
    try checkEqual(state.preferredPaint, .paintLarge)
    try check(effects.contains(.persistModelPreference(shape: .shapeLarge, paint: .paintLarge)),
              "best quality should persist the large pair")

    var booted = AppState()
    _ = AppReducer.reduce(&booted, .bootScanned(
        legacyLayoutDetected: false,
        report: BootReport(
            installed: [.shapeLarge, .paintLarge],
            onboardingComplete: true,
            preferredShape: .shapeLarge,
            preferredPaint: .paintLarge)))
    try checkEqual(booted.phase, .ready)
    try checkEqual(booted.preferredShape, .shapeLarge)
    try checkEqual(booted.preferredPaint, .paintLarge)

    let small = ModelCatalog.model(.shapeSmall).detail
    let large = ModelCatalog.model(.shapeLarge).detail
    try check(small.contains("~52 s"), "small detail should cite ~52 s, got \(small)")
    try check(!small.contains("~5 s"), "small detail still says ~5 s: \(small)")
    try check(large.contains("~57 s"), "large detail should cite ~57 s, got \(large)")
}

func runPaintQuantChecks() throws {
    let linear = "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight"
    try check(PaintQuant.shouldQuantizeLinear(key: linear, rank: 2, inputDimension: 320),
              "UNet attention linear should quantize")
    try check(!PaintQuant.shouldQuantizeLinear(key: "mid_block.resnets.0.norm1.weight", rank: 1, inputDimension: 320),
              "norms stay fp16")
    try check(!PaintQuant.shouldQuantizeLinear(key: "conv_in.weight", rank: 4, inputDimension: 320),
              "convolutions stay fp16")
    try check(!PaintQuant.shouldQuantizeLinear(key: "embeddings.position_embeddings.weight", rank: 2, inputDimension: 64),
              "embeddings stay fp16")
    try check(!PaintQuant.shouldQuantizeLinear(key: linear, rank: 2, inputDimension: 100),
              "input dim must divide the group size")

    let sibling = PaintQuant.quantizedSibling(
        fp16Path: "/models/paint-large/unet/diffusion_pytorch_model.safetensors", bits: 8)
    try check(sibling.hasSuffix("diffusion_pytorch_model.q8.safetensors"), sibling)
    try check(sibling.contains("/unet/"), sibling)

    let project = Project(name: "chair")
    try checkEqual(project.resolvedPaintSettings.quant, Quantization.int8)
    var advanced = project
    advanced.paintAdvanced = true
    advanced.paintQuant = .int4
    try checkEqual(advanced.resolvedPaintSettings.quant, Quantization.int4)
}

func runPlainScheduleChecks() throws {
    try checkEqual(PlainDiTSchedule.skip(layer: 0, depth: 21), .push)
    try checkEqual(PlainDiTSchedule.skip(layer: 10, depth: 21), .midpoint)
    try checkEqual(PlainDiTSchedule.skip(layer: 11, depth: 21), .pop)
    try check(!PlainDiTSchedule.usesMoE(layer: 14, depth: 21, moeLayers: 6), "layer 14 is still an MLP")
    try check(PlainDiTSchedule.usesMoE(layer: 15, depth: 21, moeLayers: 6), "the last 6 blocks are MoE")
    try check(PlainDiTSchedule.usesMoE(layer: 20, depth: 21, moeLayers: 6), "the final block is MoE")

    let shape21 = ModelCatalog.model(.shape21)
    try checkEqual(shape21.repo, "dgrauet/hunyuan3d-2.1-mlx")
    let dit = shape21.files.first { $0.path == "dit.safetensors" }
    try check(dit?.acceptsAnyPayload == false, "2.1 DiT is a pinned download")
    try check(shape21.files.contains { $0.path == "vae.safetensors" && !$0.acceptsAnyPayload },
              "2.1 VAE is a pinned download")
    try check(shape21.files.contains { $0.path == "image_encoder.safetensors" && !$0.acceptsAnyPayload },
              "2.1 image encoder is a pinned download")
    if let dit {
        let url = shape21.remoteURL(for: dit).absoluteString
        try check(url.contains("dgrauet/hunyuan3d-2.1-mlx/resolve/5b1cf9ae1114c0b046d9385fd4f5ac6570df5287/dit.safetensors"),
                  url)
    }
    try checkEqual(
        Shape21Layout.storageKey(file: "dit.safetensors", tensor: "dit.blocks.0.attn1.to_q.weight"),
        "model.blocks.0.attn1.to_q.weight")
    try checkEqual(
        Shape21Layout.storageKey(file: "vae.safetensors", tensor: "vae.post_kl.weight"),
        "vae.post_kl.weight")
    try checkEqual(
        Shape21Layout.storageKey(file: "image_encoder.safetensors",
                                 tensor: "image_encoder.embeddings.cls_token"),
        "conditioner.main_image_encoder.model.embeddings.cls_token")
    try check(!ModelCatalog.everything.contains(.shape21), "onboarding everything stays the original four")
    try checkEqual(ShapeModel(modelID: .shape21), .v21)
}
