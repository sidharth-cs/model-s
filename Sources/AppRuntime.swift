import Foundation
import Observation

/// The impure shell around the pure core: owns AppState, feeds every event
/// through AppReducer, and executes the returned effects against the real world
/// (ProjectStore files, DownloadManager network, EngineArbiter + engines).
/// Views observe this object; all UI intents come through `dispatch` or the
/// convenience methods below.
@MainActor
@Observable
final class AppRuntime {
    private(set) var state = AppState()
    let store: ProjectStore

    /// Latest streamed preview mesh per project (shape denoise). Transient view
    /// data, token-guarded against stale engine callbacks.
    private(set) var shapePreviews: [Project.ID: URL] = [:]
    /// Latest streamed multiview grid per project (paint denoise).
    private(set) var paintViewPreviews: [Project.ID: URL] = [:]
    /// Bumped when generation is requested without weights — the UI routes to
    /// Settings → Models (§4.9 weightsMissing: never a bare error).
    private(set) var modelManagerSignal = 0
    /// Why Generate or Paint did not start. Set when the saved slot is missing.
    private(set) var modelNotices: [Project.ID: String] = [:]

    /// What the most recent run per project was configured with (recorded at staging,
    /// kept after failure) — feeds the failure-details popover (§4.9 engineFailed).
    struct RunDetails: Equatable {
        var model: String
        var seed: UInt64?
    }
    private(set) var lastShapeRunDetails: [Project.ID: RunDetails] = [:]
    private(set) var lastPaintRunDetails: [Project.ID: RunDetails] = [:]

    // MARK: - batch queue (one-by-one: import → bg-remove → shape → paint)

    struct BatchItem: Identifiable, Equatable, Codable {
        enum Phase: Equatable, Codable {
            case queued
            case removingBackground
            case generatingShape
            /// Shape committed; paint runs after every shape is done, so the shape and
            /// paint models each load once per batch instead of once per item.
            case awaitingPaint
            case painting
            case done
            case failed(String)

            var isTerminal: Bool {
                switch self {
                case .done, .failed: return true
                default: return false
                }
            }

            var label: String {
                switch self {
                case .queued: return "Queued"
                case .removingBackground: return "Removing background…"
                case .generatingShape: return "Generating shape…"
                case .awaitingPaint: return "Waiting to paint"
                case .painting: return "Painting…"
                case .done: return "Done"
                case .failed: return "Failed"
                }
            }
        }

        let id: Project.ID
        let imageURL: URL
        let name: String
        var phase: Phase
    }

    private(set) var batchItems: [BatchItem] = []
    private(set) var isBatchRunning = false
    @ObservationIgnored private var batchActiveIndex: Int? = nil
    @ObservationIgnored private var batchRemoveBackground = true
    @ObservationIgnored private var batchPaintEnabled = true
    @ObservationIgnored private var batchExportDirectory: URL? = nil
    @ObservationIgnored private var batchNormalizeAndGround = true

    @ObservationIgnored private let shapeEngine = ShapeEngine()
    @ObservationIgnored private let paintEngine = PaintEngine()
    @ObservationIgnored private let trellisEngine = TrellisEngine()
    private(set) var trellisRunningProject: Project.ID? = nil
    private(set) var trellisStatus: String? = nil
    private(set) var trellisLastOutputGLB: [Project.ID: URL] = [:]
    @ObservationIgnored private var activeTrellisRun: TrellisEngine.Run? = nil
    @ObservationIgnored private let arbiter: EngineArbiter
    @ObservationIgnored private var downloads: DownloadManager!
    @ObservationIgnored private let bridge = EventBridge()

    @ObservationIgnored private var stagedShapes: [Project.ID: (token: UInt64, run: ProjectStore.StagedShapeRun)] = [:]
    @ObservationIgnored private var stagedPaints: [Project.ID: (token: UInt64, run: ProjectStore.StagedPaintRun)] = [:]
    @ObservationIgnored private var engineRuns: [JobKey: any CancellableRun] = [:]

    @ObservationIgnored private var eventQueue: [AppEvent] = []
    @ObservationIgnored private var draining = false
    @ObservationIgnored private var booted = false

    private static let onboardingKey = "onboardingComplete"
    private static let intentsKey = "installIntents"
    private static let preferredShapeKey = "preferredShapeModel"
    private static let preferredPaintKey = "preferredPaintModel"

    init(store: ProjectStore? = nil) {
        self.store = store ?? ProjectStore()
        let shape = shapeEngine
        let paint = paintEngine
        arbiter = EngineArbiter(evictors: [
            .shape: { await shape.evictAndWait() },
            .paint: { await paint.evictAndWait() },
        ])
        downloads = DownloadManager(
            configuration: .init(rootDir: ModelStore.modelsRoot),
            emit: { [bridge] event in bridge.send(event) })
        bridge.runtime = self
        loadPersistedBatch()
    }

    /// Forwards events from background subsystems onto the main actor without
    /// retaining the runtime before it finishes initializing.
    final class EventBridge: @unchecked Sendable {
        weak var runtime: AppRuntime?
        func send(_ event: AppEvent) {
            Task { @MainActor in self.runtime?.dispatch(event) }
        }
    }

    // MARK: - boot (§4.1)

    func bootIfNeeded() {
        guard !booted else { return }
        booted = true
        let downloads = downloads!
        Task.detached(priority: .userInitiated) { [bridge] in
            let legacy = ModelStore.legacyLayoutExists
            let report = Self.scanBootReport(downloads: downloads)
            bridge.send(.bootScanned(legacyLayoutDetected: legacy, report: report))
        }
    }

    private nonisolated static func scanBootReport(downloads: DownloadManager) -> BootReport {
        var report = BootReport()
        report.onboardingComplete = UserDefaults.standard.bool(forKey: onboardingKey)
        report.preferredShape = UserDefaults.standard.string(forKey: preferredShapeKey)
            .flatMap(ModelID.init(rawValue:))
        report.preferredPaint = UserDefaults.standard.string(forKey: preferredPaintKey)
            .flatMap(ModelID.init(rawValue:))
        let intents = Set((UserDefaults.standard.stringArray(forKey: intentsKey) ?? [])
            .compactMap(ModelID.init(rawValue:)))
        for model in ModelID.allCases {
            if downloads.isInstalledOnDisk(model) {
                report.installed.insert(model)
            } else if intents.contains(model) || downloads.hasPartialData(for: model) {
                report.resumable[model] = downloads.resumableBytes(for: model)
            }
        }
        return report
    }

    // MARK: - dispatch loop

    /// FIFO event processing: effects may synchronously produce follow-up events
    /// (e.g. staging), which queue behind the current reduction instead of
    /// recursing — keeps ordering deterministic.
    func dispatch(_ event: AppEvent) {
        eventQueue.append(event)
        guard !draining else { return }
        draining = true
        while !eventQueue.isEmpty {
            let next = eventQueue.removeFirst()
            let effects = AppReducer.reduce(&state, next)
            for effect in effects { perform(effect) }
            handleBatchEvent(next)
        }
        draining = false
    }

    // MARK: - batch queue orchestration

    func startBatch(imageURLs: [URL], removeBackground: Bool,
                    shapeModel: ShapeModel, shapeQuality: QualityPreset,
                    paintEnabled: Bool, paintModel: PaintModel, paintQuality: PaintQuality,
                    exportDirectory: URL? = nil, normalizeAndGround: Bool = true) {
        guard !imageURLs.isEmpty, !isBatchRunning else { return }
        batchRemoveBackground = removeBackground
        batchPaintEnabled = paintEnabled
        batchExportDirectory = exportDirectory
        batchNormalizeAndGround = normalizeAndGround

        var items: [BatchItem] = []
        items.reserveCapacity(imageURLs.count)
        for url in imageURLs {
            let project = store.newProject()
            let stem = url.deletingPathExtension().lastPathComponent
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !stem.isEmpty { store.rename(project.id, to: stem) }
            store.setShapeModel(shapeModel, for: project.id)
            store.setQuality(shapeQuality, for: project.id)
            store.setAdvancedMode(false, for: project.id)
            store.setPaintModel(paintModel, for: project.id)
            store.setPaintQuality(paintQuality, for: project.id)
            store.setPaintAdvanced(false, for: project.id)
            // Copy the photo in now so queued items show their image; background
            // removal (Vision) is deferred until the item's turn.
            store.setRemoveBackground(false, for: project.id)
            store.setImage(fromURL: url, for: project.id)
            items.append(BatchItem(id: project.id, imageURL: url,
                                   name: stem.isEmpty ? project.name : stem, phase: .queued))
        }
        batchItems = items
        batchActiveIndex = nil
        isBatchRunning = true
        persistBatch()
        advanceBatch()
    }

    func resumeBatch() {
        guard !isBatchRunning, batchHasQueued else { return }
        isBatchRunning = true
        persistBatch()
        advanceBatch()
    }

    func retryFailedBatch() {
        guard !isBatchRunning else { return }
        var any = false
        for i in batchItems.indices {
            if case .failed = batchItems[i].phase {
                batchItems[i].phase = .queued
                any = true
            }
        }
        guard any else { return }
        isBatchRunning = true
        persistBatch()
        advanceBatch()
    }

    var batchFailedCount: Int {
        batchItems.filter { if case .failed = $0.phase { return true }; return false }.count
    }

    var batchHasQueued: Bool {
        batchItems.contains { $0.phase == .queued || $0.phase == .awaitingPaint }
    }

    private struct PersistedBatch: Codable {
        var items: [BatchItem]
        var removeBackground: Bool
        var paintEnabled: Bool
        var exportDirectoryPath: String?
        var normalizeAndGround: Bool
    }

    private static var batchStateURL: URL {
        let base = FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Modelr", isDirectory: true)
        try? FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        return base.appendingPathComponent("batch_queue.json")
    }

    private func persistBatch() {
        if batchItems.isEmpty {
            try? FileManager.default.removeItem(at: Self.batchStateURL)
            return
        }
        let snap = PersistedBatch(
            items: batchItems,
            removeBackground: batchRemoveBackground,
            paintEnabled: batchPaintEnabled,
            exportDirectoryPath: batchExportDirectory?.path,
            normalizeAndGround: batchNormalizeAndGround
        )
        if let data = try? JSONEncoder().encode(snap) {
            try? data.write(to: Self.batchStateURL, options: .atomic)
        }
    }

    private func loadPersistedBatch() {
        guard let data = try? Data(contentsOf: Self.batchStateURL),
              let snap = try? JSONDecoder().decode(PersistedBatch.self, from: data),
              !snap.items.isEmpty else { return }
        batchRemoveBackground = snap.removeBackground
        batchPaintEnabled = snap.paintEnabled
        batchExportDirectory = snap.exportDirectoryPath.map { URL(fileURLWithPath: $0) }
        batchNormalizeAndGround = snap.normalizeAndGround
        // Reset any interrupted in-progress items back to queued so the user can Resume.
        batchItems = snap.items.map { item in
            var copy = item
            switch copy.phase {
            case .awaitingPaint, .painting: copy.phase = .awaitingPaint   // shape already committed
            case _ where !copy.phase.isTerminal: copy.phase = .queued
            default: break
            }
            return copy
        }
    }

    func cancelBatch() {
        guard isBatchRunning else { return }
        if let idx = batchActiveIndex, idx < batchItems.count {
            let pid = batchItems[idx].id
            cancelShape(pid)
            cancelPaint(pid)
            if !batchItems[idx].phase.isTerminal {
                batchItems[idx].phase = .failed("Cancelled")
            }
        }
        for i in batchItems.indices where !batchItems[i].phase.isTerminal {
            batchItems[i].phase = .failed("Cancelled")
        }
        batchActiveIndex = nil
        isBatchRunning = false
        persistBatch()
    }

    func dismissBatchSummary() {
        guard !isBatchRunning else { return }
        batchItems = []
        batchActiveIndex = nil
        persistBatch()
    }

    // MARK: - TRELLIS.2 (O-Voxel) local runner

    func runTrellis2(for projectID: Project.ID) {
        guard trellisRunningProject == nil,
              let project = store.project(projectID),
              let imageURL = store.imageURL(for: project) else { return }
        let dir = store.folder(for: projectID)
        let prefix = dir.appendingPathComponent("trellis2_\(UUID().uuidString.prefix(8))")
        trellisRunningProject = projectID
        trellisStatus = "Starting TRELLIS.2 (O-Voxel)…"
        let seed = project.seed ?? UInt64.random(in: 0..<UInt64(UInt32.max))
        activeTrellisRun = trellisEngine.generateGLB(
            imageURL: imageURL, outPrefix: prefix,
            pipelineType: "512", textureSize: 1024, seed: seed,
            onLog: { [weak self] line in
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { return }
                Task { @MainActor in self?.trellisStatus = trimmed }
            },
            onFinish: { [weak self] result in
                Task { @MainActor in
                    guard let self else { return }
                    self.trellisRunningProject = nil
                    self.activeTrellisRun = nil
                    switch result {
                    case .success(let glbURL):
                        self.trellisStatus = "TRELLIS.2 GLB ready: \(glbURL.lastPathComponent)"
                        self.trellisLastOutputGLB[projectID] = glbURL
                    case .failure(let error):
                        self.trellisStatus = "TRELLIS.2 failed: \(error.localizedDescription)"
                    }
                }
            }
        )
    }

    func cancelTrellis2() {
        activeTrellisRun?.cancel()
        activeTrellisRun = nil
        trellisRunningProject = nil
        trellisStatus = nil
    }

    var batchCompletedCount: Int {
        batchItems.filter { $0.phase.isTerminal }.count
    }

    var batchActiveItem: BatchItem? {
        guard let idx = batchActiveIndex, idx < batchItems.count else { return nil }
        return batchItems[idx]
    }

    private func advanceBatch() {
        guard isBatchRunning else { return }
        guard let nextIdx = batchItems.firstIndex(where: { $0.phase == .queued }) else {
            // Phase 2: every shape is done, paint the items that are waiting.
            if let paintIdx = batchItems.firstIndex(where: { $0.phase == .awaitingPaint }) {
                startBatchPaint(paintIdx)
                return
            }
            batchActiveIndex = nil
            isBatchRunning = false
            persistBatch()
            return
        }
        batchActiveIndex = nextIdx
        let item = batchItems[nextIdx]
        store.selection = item.id
        batchItems[nextIdx].phase = batchRemoveBackground ? .removingBackground : .generatingShape
        persistBatch()

        // Import image + run Vision background removal asynchronously on next runloop turn
        // so the sidebar/UI updates immediately before Vision processes the photo.
        Task { @MainActor [weak self] in
            guard let self, self.isBatchRunning, self.batchActiveIndex == nextIdx else { return }
            // Older persisted batches imported lazily; fall back for those.
            if self.store.project(item.id)?.sourceImageName == nil {
                self.store.setImage(fromURL: item.imageURL, for: item.id)
            }
            self.store.setRemoveBackground(self.batchRemoveBackground, for: item.id)
            guard self.store.imageURL(for: self.store.project(item.id) ?? Project(name: "")) != nil else {
                self.batchItems[nextIdx].phase = .failed("Couldn't import image.")
                self.advanceBatch()
                return
            }
            self.batchItems[nextIdx].phase = .generatingShape
            self.requestGenerate(item.id)
            if self.state.shapeState(item.id) == .idle {
                self.batchItems[nextIdx].phase = .failed("Shape model unavailable.")
                self.advanceBatch()
            }
        }
    }

    private func startBatchPaint(_ idx: Int) {
        batchActiveIndex = idx
        let id = batchItems[idx].id
        store.selection = id
        batchItems[idx].phase = .painting
        persistBatch()
        // This runs inside the dispatch loop, where requestPaint's event only queues.
        // Check on the next turn, once the reducer has taken it (same as the shape path);
        // checking now saw .idle and marked every item done at once.
        Task { @MainActor [weak self] in
            guard let self, self.isBatchRunning, self.batchActiveIndex == idx else { return }
            self.requestPaint(id)
            if self.state.paintState(id) == .idle {
                self.batchItems[idx].phase = .failed("Paint model unavailable.")
                self.advanceBatch()
            }
        }
    }

    private func handleBatchEvent(_ event: AppEvent) {
        guard isBatchRunning, let idx = batchActiveIndex, idx < batchItems.count else { return }
        let activeID = batchItems[idx].id

        switch event {
        case .shapeCommitFinished(let project, _, let error) where project == activeID:
            if let error {
                batchItems[idx].phase = .failed(error)
                advanceBatch()
            } else if batchPaintEnabled {
                batchItems[idx].phase = .awaitingPaint
                advanceBatch()
            } else {
                autoExportBatchItem(projectID: activeID, name: batchItems[idx].name)
                batchItems[idx].phase = .done
                advanceBatch()
            }

        case .shapeStaged(let project, _, let error) where project == activeID && error != nil:
            batchItems[idx].phase = .failed(error ?? "Shape staging failed.")
            advanceBatch()

        case .shapeEngineFinished(let project, _, let result) where project == activeID:
            switch result {
            case .failure(let msg):
                batchItems[idx].phase = .failed(msg)
                advanceBatch()
            case .cancelled:
                batchItems[idx].phase = .failed("Cancelled")
                advanceBatch()
            case .success:
                break // wait for shapeCommitFinished
            }

        case .paintCommitFinished(let project, _, let error) where project == activeID:
            if error == nil {
                autoExportBatchItem(projectID: activeID, name: batchItems[idx].name)
            }
            batchItems[idx].phase = error.map { .failed($0) } ?? .done
            advanceBatch()

        case .paintStaged(let project, _, let error) where project == activeID && error != nil:
            batchItems[idx].phase = .failed(error ?? "Paint staging failed.")
            advanceBatch()

        case .paintUnwrapFinished(let project, _, let error) where project == activeID && error != nil:
            batchItems[idx].phase = .failed(error ?? "Paint prep failed.")
            advanceBatch()

        case .paintEngineFinished(let project, _, let result) where project == activeID:
            switch result {
            case .failure(let msg):
                batchItems[idx].phase = .failed(msg)
                advanceBatch()
            case .cancelled:
                batchItems[idx].phase = .failed("Cancelled")
                advanceBatch()
            case .success:
                break // wait for paintCommitFinished
            }

        default:
            break
        }
    }

    /// Exports the finished batch item's current generation as `<name>.glb` into
    /// `batchExportDirectory` (with albedo, MR, normal, and AO maps embedded).
    private func autoExportBatchItem(projectID: Project.ID, name: String) {
        guard let dir = batchExportDirectory,
              let project = store.project(projectID),
              let content = store.currentViewerContent(for: project) else { return }
        let meshURL: URL
        let texture: URL?
        let mr: URL?
        let normal: URL?
        let ao: URL?
        switch content {
        case .pbrMesh(let m, let albedo, let mrmap, let nrm, let aomap):
            meshURL = m; texture = albedo; mr = mrmap; normal = nrm; ao = aomap
        case .texturedMesh(let m, let tex, let nrm, let aomap):
            meshURL = m; texture = tex; mr = nil; normal = nrm; ao = aomap
        case .mesh(let m):
            meshURL = m; texture = nil; mr = nil; normal = nil; ao = nil
        case .points:
            return
        }
        let safe = name
            .replacingOccurrences(of: "/", with: "-")
            .replacingOccurrences(of: ":", with: "-")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let base = safe.isEmpty ? projectID.uuidString : safe
        var dest = dir.appendingPathComponent("\(base).glb")
        var suffix = 2
        while FileManager.default.fileExists(atPath: dest.path) {
            dest = dir.appendingPathComponent("\(base)_\(suffix).glb")
            suffix += 1
        }
        let normalize = batchNormalizeAndGround
        DispatchQueue.global(qos: .utility).async {
            try? MeshExporter.export(
                meshURL: meshURL, texture: texture, metallicRoughness: mr,
                normal: normal, ao: ao, normalizeAndGround: normalize,
                format: .glb, to: dest
            )
        }
    }

    // MARK: - UI conveniences

    func requestGenerate(_ id: Project.ID) {
        refreshModelDefaults(id)
        guard let project = store.project(id) else { return }
        switch ModelChoice.shape(storedRaw: project.modelRaw,
                                 installed: installedModelIDs(),
                                 preferred: state.preferredShape) {
        case .run(let model, _):
            dispatch(.shapeGenerateRequested(project: id, model: model))
        case .unavailable(_, let openManager):
            if openManager { showModelManager() }
        }
    }

    func requestPaint(_ id: Project.ID) {
        refreshModelDefaults(id)
        guard let project = store.project(id) else { return }
        switch ModelChoice.paint(storedRaw: project.paintModelRaw,
                                 installed: installedModelIDs(),
                                 preferred: state.preferredPaint) {
        case .run(let model, _):
            dispatch(.paintRequested(project: id, model: model))
        case .unavailable(_, let openManager):
            if openManager { showModelManager() }
        }
    }

    /// Write an unset project's slot from what's installed, and record a notice
    /// when a saved slot is missing. Called when a project opens and before Generate.
    func refreshModelDefaults(_ id: Project.ID) {
        guard let project = store.project(id) else { return }
        let installed = installedModelIDs()
        var notes: [String] = []
        switch ModelChoice.shape(storedRaw: project.modelRaw,
                                 installed: installed,
                                 preferred: state.preferredShape) {
        case .run(let model, true):
            if let shape = ShapeModel(modelID: model) { store.setShapeModel(shape, for: id) }
        case .run:
            break
        case .unavailable(let message, _):
            notes.append(message)
        }
        let paintRaw = store.project(id)?.paintModelRaw
        switch ModelChoice.paint(storedRaw: paintRaw,
                                 installed: installed,
                                 preferred: state.preferredPaint) {
        case .run(let model, true):
            if let paint = PaintModel(modelID: model) { store.setPaintModel(paint, for: id) }
        case .run:
            break
        case .unavailable(let message, _):
            notes.append(message)
        }
        modelNotices[id] = notes.isEmpty ? nil : notes.joined(separator: " ")
    }

    private func installedModelIDs() -> Set<ModelID> {
        Set(ModelID.allCases.filter { state.installState($0).isInstalled })
    }

    func cancelShape(_ id: Project.ID) { dispatch(.shapeCancelRequested(project: id)) }
    func cancelPaint(_ id: Project.ID) { dispatch(.paintCancelRequested(project: id)) }

    /// Cancel whatever is legal to cancel, then remove the project + its files.
    func deleteProject(_ id: Project.ID) {
        dispatch(.shapeCancelRequested(project: id))
        dispatch(.paintCancelRequested(project: id))
        shapePreviews[id] = nil
        paintViewPreviews[id] = nil
        lastShapeRunDetails[id] = nil
        lastPaintRunDetails[id] = nil
        store.delete(id)
    }

    func install(_ model: ModelID) { dispatch(.installRequested(model)) }
    func pauseInstall(_ model: ModelID) { dispatch(.installPauseRequested(model)) }
    func resumeInstall(_ model: ModelID) { dispatch(.installResumeRequested(model)) }
    func removeInstall(_ model: ModelID) { dispatch(.installRemoveRequested(model)) }
    func retryInstall(_ model: ModelID) { dispatch(.installRetryRequested(model)) }
    func importWeights(_ model: ModelID, from folder: URL) {
        dispatch(.importWeightsRequested(model, folder: folder))
    }

    func showModelManager() { modelManagerSignal += 1 }

    var shapeJobs: [Project.ID: ShapeJob] { state.shape }
    var paintJobs: [Project.ID: PaintJob] { state.paint }

    // MARK: - effect execution

    private func perform(_ effect: AppEffect) {
        switch effect {
        // boot / persistence
        case .performMigration:
            let downloads = downloads!
            Task.detached(priority: .userInitiated) { [bridge] in
                ModelStore.performLegacyMigration()
                let report = Self.scanBootReport(downloads: downloads)
                bridge.send(.migrationFinished(report: report))
            }

        case .persistOnboardingComplete:
            UserDefaults.standard.set(true, forKey: Self.onboardingKey)

        case .persistInstallIntents(let intents):
            UserDefaults.standard.set(intents.map(\.rawValue).sorted(), forKey: Self.intentsKey)

        case .persistModelPreference(let shape, let paint):
            if let shape {
                UserDefaults.standard.set(shape.rawValue, forKey: Self.preferredShapeKey)
            } else {
                UserDefaults.standard.removeObject(forKey: Self.preferredShapeKey)
            }
            if let paint {
                UserDefaults.standard.set(paint.rawValue, forKey: Self.preferredPaintKey)
            } else {
                UserDefaults.standard.removeObject(forKey: Self.preferredPaintKey)
            }

        // model install
        case .startDownload(let model, let attempt):
            downloads.start(model, attempt: attempt)

        case .pauseDownload(let model):
            downloads.pause(model)

        case .verifyFiles(let model, let attempt):
            downloads.verify(model, attempt: attempt)

        case .removeModelFiles(let model):
            downloads.removeFiles(for: model)

        case .importWeights(let model, let folder):
            downloads.importWeights(for: model, from: folder)

        // shape job
        case .stageShape(let project, let token):
            do {
                let staged = try store.stageShapeRun(for: project)
                stagedShapes[project] = (token, staged)
                shapePreviews[project] = nil
                lastShapeRunDetails[project] = RunDetails(model: staged.settings.model.label,
                                                          seed: staged.seed)
                dispatch(.shapeStaged(project: project, token: token, error: nil))
            } catch {
                dispatch(.shapeStaged(project: project, token: token,
                                      error: error.localizedDescription))
            }

        case .startShapeEngine(let project, let token):
            startShapeEngine(project: project, token: token)

        case .commitShape(let project, let token):
            guard let (stagedToken, staged) = stagedShapes[project], stagedToken == token else {
                dispatch(.shapeCommitFinished(project: project, token: token,
                                              error: "The run's staged files were lost."))
                break
            }
            stagedShapes[project] = nil
            let error = store.commitShapeRun(staged)
            shapePreviews[project] = nil
            store.clearStreamFiles(for: project)
            dispatch(.shapeCommitFinished(project: project, token: token, error: error))

        case .discardShapeStaging(let project, let token):
            if let (stagedToken, staged) = stagedShapes[project], stagedToken == token {
                stagedShapes[project] = nil
                store.discardShapeRun(staged)
            }
            shapePreviews[project] = nil
            store.clearStreamFiles(for: project)

        // paint job
        case .stagePaint(let project, let token):
            do {
                let staged = try store.stagePaintRun(for: project)
                stagedPaints[project] = (token, staged)
                paintViewPreviews[project] = nil
                // The resolved paint seed (the initial-noise seed the pipeline runs
                // with) — recorded on the version and shown in the failure details.
                lastPaintRunDetails[project] = RunDetails(model: staged.settings.model.label,
                                                          seed: staged.seed)
                dispatch(.paintStaged(project: project, token: token, error: nil))
            } catch {
                dispatch(.paintStaged(project: project, token: token,
                                      error: error.localizedDescription))
            }

        case .unwrapPaintMesh(let project, let token):
            // §4.5 prep: QEM-decimate the shape mesh to the run's face budget before
            // the engine, whose internal xatlas unwrap + rasterizer cost scales with
            // triangle count (the known #1 perf issue — ~238 s to paint a 240k-vert
            // mesh, dominated by unwrap+raster). On decimation failure the original
            // mesh is painted instead — slow but correct. The pipeline still unwraps
            // internally; this stage owns the face budget + early mesh validation.
            guard let (stagedToken, staged) = stagedPaints[project], stagedToken == token else {
                dispatch(.paintUnwrapFinished(project: project, token: token,
                                              error: "The run's staged files were lost."))
                break
            }
            let src = staged.shapeMesh
            let dst = staged.prepMesh
            let budget = staged.settings.faces
            Task.detached(priority: .userInitiated) { [bridge] in
                let outcome = MeshDecimator.decimateMeshFile(at: src, faceBudget: budget, to: dst)
                let error: String?
                switch outcome {
                case .decimated, .unchanged:
                    error = nil
                case .fallback:
                    // Undecimated fallback (§4.5): scrub any partial prep file so
                    // the engine picks up the original mesh.
                    try? FileManager.default.removeItem(at: dst)
                    error = nil
                case .unreadable(let message):
                    error = message                      // genuinely bad mesh → Failed
                }
                bridge.send(.paintUnwrapFinished(project: project, token: token, error: error))
            }

        case .startPaintEngine(let project, let token):
            startPaintEngine(project: project, token: token)

        case .commitPaint(let project, let token):
            guard let (stagedToken, staged) = stagedPaints[project], stagedToken == token else {
                dispatch(.paintCommitFinished(project: project, token: token,
                                              error: "The run's staged files were lost."))
                break
            }
            stagedPaints[project] = nil
            let error = store.commitPaintRun(staged)
            paintViewPreviews[project] = nil
            store.clearPaintStreamFiles(for: project)
            dispatch(.paintCommitFinished(project: project, token: token, error: error))

        case .discardPaintStaging(let project, let token):
            if let (stagedToken, staged) = stagedPaints[project], stagedToken == token {
                stagedPaints[project] = nil
                store.discardPaintRun(staged)
            }
            paintViewPreviews[project] = nil
            store.clearPaintStreamFiles(for: project)

        // engine arbiter
        case .grantEngine(let key):
            Task { [arbiter, bridge] in
                await arbiter.grant(key)                   // evict-then-grant, sequenced
                bridge.send(.engineGranted(key))
            }

        case .cancelEngine(let key):
            engineRuns[key]?.cancel()

        case .releaseEngine(let key):
            engineRuns[key] = nil
            Task { [arbiter] in await arbiter.release(key) }

        // UX routing
        case .openModelManager:
            modelManagerSignal += 1
        }
    }

    // MARK: - engine adapters (callbacks → token-carrying events)

    private func startShapeEngine(project: Project.ID, token: UInt64) {
        let key = JobKey(kind: .shape, project: project, token: token)
        guard let (stagedToken, staged) = stagedShapes[project], stagedToken == token else {
            dispatch(.shapeEngineFinished(project: project, token: token,
                                          result: .failure("The run's staged files were lost.")))
            return
        }
        guard let weights = ModelStore.shapeWeightsFile(for: staged.settings.model) else {
            dispatch(.shapeEngineFinished(project: project, token: token,
                                          result: .failure("\(staged.settings.model.label) weights are no longer installed.")))
            return
        }
        let adapterURL = ModelStore.shapeAdapterFile(for: staged.settings.model)
        if staged.settings.model == .v21smd && adapterURL == nil {
            dispatch(.shapeEngineFinished(project: project, token: token,
                                          result: .failure("2.1 SMD adapter is no longer installed.")))
            return
        }
        let extraURLs = store.project(project).map { store.extraImageURLs(for: $0) } ?? []
        let bridge = bridge
        var run: ShapeEngine.Run!
        run = shapeEngine.generate(
            imageURL: staged.input,
            extraImageURLs: extraURLs,
            output: staged.mesh,
            weightsURL: weights,
            adapterURL: adapterURL,
            quantize: staged.settings.quant.flag,
            steps: staged.settings.steps,
            guidance: Float(staged.settings.guidance),
            resolution: staged.settings.octree,
            seed: staged.seed,
            onProgress: { stage, _, fraction in
                if let mapped = Self.mapShapeStage(stage) {
                    bridge.send(.shapeEngineStage(project: project, token: token,
                                                  stage: mapped, fraction: fraction))
                }
            },
            onPreview: { url in
                Task { @MainActor in
                    guard let self = bridge.runtime,
                          self.state.shape[project]?.token == token else { return }
                    self.shapePreviews[project] = url
                }
            },
            onFinish: { outcome in
                let result: EngineResult
                switch outcome {
                case .success: result = .success
                case .failure(let message):
                    result = run.cancelled ? .cancelled : .failure(message)
                }
                bridge.send(.shapeEngineFinished(project: project, token: token, result: result))
            })
        engineRuns[key] = run
    }

    private func startPaintEngine(project: Project.ID, token: UInt64) {
        let key = JobKey(kind: .paint, project: project, token: token)
        guard let (stagedToken, staged) = stagedPaints[project], stagedToken == token else {
            dispatch(.paintEngineFinished(project: project, token: token,
                                          result: .failure("The run's staged files were lost.")))
            return
        }
        guard let weightsRoot = ModelStore.paintWeightsRoot(for: staged.settings.model) else {
            dispatch(.paintEngineFinished(project: project, token: token,
                                          result: .failure("Paint weights are no longer installed.")))
            return
        }
        let bridge = bridge
        let viewsDir = staged.outMesh.deletingLastPathComponent()
        let onProgress: (String, Double?) -> Void = { stage, fraction in
            if let mapped = Self.mapPaintStage(stage) {
                bridge.send(.paintEngineStage(project: project, token: token,
                                              stage: mapped, fraction: fraction))
            }
        }
        let onViews: (URL) -> Void = { url in
            Task { @MainActor in
                guard let self = bridge.runtime,
                      self.state.paint[project]?.token == token else { return }
                self.paintViewPreviews[project] = url
            }
        }
        var run: PaintEngine.Run!
        let onFinish: (GenerationOutcome) -> Void = { outcome in
            let result: EngineResult
            switch outcome {
            case .success: result = .success
            case .failure(let message):
                result = run.cancelled ? .cancelled : .failure(message)
            }
            bridge.send(.paintEngineFinished(project: project, token: token, result: result))
        }
        // Large → 2.1 PBR (albedo + metallic-roughness); Small → 2.0 Color (RGB).
        if staged.settings.model == .large {
            run = paintEngine.paintPBR(
                meshURL: staged.engineMesh, highPolyMeshURL: staged.shapeMesh, imageURL: staged.image,
                output: staged.outMesh, texture: staged.outTexture, mrTexture: staged.outMR,
                normalTexture: staged.outNormal, aoTexture: staged.outAO,
                weightsRoot: weightsRoot,
                res: staged.settings.res, steps: staged.settings.steps, tex: staged.settings.tex,
                superres: staged.settings.superres, quantize: staged.settings.quant.flag,
                delight: staged.settings.delight, obliqueViews: staged.settings.obliqueViews,
                seed: staged.seed, viewsDir: viewsDir,
                onProgress: onProgress, onViews: onViews, onFinish: onFinish)
        } else {
            run = paintEngine.paint(
                meshURL: staged.engineMesh, highPolyMeshURL: staged.shapeMesh,
                imageURL: staged.image,
                output: staged.outMesh, texture: staged.outTexture,
                normalTexture: staged.outNormal, aoTexture: staged.outAO,
                weightsRoot: weightsRoot,
                res: staged.settings.res, steps: staged.settings.steps, tex: staged.settings.tex,
                superres: staged.settings.superres, quantize: staged.settings.quant.flag,
                delight: staged.settings.delight,
                seed: staged.seed, viewsDir: viewsDir,
                onProgress: onProgress, onViews: onViews, onFinish: onFinish)
        }
        engineRuns[key] = run
    }

    // MARK: - engine progress → §4.4/§4.5 stages

    /// Hy3DMLX emits: "Conditioning image", "Denoising (k/N)", "Decoding shape",
    /// "Building mesh", "Done" (+ "Loading model…" on cache miss).
    static func mapShapeStage(_ stage: String) -> ShapeStage? {
        if stage.hasPrefix("Conditioning") { return .conditioning }
        if stage.hasPrefix("Denoising") {
            let (step, total) = parseProgress(stage)
            return .denoising(step: step, total: total)
        }
        if stage.hasPrefix("Decoding") { return .decoding }
        if stage.hasPrefix("Building mesh") { return .meshing }
        return nil                              // Loading model… / Done
    }

    /// HunyuanPaintMLX emits: "Loading paint model", "Unwrapping UVs", "Rendering
    /// control maps", "Painting (k/N)", "Decoding views", "Super-resolving",
    /// "Baking texture", "Done". "Unwrapping UVs" arrives with weights already
    /// resident, so it marks the Rendering stage boundary (§4.5 LoadingModel →
    /// Rendering: weights resident); inpainting has no separate engine signal and
    /// is passed through on completion.
    static func mapPaintStage(_ stage: String) -> PaintStage? {
        if stage.hasPrefix("Unwrapping") || stage.hasPrefix("Rendering") { return .rendering }
        if stage.hasPrefix("Painting") {
            let (step, total) = parseProgress(stage)
            return .denoising(step: step, total: total)
        }
        if stage.hasPrefix("Decoding") { return .decoding }
        if stage.hasPrefix("Super-resolving") { return .upscaling }
        if stage.hasPrefix("Baking") { return .baking }
        return nil                              // Loading paint model / Done
    }

    /// Extract "(k/N)" from an engine stage string; (0, 0) when absent.
    private static func parseProgress(_ stage: String) -> (Int, Int) {
        guard let open = stage.firstIndex(of: "("), let close = stage.firstIndex(of: ")"),
              open < close else { return (0, 0) }
        let parts = stage[stage.index(after: open)..<close].split(separator: "/")
        guard parts.count == 2, let k = Int(parts[0]), let n = Int(parts[1]) else { return (0, 0) }
        return (k, n)
    }
}
