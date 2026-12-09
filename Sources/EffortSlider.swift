import SwiftUI
import AppKit
import UniformTypeIdentifiers

/// A native macOS slider (NSSlider) with one tick mark per stop that snaps to ticks.
struct SteppedSlider: NSViewRepresentable {
    @Binding var index: Int
    let count: Int

    func makeNSView(context: Context) -> NSSlider {
        let slider = NSSlider(value: Double(index),
                              minValue: 0, maxValue: Double(max(count - 1, 1)),
                              target: context.coordinator,
                              action: #selector(Coordinator.changed(_:)))
        slider.numberOfTickMarks = count
        slider.allowsTickMarkValuesOnly = true
        slider.tickMarkPosition = .below
        slider.isContinuous = true
        return slider
    }

    func updateNSView(_ slider: NSSlider, context: Context) {
        context.coordinator.parent = self
        slider.maxValue = Double(max(count - 1, 1))
        slider.numberOfTickMarks = count
        if Int(slider.doubleValue.rounded()) != index {
            slider.doubleValue = Double(index)
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    final class Coordinator: NSObject {
        var parent: SteppedSlider
        init(_ parent: SteppedSlider) { self.parent = parent }
        @objc func changed(_ sender: NSSlider) {
            let i = Int(sender.doubleValue.rounded())
            if parent.index != i { parent.index = i }
        }
    }
}

/// Popover content: the Small/Large model picker plus the quality controls —
/// one effort slider in normal mode, every knob (steps/guidance/octree/
/// quantization/seed) in advanced mode. Per DESIGN.md §5.
struct ModelSettingsPopover: View {
    @Environment(ProjectStore.self) private var store
    @Environment(AppRuntime.self) private var runtime
    let projectID: Project.ID

    private var project: Project? { store.project(projectID) }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            if let project {
                modelPicker(project)
                Divider()
                if project.advancedMode {
                    advancedControls(project)
                } else {
                    normalControls(project)
                }

                Divider()

                extraViewsRow(project)

                if TrellisEngine.isAvailable {
                    Divider()
                    trellisRow(project)
                }

                Divider()

                Toggle("Advanced mode", isOn: advancedBinding.animation(.snappy(duration: 0.2)))
                    .toggleStyle(.switch)
            }
        }
        .padding(16)
        .frame(width: 320)
    }

    // MARK: multi-view conditioning & TRELLIS.2

    @ViewBuilder
    private func extraViewsRow(_ p: Project) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Extra views (experimental)").fontWeight(.semibold)
                Spacer()
                if !p.extraImageNames.isEmpty {
                    Text("\(p.extraImageNames.count) added")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Button("Clear") { store.clearExtraImages(for: projectID) }
                        .buttonStyle(.borderless)
                        .font(.caption)
                }
                Button("Add…") { pickExtraViews() }
                    .font(.caption)
            }
            Text("Side/back photos. Hunyuan 2.1 was trained on one view, so extras can hurt — compare first")
                .font(.caption2)
                .foregroundStyle(.tertiary)
        }
    }

    private func pickExtraViews() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowedContentTypes = [.image]
        panel.title = "Add Side / Back Reference Views"
        if panel.runModal() == .OK {
            store.addExtraImages(fromURLs: panel.urls, for: projectID)
        }
    }

    @ViewBuilder
    private func trellisRow(_ p: Project) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("TRELLIS.2 (O-Voxel)").fontWeight(.semibold)
                Spacer()
                if runtime.trellisRunningProject == projectID {
                    Button("Stop", role: .destructive) { runtime.cancelTrellis2() }
                        .font(.caption)
                } else {
                    Button("Run GLB") { runtime.runTrellis2(for: projectID) }
                        .font(.caption)
                        .disabled(runtime.trellisRunningProject != nil || store.imageURL(for: p) == nil)
                }
            }
            if let glb = runtime.trellisLastOutputGLB[projectID] {
                HStack {
                    Text(glb.lastPathComponent).font(.caption2).foregroundStyle(.green).lineLimit(1)
                    Spacer()
                    Button("Reveal") { NSWorkspace.shared.activateFileViewerSelecting([glb]) }
                        .buttonStyle(.borderless)
                        .font(.caption2)
                }
            } else if let status = runtime.trellisStatus, runtime.trellisRunningProject == projectID {
                Text(status).font(.caption2).foregroundStyle(.secondary).lineLimit(2)
            } else {
                Text("Uses local trellis-mac O-Voxel engine (best for thin shells & glass)")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
            }
        }
    }

    // MARK: model picker (both modes)

    @ViewBuilder
    private func modelPicker(_ p: Project) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Model").fontWeight(.semibold)
                Spacer()
                Text(p.shapeModel.detail).font(.caption).foregroundStyle(.tertiary)
            }
            Picker("", selection: modelBinding) {
                ForEach(ShapeModel.allCases) { m in
                    Text(m.label).tag(m)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
        }
    }

    // MARK: normal — one combined quality slider

    @ViewBuilder
    private func normalControls(_ p: Project) -> some View {
        steppedRow(title: "Quality", value: p.quality.label, detail: p.quality.detail(for: p.shapeModel),
                   index: qualityIndex, count: QualityPreset.ordered.count,
                   low: "Fast", high: "Best")
        Text("8-bit weights · higher = more detail, slower")
            .font(.caption2).foregroundStyle(.tertiary)
    }

    // MARK: advanced — every knob

    @ViewBuilder
    private func advancedControls(_ p: Project) -> some View {
        steppedRow(title: "Weights", value: p.quantization.label, detail: p.quantization.detail,
                   index: quantIndex, count: Quantization.ordered.count, low: "Smaller", high: "Best")
        Divider()
        if p.shapeModel == .v21smd {
            HStack {
                Text("Schedule").fontWeight(.semibold)
                Spacer()
                Text("4 steps · no CFG").foregroundStyle(.secondary)
            }
            Text("SMD uses its fixed 4-step student schedule without external CFG")
                .font(.caption).foregroundStyle(.tertiary)
        } else {
            valueRow(title: "Denoise steps", value: "\(p.steps)", binding: stepsBinding, range: 4...60,
                     detail: "More steps = finer shape, slower")
            Divider()
            valueRow(title: "Guidance", value: String(format: "%.1f", p.guidance), binding: guidanceBinding,
                     range: 0...10, detail: "Prompt adherence (CFG)")
        }
        Divider()
        steppedRow(title: "Resolution", value: "\(p.octree)", detail: "Mesh grid — finer = denser mesh",
                   index: octreeIndex, count: QualityPreset.octreeStops.count, low: "Coarse", high: "Fine")
        Divider()
        seedRow(p)
    }

    /// Seed pinning (§3: every generation records its seed; pin to reproduce).
    /// The pin button copies the last generation's recorded seed into the field so
    /// "regenerate exactly that one" is one click; the dice returns to random.
    private func seedRow(_ p: Project) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Seed").fontWeight(.semibold)
                Spacer()
                if let last = lastRecordedSeed(p), p.seed != last {
                    Button {
                        store.setSeed(last, for: projectID)
                    } label: {
                        Image(systemName: "pin")
                    }
                    .buttonStyle(.borderless)
                    .help("Reuse the last run's seed (\(last))")
                }
                if p.seed != nil {
                    Button {
                        store.setSeed(nil, for: projectID)
                    } label: {
                        Image(systemName: "dice")
                    }
                    .buttonStyle(.borderless)
                    .help("Back to a random seed per run")
                }
                TextField("Random", text: seedBinding)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 120)
                    .multilineTextAlignment(.trailing)
                    .font(.callout.monospacedDigit())
            }
            Text("Empty = new random seed each run (recorded per version)")
                .font(.caption).foregroundStyle(.tertiary)
        }
    }

    /// The seed the newest shape generation actually ran with, if any.
    private func lastRecordedSeed(_ p: Project) -> UInt64? {
        p.generations.last(where: { $0.kind == .shape && $0.seedRaw != nil })?.seedRaw
    }

    // MARK: rows

    private func steppedRow(title: String, value: String, detail: String,
                            index: Binding<Int>, count: Int, low: String, high: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(title).fontWeight(.semibold)
                Spacer()
                Text(value).foregroundStyle(.secondary)
            }
            HStack(spacing: 8) {
                Text(low).font(.caption2).foregroundStyle(.secondary)
                SteppedSlider(index: index, count: count)
                Text(high).font(.caption2).foregroundStyle(.secondary)
            }
            Text(detail).font(.caption).foregroundStyle(.tertiary)
        }
    }

    private func valueRow(title: String, value: String, binding: Binding<Double>,
                          range: ClosedRange<Double>, detail: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(title).fontWeight(.semibold)
                Spacer()
                Text(value).foregroundStyle(.secondary).monospacedDigit()
            }
            Slider(value: binding, in: range)
            Text(detail).font(.caption).foregroundStyle(.tertiary)
        }
    }

    // MARK: bindings (read live from the store)

    private var advancedBinding: Binding<Bool> {
        Binding(get: { store.project(projectID)?.advancedMode ?? false },
                set: { store.setAdvancedMode($0, for: projectID) })
    }
    private var modelBinding: Binding<ShapeModel> {
        Binding(get: { store.project(projectID)?.shapeModel ?? .small },
                set: { store.setShapeModel($0, for: projectID) })
    }
    private var qualityIndex: Binding<Int> {
        Binding(get: { QualityPreset.ordered.firstIndex(of: store.project(projectID)?.quality ?? .fast) ?? 1 },
                set: { store.setQuality(QualityPreset.ordered[$0], for: projectID) })
    }
    private var quantIndex: Binding<Int> {
        Binding(get: { Quantization.ordered.firstIndex(of: store.project(projectID)?.quantization ?? .full) ?? 0 },
                set: { store.setQuantization(Quantization.ordered[$0], for: projectID) })
    }
    private var stepsBinding: Binding<Double> {
        Binding(get: { Double(store.project(projectID)?.steps ?? 30) },
                set: { store.setSteps(Int($0.rounded()), for: projectID) })
    }
    private var guidanceBinding: Binding<Double> {
        Binding(get: { store.project(projectID)?.guidance ?? 5.0 },
                set: { store.setGuidance(($0 * 10).rounded() / 10, for: projectID) })
    }
    private var octreeIndex: Binding<Int> {
        Binding(get: { QualityPreset.octreeStops.firstIndex(of: store.project(projectID)?.octree ?? 256) ?? 2 },
                set: { store.setOctree(QualityPreset.octreeStops[$0], for: projectID) })
    }
    private var seedBinding: Binding<String> {
        Binding(get: { store.project(projectID)?.seed.map(String.init) ?? "" },
                set: { text in
                    let trimmed = text.trimmingCharacters(in: .whitespaces)
                    store.setSeed(trimmed.isEmpty ? nil : UInt64(trimmed), for: projectID)
                })
    }
}
