import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// Sheet for queuing multiple 2D images to run one-by-one:
/// import -> remove background -> generate shape -> paint texture.
struct BatchGenerateSheet: View {
    @Environment(AppRuntime.self) private var runtime
    @Environment(ProjectStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    @State private var imageURLs: [URL] = []
    @State private var removeBackground = true
    @State private var shapeModel: ShapeModel = .v21smd
    @State private var shapeQuality: QualityPreset = .balanced
    @State private var paintEnabled = true
    @State private var paintModel: PaintModel = .large
    @State private var paintQuality: PaintQuality = .balanced
    @State private var exportDirectory: URL? = nil
    @State private var normalizeAndGround = true
    @State private var isDropTargeted = false

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Batch Generate").font(.title3.weight(.semibold))
                    Text("Runs each image one-by-one: background removal → 3D shape → texture paint.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Choose Images…") { pickImages() }
            }

            imageListBox

            Divider()

            VStack(alignment: .leading, spacing: 12) {
                Toggle("Remove background automatically", isOn: $removeBackground)

                HStack(spacing: 12) {
                    Text("Shape model").frame(width: 120, alignment: .leading)
                    Picker("", selection: $shapeModel) {
                        ForEach(ShapeModel.allCases) { m in
                            Text(m.label).tag(m)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(maxWidth: .infinity)
                }

                HStack(spacing: 12) {
                    Text("Shape quality").frame(width: 120, alignment: .leading)
                    Picker("", selection: $shapeQuality) {
                        ForEach(QualityPreset.ordered) { q in
                            Text(q.label).tag(q)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(maxWidth: .infinity)
                }

                Divider()

                Toggle("Paint textures after shape", isOn: $paintEnabled)

                if paintEnabled {
                    HStack(spacing: 12) {
                        Text("Paint model").frame(width: 120, alignment: .leading)
                        Picker("", selection: $paintModel) {
                            ForEach(PaintModel.allCases) { m in
                                Text(m.label).tag(m)
                            }
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .frame(maxWidth: .infinity)
                    }

                    HStack(spacing: 12) {
                        Text("Paint quality").frame(width: 120, alignment: .leading)
                        Picker("", selection: $paintQuality) {
                            ForEach(PaintQuality.ordered) { q in
                                Text(q.label).tag(q)
                            }
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .frame(maxWidth: .infinity)
                    }
                }

                Divider()

                HStack(spacing: 10) {
                    Text("Auto-export GLB").frame(width: 120, alignment: .leading)
                    if let dir = exportDirectory {
                        Text(dir.lastPathComponent)
                            .font(.callout)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button("Clear") { exportDirectory = nil }
                            .buttonStyle(.borderless)
                        Button("Change…") { pickExportFolder() }
                    } else {
                        Text("Off (save in Model S only)")
                            .font(.caption)
                            .foregroundStyle(.tertiary)
                        Spacer()
                        Button("Choose Folder…") { pickExportFolder() }
                    }
                }
                if exportDirectory != nil {
                    Toggle("Ground on Y = 0 & normalize scale (1.0m)", isOn: $normalizeAndGround)
                        .font(.callout)
                }
            }

            if let warning = readinessWarning {
                Label(warning, systemImage: "exclamationmark.triangle.fill")
                    .font(.caption)
                    .foregroundStyle(.orange)
            }

            HStack {
                if !imageURLs.isEmpty {
                    Button("Clear List") { imageURLs.removeAll() }
                }
                Spacer()
                Button("Cancel") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Start Batch (\(imageURLs.count))") {
                    runtime.startBatch(
                        imageURLs: imageURLs,
                        removeBackground: removeBackground,
                        shapeModel: shapeModel,
                        shapeQuality: shapeQuality,
                        paintEnabled: paintEnabled,
                        paintModel: paintModel,
                        paintQuality: paintQuality,
                        exportDirectory: exportDirectory,
                        normalizeAndGround: normalizeAndGround
                    )
                    dismiss()
                }
                .buttonStyle(.borderedProminent)
                .disabled(imageURLs.isEmpty || readinessWarning != nil || runtime.isBatchRunning)
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(width: 620)
        .onAppear { initializeDefaults() }
    }

    private var imageListBox: some View {
        Group {
            if imageURLs.isEmpty {
                VStack(spacing: 8) {
                    Image(systemName: "photo.stack")
                        .font(.system(size: 28))
                        .foregroundStyle(.secondary)
                    Text("Drop multiple 2D images here or click Choose Images…")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, minHeight: 130)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(Array(imageURLs.enumerated()), id: \.offset) { idx, url in
                            HStack(spacing: 8) {
                                Text("\(idx + 1).")
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.tertiary)
                                    .frame(width: 22, alignment: .trailing)
                                Text(url.lastPathComponent)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                Spacer()
                                Button {
                                    imageURLs.remove(at: idx)
                                } label: {
                                    Image(systemName: "xmark.circle.fill")
                                        .foregroundStyle(.secondary)
                                }
                                .buttonStyle(.plain)
                            }
                            .padding(.vertical, 2)
                        }
                    }
                    .padding(10)
                }
                .frame(maxWidth: .infinity, minHeight: 130, maxHeight: 180)
            }
        }
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(isDropTargeted ? Color.accentColor.opacity(0.12) : Color.primary.opacity(0.04))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(isDropTargeted ? Color.accentColor : Color.primary.opacity(0.1), lineWidth: 1)
        )
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            handleDrop(providers)
        }
    }

    private var readinessWarning: String? {
        let installed = Set(ModelID.allCases.filter { runtime.state.installState($0).isInstalled })
        if case .unavailable(let message, _) = ModelChoice.shape(
            storedRaw: shapeModel.rawValue, installed: installed, preferred: nil
        ) {
            return message
        }
        if paintEnabled {
            if case .unavailable(let message, _) = ModelChoice.paint(
                storedRaw: paintModel.rawValue, installed: installed, preferred: nil
            ) {
                return message
            }
        }
        return nil
    }

    private func initializeDefaults() {
        let installed = Set(ModelID.allCases.filter { runtime.state.installState($0).isInstalled })
        if installed.contains(.shape21) && installed.contains(.shape21SMD) {
            shapeModel = .v21smd
        } else if installed.contains(.shape21) {
            shapeModel = .v21
        } else if installed.contains(.shapeLarge) {
            shapeModel = .large
        } else {
            shapeModel = .small
        }

        if installed.contains(.paintLarge) {
            paintModel = .large
        } else if installed.contains(.paintSmall) {
            paintModel = .small
        } else {
            paintEnabled = false
        }
    }

    private func pickImages() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.allowedContentTypes = [.image]
        panel.title = "Select 2D Images for Batch Generate"
        if panel.runModal() == .OK {
            appendUnique(panel.urls)
        }
    }

    private func pickExportFolder() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.title = "Choose Folder for Auto-Exported GLBs"
        if panel.runModal() == .OK {
            exportDirectory = panel.url
        }
    }

    private func handleDrop(_ providers: [NSItemProvider]) -> Bool {
        var accepted = false
        for provider in providers {
            if provider.canLoadObject(ofClass: URL.self) {
                accepted = true
                _ = provider.loadObject(ofClass: URL.self) { url, _ in
                    guard let url else { return }
                    let type = UTType(filenameExtension: url.pathExtension)
                    guard type?.conforms(to: .image) == true else { return }
                    DispatchQueue.main.async { appendUnique([url]) }
                }
            }
        }
        return accepted
    }

    private func appendUnique(_ urls: [URL]) {
        for url in urls where !imageURLs.contains(url) {
            imageURLs.append(url)
        }
    }
}
