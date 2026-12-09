import Foundation
import simd

/// Local TRELLIS.2 (O-Voxel) backend bridge: invokes the user's installed `trellis-mac`
/// runner (`.venv/bin/python generate.py`) to produce an O-Voxel PBR `.glb`, then
/// imports its mesh + albedo into Modelr2.
final class TrellisEngine {
    static let pathDefaultsKey = "trellisMacDirectory"

    /// Auto-detect a local `trellis-mac` installation (UserDefaults, env var, or default Desktop path).
    static func locateInstall() -> (python: URL, script: URL, dir: URL)? {
        let fm = FileManager.default
        var candidates: [URL] = []
        if let saved = UserDefaults.standard.string(forKey: pathDefaultsKey), !saved.isEmpty {
            candidates.append(URL(fileURLWithPath: saved))
        }
        if let env = ProcessInfo.processInfo.environment["TRELLIS_MAC_DIR"], !env.isEmpty {
            candidates.append(URL(fileURLWithPath: env))
        }
        let home = fm.homeDirectoryForCurrentUser
        candidates.append(home.appendingPathComponent("Desktop/video maker/trellis-mac"))
        candidates.append(home.appendingPathComponent("trellis-mac"))

        for dir in candidates {
            let py = dir.appendingPathComponent(".venv/bin/python")
            let script = dir.appendingPathComponent("generate.py")
            if fm.isExecutableFile(atPath: py.path), fm.fileExists(atPath: script.path) {
                return (py, script, dir)
            }
        }
        return nil
    }

    static var isAvailable: Bool { locateInstall() != nil }

    final class Run: CancellableRun {
        private let lock = NSLock()
        private var _cancelled = false
        private weak var process: Process?
        var cancelled: Bool { lock.lock(); defer { lock.unlock() }; return _cancelled }
        func attach(_ p: Process) { lock.lock(); process = p; lock.unlock() }
        func cancel() {
            lock.lock()
            _cancelled = true
            let p = process
            lock.unlock()
            if let p, p.isRunning { p.terminate() }
        }
    }

    /// Run TRELLIS.2 on `imageURL`, writing `<outPrefix>.glb` and returning its URL on success.
    @discardableResult
    func generateGLB(imageURL: URL, outPrefix: URL, pipelineType: String = "512",
                     textureSize: Int = 1024, seed: UInt64 = 42,
                     onLog: @escaping (String) -> Void,
                     onFinish: @escaping (Result<URL, Error>) -> Void) -> Run {
        let run = Run()
        guard let install = Self.locateInstall() else {
            onFinish(.failure(NSError(domain: "TrellisEngine", code: 1,
                                      userInfo: [NSLocalizedDescriptionKey: "trellis-mac not found."])))
            return run
        }

        DispatchQueue.global(qos: .userInitiated).async {
            let proc = Process()
            proc.executableURL = install.python
            proc.currentDirectoryURL = install.dir
            proc.arguments = [
                install.script.path,
                imageURL.path,
                "--output", outPrefix.path,
                "--pipeline-type", pipelineType,
                "--texture-size", "\(textureSize)",
                "--seed", "\(seed % UInt64(Int32.max))",
            ]
            let pipe = Pipe()
            proc.standardOutput = pipe
            proc.standardError = pipe
            pipe.fileHandleForReading.readabilityHandler = { handle in
                let data = handle.availableData
                guard !data.isEmpty, let text = String(data: data, encoding: .utf8) else { return }
                for line in text.split(separator: "\n") {
                    onLog(String(line))
                }
            }
            run.attach(proc)
            do {
                try proc.run()
                proc.waitUntilExit()
                pipe.fileHandleForReading.readabilityHandler = nil
                if run.cancelled {
                    onFinish(.failure(NSError(domain: "TrellisEngine", code: 2,
                                              userInfo: [NSLocalizedDescriptionKey: "Cancelled"])))
                    return
                }
                let glbURL = URL(fileURLWithPath: outPrefix.path + ".glb")
                if proc.terminationStatus == 0, FileManager.default.fileExists(atPath: glbURL.path) {
                    onFinish(.success(glbURL))
                } else {
                    onFinish(.failure(NSError(domain: "TrellisEngine", code: Int(proc.terminationStatus),
                                              userInfo: [NSLocalizedDescriptionKey: "TRELLIS.2 exited with status \(proc.terminationStatus)."])))
                }
            } catch {
                pipe.fileHandleForReading.readabilityHandler = nil
                onFinish(.failure(error))
            }
        }
        return run
    }
}
