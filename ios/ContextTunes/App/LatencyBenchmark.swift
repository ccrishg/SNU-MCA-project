// T16: on-device latency benchmark for the quantization study (docs/PLAN.md, Batch 5).
//
// For each model (activity, place) x variant (fp32/fp16/w8/w8a8) x compute unit (cpuOnly, cpuAndGPU,
// cpuAndNeuralEngine, all): load time measured separately, then 20 warm-up predictions and 500 timed
// predictions with ContinuousClock. Reports median, P90, mean and min in ms, and the thermal state
// before/after. Only `MLModel.prediction` is timed (the input array is built once), so the numbers
// are the model cost, not the feature extraction.
//
// Run it from the Lab tab in a RELEASE build with sensing stopped, then share the JSON to the Mac and
// drop it in results/ondevice/ (`make tables` turns it into the on-device latency table).
//
// The app target uses SWIFT_DEFAULT_ACTOR_ISOLATION = MainActor, so the benchmark types are marked
// `nonisolated` explicitly: the loop runs on a background task and must not touch the main actor.

import Combine
import CoreML
import Foundation
import SwiftUI

nonisolated struct LatencyResult: Codable, Sendable {
    let model: String
    let variant: String
    let computeUnits: String
    let loadMs: Double
    let medianMs: Double
    let p90Ms: Double
    let meanMs: Double
    let minMs: Double
    let warmup: Int
    let runs: Int
    let thermalStart: String
    let thermalEnd: String
}

nonisolated struct BenchmarkReport: Codable, Sendable {
    let device: String      // hardware id, e.g. "iPhone18,1"
    let os: String
    let build: String       // "Release" or "Debug"
    let date: String
    let results: [LatencyResult]
}

nonisolated struct BenchmarkError: Error, LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

nonisolated enum LatencyBenchmark {
    static let variants = ["fp32", "fp16", "w8", "w8a8"]

    /// (name, input channels, input length) per model, as in the Core ML contract.
    static let models: [(kind: String, channels: Int, length: Int)] = [
        ("activity", 6, 250),
        ("place", 3, 100),
    ]

    static var units: [(name: String, value: MLComputeUnits)] {
        [("cpuOnly", .cpuOnly), ("cpuAndGPU", .cpuAndGPU),
         ("cpuAndNeuralEngine", .cpuAndNeuralEngine), ("all", .all)]
    }

    static func run(warmup: Int = 20, runs: Int = 500,
                    progress: @escaping @Sendable (String) -> Void) throws -> BenchmarkReport {
        let clock = ContinuousClock()
        var results: [LatencyResult] = []
        for m in models {
            for variant in variants {
                let resource = "\(m.kind)_\(variant)"
                guard let url = Bundle.main.url(forResource: resource, withExtension: "mlmodelc",
                                                subdirectory: "Models")
                        ?? Bundle.main.url(forResource: resource, withExtension: "mlmodelc") else {
                    throw BenchmarkError(message: "Missing compiled model \(resource).mlmodelc")
                }
                for unit in units {
                    progress("\(resource) · \(unit.name)")
                    let cfg = MLModelConfiguration()
                    cfg.computeUnits = unit.value

                    let loadStart = clock.now
                    let model = try MLModel(contentsOf: url, configuration: cfg)
                    let loadMs = ms(loadStart.duration(to: clock.now))

                    let input = try makeInput(model: model, channels: m.channels, length: m.length)
                    let thermalStart = thermalName()
                    for _ in 0..<warmup { _ = try model.prediction(from: input) }
                    var times: [Double] = []
                    times.reserveCapacity(runs)
                    for _ in 0..<runs {
                        let t = clock.now
                        _ = try model.prediction(from: input)
                        times.append(ms(t.duration(to: clock.now)))
                    }
                    times.sort()
                    results.append(LatencyResult(
                        model: m.kind, variant: variant, computeUnits: unit.name, loadMs: loadMs,
                        medianMs: percentile(times, 0.5), p90Ms: percentile(times, 0.9),
                        meanMs: times.reduce(0, +) / Double(times.count), minMs: times[0],
                        warmup: warmup, runs: runs,
                        thermalStart: thermalStart, thermalEnd: thermalName()))
                }
            }
        }
        #if DEBUG
        let build = "Debug"
        #else
        let build = "Release"
        #endif
        return BenchmarkReport(device: machine(), os: ProcessInfo.processInfo.operatingSystemVersionString,
                               build: build, date: ISO8601DateFormatter().string(from: Date()),
                               results: results)
    }

    /// A deterministic, non-constant [1, C, T] float32 window (latency does not depend on the values).
    static func makeInput(model: MLModel, channels: Int, length: Int) throws -> MLFeatureProvider {
        let arr = try MLMultiArray(shape: [1, NSNumber(value: channels), NSNumber(value: length)],
                                   dataType: .float32)
        for i in 0..<(channels * length) {
            arr[i] = NSNumber(value: Float(sin(Double(i) * 0.05)))
        }
        let name = model.modelDescription.inputDescriptionsByName.keys.first ?? "x"
        return try MLDictionaryFeatureProvider(dictionary: [name: MLFeatureValue(multiArray: arr)])
    }

    /// Nearest-rank percentile of an already sorted array.
    static func percentile(_ sorted: [Double], _ p: Double) -> Double {
        let rank = Int((p * Double(sorted.count)).rounded(.up)) - 1
        return sorted[min(max(rank, 0), sorted.count - 1)]
    }

    static func ms(_ d: Duration) -> Double {
        Double(d.components.seconds) * 1e3 + Double(d.components.attoseconds) * 1e-15
    }

    static func thermalName() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    static func machine() -> String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: info.machine) { raw in
            String(decoding: raw.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
    }
}

/// Drives the benchmark from the UI and writes the JSON report to Documents for sharing.
@MainActor
final class BenchmarkModel: ObservableObject {
    @Published var status = "Not run yet"
    @Published var running = false
    @Published var fileURL: URL?

    func start() {
        guard !running else { return }
        running = true
        fileURL = nil
        status = "Starting…"
        Task.detached(priority: .userInitiated) {
            do {
                let report = try LatencyBenchmark.run { message in
                    Task { @MainActor in self.status = message }
                }
                await self.finish(report)
            } catch {
                let message = error.localizedDescription
                await self.fail(message)
            }
        }
    }

    private func finish(_ report: BenchmarkReport) {
        running = false
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            encoder.keyEncodingStrategy = .convertToSnakeCase
            let stamp = report.date.replacingOccurrences(of: ":", with: "-")
            let dir = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask,
                                                  appropriateFor: nil, create: true)
            let url = dir.appendingPathComponent("latency_\(report.device)_\(stamp).json")
            try encoder.encode(report).write(to: url)
            fileURL = url
            let w8 = report.results.first { $0.model == "activity" && $0.variant == "w8" && $0.computeUnits == "all" }
            status = "Done (\(report.build)): \(report.results.count) configs"
                + (w8.map { String(format: " · activity w8/all median %.3f ms", $0.medianMs) } ?? "")
        } catch {
            status = "Could not save: \(error.localizedDescription)"
        }
    }

    private func fail(_ message: String) {
        running = false
        status = "Failed: \(message)"
    }
}

/// Lab section: run the benchmark and share the JSON.
struct BenchmarkSection: View {
    @StateObject private var bench = BenchmarkModel()

    var body: some View {
        Section {
            Button(bench.running ? "Running…" : "Run latency benchmark") { bench.start() }
                .disabled(bench.running)
            Text(bench.status).font(.footnote).foregroundStyle(.secondary)
            if let url = bench.fileURL {
                ShareLink(item: url) { Label("Share results JSON", systemImage: "square.and.arrow.up") }
            }
        } header: {
            Text("Latency benchmark")
        } footer: {
            Text("Use a Release build, stop sensing first and keep the phone cool. 2 models × 4 variants × 4 compute units, 20 warm-up + 500 runs each.")
        }
    }
}
