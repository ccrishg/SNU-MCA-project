// Runs the quantized Core ML classifiers. Each model takes x [1, C, T] float32 and returns
// logits [1, 5]. The variant (fp32/fp16/w8/w8a8) and compute units are selectable for the
// on-device latency study (T16).

import CoreML
import Foundation

enum ModelVariant: String, CaseIterable, Sendable { case fp32, fp16, w8, w8a8 }

final class ModelRunner {
    private let model: MLModel
    let inputName: String
    let outputName: String

    init(resource: String, computeUnits: MLComputeUnits = .all) throws {
        // Xcode compiles activity_fp32.mlpackage -> activity_fp32.mlmodelc. Resources is bundled as a
        // folder reference (XCODE_SETUP.md step 5), so the compiled models live under Models/.
        // Try the subdirectory first, then fall back to the bundle root for a flat layout.
        guard let url = Bundle.main.url(forResource: resource, withExtension: "mlmodelc", subdirectory: "Models")
                ?? Bundle.main.url(forResource: resource, withExtension: "mlmodelc") else {
            throw NSError(domain: "ModelRunner", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Missing compiled model \(resource).mlmodelc"])
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = computeUnits
        self.model = try MLModel(contentsOf: url, configuration: cfg)
        self.inputName = model.modelDescription.inputDescriptionsByName.keys.first ?? "x"
        self.outputName = model.modelDescription.outputDescriptionsByName.keys.first ?? "logits"
    }

    /// Run one window. `channels` is [C][T]; returns the 5 logits.
    func predict(channels: [[Double]]) throws -> [Double] {
        let c = channels.count
        let t = channels.first?.count ?? 0
        let arr = try MLMultiArray(shape: [1, NSNumber(value: c), NSNumber(value: t)], dataType: .float32)
        var idx = 0
        for ch in 0..<c {
            for ti in 0..<t {
                arr[idx] = NSNumber(value: Float(channels[ch][ti]))
                idx += 1
            }
        }
        let input = try MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: arr)])
        let out = try model.prediction(from: input)
        guard let logits = out.featureValue(for: outputName)?.multiArrayValue else {
            throw NSError(domain: "ModelRunner", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "No output \(outputName)"])
        }
        return (0..<logits.count).map { logits[$0].doubleValue }
    }

    static func name(_ kind: String, _ variant: ModelVariant) -> String { "\(kind)_\(variant.rawValue)" }
}
