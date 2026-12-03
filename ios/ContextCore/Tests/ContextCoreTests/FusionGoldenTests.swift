import Foundation
import Testing
@testable import ContextCore

/// Verifies the Swift ContextHMM reproduces the Python reference (T10) on the golden fixtures,
/// closing the cross-language parity loop for the fusion stage.
@Suite("HMM fusion parity with Python golden fixtures")
struct FusionGoldenTests {
    private func load(_ name: String) throws -> (ContextHMM, [[String: Any]]) {
        let url = try #require(Bundle.module.url(forResource: name, withExtension: "json",
                                                 subdirectory: "Fixtures"))
        let obj = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        let paramsData = try JSONSerialization.data(withJSONObject: try #require(obj["params"]))
        let params = try JSONDecoder().decode(FusionParams.self, from: paramsData)
        let ta = (obj["temperature_activity"] as? NSNumber)?.doubleValue ?? 1
        let tp = (obj["temperature_place"] as? NSNumber)?.doubleValue ?? 1
        let hmm = ContextHMM(params: params, temperatureActivity: ta, temperaturePlace: tp)
        let steps = try #require(obj["steps"] as? [[String: Any]])
        return (hmm, steps)
    }

    private func doubles(_ any: Any?) -> [Double] {
        (any as? [Any] ?? []).map { ($0 as? NSNumber)?.doubleValue ?? 0 }
    }

    @Test("Calibrated HMM sequence matches Python beliefs within 1e-6 and the gate agrees")
    func sequence() throws {
        let (hmm, steps) = try load("hmm_sequence")
        for step in steps {
            let out = hmm.step(activityLogits: doubles(step["activity_logits"]),
                               placeLogits: doubles(step["place_logits"]))
            let expected = doubles(step["expected_joint"])
            for (g, e) in zip(out.belief.joint, expected) { #expect(abs(g - e) < 1e-6) }
            #expect(out.shouldSwitch == (step["expected_should_switch"] as? Bool ?? false))
        }
    }

    @Test("Flat transition reduces to S0 (belief argmax == per-window joint argmax)")
    func reduction() throws {
        let (hmm, steps) = try load("hmm_reduction")
        for step in steps {
            let out = hmm.step(activityLogits: doubles(step["activity_logits"]),
                               placeLogits: doubles(step["place_logits"]))
            let expected = doubles(step["expected_joint"])
            for (g, e) in zip(out.belief.joint, expected) { #expect(abs(g - e) < 1e-6) }
        }
    }
}
