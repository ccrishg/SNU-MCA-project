// Loads the JSON artifacts produced by the Python pipeline (bundled in Resources/Artifacts).
// These are the learned fusion parameters, bandit config, onboarding LUT and calibration.

import Foundation
import ContextCore

enum Artifacts {
    /// Load a bundled JSON artifact and decode it.
    static func load<T: Decodable>(_ type: T.Type, named name: String) -> T {
        guard let url = Bundle.main.url(forResource: name, withExtension: "json",
                                        subdirectory: "Artifacts")
                ?? Bundle.main.url(forResource: name, withExtension: "json") else {
            fatalError("Missing bundled artifact \(name).json (add Resources/Artifacts to the target)")
        }
        do {
            return try JSONDecoder().decode(T.self, from: Data(contentsOf: url))
        } catch {
            fatalError("Failed to decode \(name).json: \(error)")
        }
    }

    static func fusionParams() -> FusionParams { load(FusionParams.self, named: "fusion_params") }
    static func banditConfig() -> BanditConfig { load(BanditConfig.self, named: "bandit_config") }

    /// Per-model temperatures: {"activity": {variant: T}, "place": {variant: T}}.
    static func calibration() -> [String: [String: Double]] {
        load([String: [String: Double]].self, named: "calibration")
    }

    /// Onboarding default: mood_for_state is the 25-entry LUT (mood index per joint state).
    struct Onboarding: Decodable {
        let moodForState: [Int]
        enum CodingKeys: String, CodingKey { case moodForState = "mood_for_state" }
    }
    static func onboarding() -> OnboardingTable {
        OnboardingTable(moodForState: load(Onboarding.self, named: "onboarding_default").moodForState)
    }
}
