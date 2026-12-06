// The perception pipeline: buffers motion samples, resamples to the feature grids, runs the two
// Core ML classifiers, calibrates with temperatures, feeds the HMM, and publishes a ContextEvent.
// Runs on the main actor for simplicity (sample rate is low after windowing); the heavy work is a
// few tiny matrix ops and two sub-millisecond model calls.

import Combine
import CoreML
import Foundation
import ContextCore

@MainActor
final class ContextEngine: ObservableObject {
    @Published private(set) var latest: ContextEvent?
    @Published private(set) var belief: ContextBelief?
    @Published private(set) var magneticAccuracyLow = false

    private let activity: ModelRunner
    private let place: ModelRunner
    private let hmm: ContextHMM
    private let tempActivity: Double
    private let tempPlace: Double
    private let lut: OnboardingTable

    // ring buffers of resampled samples
    private var buffer: [MotionSample] = []
    private let activityWin = 250   // 5 s @ 50 Hz
    private let placeWin = 100      // 10 s @ 10 Hz
    private var sinceHop = 0

    init(variant: ModelVariant = .w8, computeUnits: CoreMLUnits = .all) throws {
        activity = try ModelRunner(resource: ModelRunner.name("activity", variant),
                                   computeUnits: computeUnits.mlValue)
        place = try ModelRunner(resource: ModelRunner.name("place", variant),
                                computeUnits: computeUnits.mlValue)
        hmm = ContextHMM(params: Artifacts.fusionParams(),
                         temperatureActivity: Artifacts.calibration()["activity"]?[variant.rawValue] ?? 1,
                         temperaturePlace: Artifacts.calibration()["place"]?[variant.rawValue] ?? 1)
        tempActivity = Artifacts.calibration()["activity"]?[variant.rawValue] ?? 1
        tempPlace = Artifacts.calibration()["place"]?[variant.rawValue] ?? 1
        lut = Artifacts.onboarding()
    }

    func reset() { buffer.removeAll(); sinceHop = 0; hmm.reset() }

    /// Feed one ~100 Hz sample. Every hop (2.5 s) we emit a ContextEvent.
    func ingest(_ s: MotionSample) {
        magneticAccuracyLow = s.fieldAccuracy < 2
        buffer.append(s)
        // Keep ~11 s @ 100 Hz: the place window needs the last 10 s (resampled to 10 Hz).
        if buffer.count > 1100 { buffer.removeFirst(buffer.count - 1100) }
        sinceHop += 1
        // Emit every hop (2.5 s = 250 samples @ 100 Hz), once we have the full 10 s place window.
        if sinceHop >= 250, buffer.count >= 1000 {
            sinceHop = 0
            step()
        }
    }

    private func step() {
        // Resample the last 5 s to 50 Hz for activity, and to 10 Hz for place.
        let times = buffer.map(\.t)
        let a = Features.activity(
            a: resampleVectors(times, buffer.map(\.a), hz: 50, n: activityWin),
            w: resampleVectors(times, buffer.map(\.w), hz: 50, n: activityWin))
        let placeComps = Features.magneticComponents(
            b: resampleVectors(times, buffer.map(\.field), hz: 10, n: placeWin),
            down: resampleVectors(times, buffer.map(\.down), hz: 10, n: placeWin))
        let placeFeat = Features.place(components: placeComps)

        guard let aLogits = try? activity.predict(channels: a),
              let pLogits = try? place.predict(channels: placeFeat) else { return }

        let out = hmm.step(activityLogits: aLogits, placeLogits: pLogits)
        belief = out.belief
        // S0 baseline: lookup table over the per-window argmax (activity, place).
        let s0 = JointState(index: argmaxJoint(aLogits, pLogits))
        latest = ContextEvent(timestamp: buffer.last?.t ?? 0, belief: out.belief,
                              mostLikely: out.belief.mostLikely, shouldSwitch: out.shouldSwitch,
                              baselineState: s0)
    }

    private func argmaxJoint(_ aLogits: [Double], _ pLogits: [Double]) -> Int {
        let a = argmax(aLogits), p = argmax(pLogits)
        return a * Place.allCases.count + p
    }

    /// Resample a per-sample vector series onto `n` points of a uniform `hz` grid over the window span.
    private func resampleVectors(_ times: [Double], _ vs: [Vector3], hz: Double, n: Int) -> [Vector3] {
        let cols = [vs.map(\.x), vs.map(\.y), vs.map(\.z)]
        let (_, rx) = Resample.toGrid(times: times, values: transpose(cols), hz: hz)
        let out = rx.suffix(n)
        let padded = out.count < n ? Array(repeating: out.first ?? [0, 0, 0], count: n - out.count) + out : Array(out)
        return padded.map { Vector3($0[0], $0[1], $0[2]) }
    }

    private func transpose(_ cols: [[Double]]) -> [[Double]] {
        let n = cols[0].count
        return (0..<n).map { i in cols.map { $0[i] } }
    }

    enum CoreMLUnits { case all, cpuOnly, cpuAndNeuralEngine
        var mlValue: MLComputeUnits {
            switch self { case .all: .all; case .cpuOnly: .cpuOnly; case .cpuAndNeuralEngine: .cpuAndNeuralEngine }
        }
    }
}
