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
              let pLogitsRaw = try? place.predict(channels: placeFeat) else { return }

        // Open-set rejection to "other". The place CNN was trained on 4 rooms only; its 5th output
        // ("other") is a dead logit, so an unseen location would otherwise be forced into the closest
        // trained class (typically parking). When the calibrated confidence over the 4 trained
        // classes is too low (or the magnetometer is poorly calibrated), we rewrite the place logits
        // to assert "other", so the HMM and the UI report "other" instead of a spurious room.
        let pLogits = rejectToOtherIfUncertain(pLogitsRaw)

        let out = hmm.step(activityLogits: aLogits, placeLogits: pLogits)
        belief = out.belief
        // S0 baseline: lookup table over the per-window argmax (activity, place). It must stay the
        // RAW CNN baseline from the paper, so it uses pLogitsRaw, not the open-set-rewritten logits.
        let s0 = JointState(index: argmaxJoint(aLogits, pLogitsRaw))
        latest = ContextEvent(timestamp: buffer.last?.t ?? 0, belief: out.belief,
                              mostLikely: out.belief.mostLikely, shouldSwitch: out.shouldSwitch,
                              baselineState: s0)
    }

    private func argmaxJoint(_ aLogits: [Double], _ pLogits: [Double]) -> Int {
        let a = argmax(aLogits), p = argmax(pLogits)
        return a * Place.allCases.count + p
    }

    /// Open-set rejection thresholds. The place temperature (~0.92) sharpens the softmax, so a
    /// trained room scores very high (>0.9) while an unseen place spreads the mass and/or leaves the
    /// top two trained classes close together. We reject to "other" when EITHER the top trained
    /// probability is below `placeOtherThreshold` OR the gap to the second trained class is small.
    private let placeOtherThreshold = 0.80
    private let placeOtherMargin = 0.25

    /// If the calibrated place posterior is not confident enough in one of the four TRAINED classes
    /// (library, lecture, cafeteria, parking), or the magnetometer is poorly calibrated, return a
    /// logit vector that asserts "other". Otherwise return the logits unchanged.
    ///
    /// "other" (index 4) is a dead output of the CNN, so we cannot rely on the model to pick it. We
    /// decide it here from the confidence over the trained classes, which is the open-set rejection
    /// the paper's five-class place taxonomy implies.
    private func rejectToOtherIfUncertain(_ placeLogits: [Double]) -> [Double] {
        let otherIndex = Place.other.rawValue
        let q = softmax(placeLogits, temperature: tempPlace)
        // Probabilities of the trained classes only (exclude the dead "other" output), sorted desc.
        let trained = q.enumerated().filter { $0.offset != otherIndex }.map(\.element).sorted(by: >)
        let top = trained.first ?? 0
        let second = trained.count > 1 ? trained[1] : 0
        let uncertain = top < placeOtherThreshold || (top - second) < placeOtherMargin
        guard uncertain || magneticAccuracyLow else { return placeLogits }
        // Assert "other": a high logit on index 4, low elsewhere. The magnitude mirrors a confident
        // softmax so the HMM emission treats it like any other confident class.
        var forced = [Double](repeating: -10.0, count: placeLogits.count)
        forced[otherIndex] = 10.0
        return forced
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
