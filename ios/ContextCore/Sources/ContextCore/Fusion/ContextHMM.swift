// HMM temporal fusion (docs/PLAN.md, section 5 "HMM (fusión)" and the section 8 contract for
// ml/artifacts/fusion_params.json). Pure Swift, no CoreML, so it builds and tests on macOS.
//
// The parameters here are produced later by T10 (Python). This file only needs to *consume* them,
// so everything is driven by `FusionParams` (Codable, mirroring the JSON contract) plus an optional
// temperature pair. Nothing depends on a golden fixture file yet.
//
// Design choices where the spec leaves room (documented per the task):
//  - Temperatures. The JSON contract in section 8 lists only
//    `states, log_transition, prior_activity, prior_place, kappa, theta, k, hop_s` and does NOT
//    include temperatures; those live in ml/artifacts/calibration.json (section 8) because they are
//    a property of each *quantised model variant*, not of the fusion. So `FusionParams` decodes the
//    documented keys exactly, and the two temperatures are carried in a separate `FusionCalibration`
//    struct (default 1.0 each) passed to `ContextHMM` alongside the params. A convenience initialiser
//    lets callers pass temperatures directly.
//  - Forward recursion in log space. `log_transition` is given as natural logs, and emissions can
//    underflow once raised to kappa, so the recursion is done entirely in log space with a
//    log-sum-exp reduction, then exponentiated and renormalised to sum to 1 for the belief.
//  - The change gate counts consecutive hops where the argmax joint probability exceeds theta. It
//    fires (returns shouldSwitch = true) on the hop that *reaches* k consecutive such hops, and the
//    counter resets to 0 on that same hop so the next switch needs another k hops (the music should
//    "switch", a discrete event, not stay latched). The counter also resets whenever the belief
//    argmax jumps to a different joint state, since a run of high confidence in state X should not
//    carry over to confidence in state Y. See `step(...)` for details.

import Foundation

// MARK: - Parameters (JSON contract)

/// Mirrors `ml/artifacts/fusion_params.json` (docs/PLAN.md, section 8). Field names match the JSON
/// keys exactly so a plain `JSONDecoder()` round-trips without a custom CodingKeys map.
public struct FusionParams: Codable, Sendable, Equatable {
    /// Human-readable labels for the 25 joint states. Unused by the recursion (kept for debugging and
    /// so the JSON round-trips losslessly); may be empty.
    public var states: [String]
    /// 25x25 transition matrix in natural log, row-major. `logTransition[i]` is the row for source
    /// state i, i.e. log P(j | i) laid out over j. Access element (i -> j) as `logTransition[i][j]`.
    public var logTransition: [[Double]]
    /// Training class priors pi_A over the 5 activities (need not be normalised; used as given).
    public var priorActivity: [Double]
    /// Training class priors pi_L over the 5 places.
    public var priorPlace: [Double]
    /// Emission sharpening exponent kappa.
    public var kappa: Double
    /// Change-gate probability threshold theta.
    public var theta: Double
    /// Change-gate consecutive-hop count k.
    public var k: Int
    /// Hop period in seconds (metadata; the recursion is per-hop and does not use it directly).
    public var hopS: Double

    private enum CodingKeys: String, CodingKey {
        case states
        case logTransition = "log_transition"
        case priorActivity = "prior_activity"
        case priorPlace = "prior_place"
        case kappa
        case theta
        case k
        case hopS = "hop_s"
    }

    public init(states: [String], logTransition: [[Double]], priorActivity: [Double],
                priorPlace: [Double], kappa: Double, theta: Double, k: Int, hopS: Double) {
        self.states = states
        self.logTransition = logTransition
        self.priorActivity = priorActivity
        self.priorPlace = priorPlace
        self.kappa = kappa
        self.theta = theta
        self.k = k
        self.hopS = hopS
    }
}

/// Temperatures used to scale the raw model logits into calibrated probabilities before fusion.
/// Kept separate from `FusionParams` because in the section-8 contract they belong to
/// ml/artifacts/calibration.json (per model variant), not to fusion_params.json. Default 1.0 means
/// "no scaling", which is what S2 (uncalibrated HMM) uses.
public struct FusionCalibration: Sendable, Equatable {
    public var temperatureActivity: Double
    public var temperaturePlace: Double

    public init(temperatureActivity: Double = 1.0, temperaturePlace: Double = 1.0) {
        self.temperatureActivity = temperatureActivity
        self.temperaturePlace = temperaturePlace
    }

    public static let identity = FusionCalibration()
}

// MARK: - Math helpers

/// Temperature-scaled softmax: `softmax(logits / temperature)`, computed stably (subtract the max).
/// A temperature > 1 softens the distribution, < 1 sharpens it. Returns a vector summing to ~1.
public func softmax(_ logits: [Double], temperature: Double = 1.0) -> [Double] {
    precondition(!logits.isEmpty, "softmax of empty array")
    precondition(temperature > 0, "temperature must be positive")
    let scaled = logits.map { $0 / temperature }
    let maxVal = scaled.max()!
    var exps = scaled.map { Foundation.exp($0 - maxVal) }
    let sum = exps.reduce(0, +)
    // sum is >= 1 after the max-subtraction (the max term contributes exp(0) = 1), so it is safe.
    for i in exps.indices { exps[i] /= sum }
    return exps
}

/// Numerically stable log-sum-exp over a vector. Returns -inf for an all -inf input.
@usableFromInline
func logSumExp(_ xs: [Double]) -> Double {
    var maxVal = -Double.infinity
    for x in xs where x > maxVal { maxVal = x }
    if maxVal == -Double.infinity { return -Double.infinity }
    var sum = 0.0
    for x in xs { sum += Foundation.exp(x - maxVal) }
    return maxVal + Foundation.log(sum)
}

// MARK: - The HMM

/// Normalised forward-recursion HMM over the 25 joint states, with a consecutive-hop change gate.
///
/// Usage:
///   let hmm = ContextHMM(params: params, calibration: cal)   // or temperatures:
///   let hmm = ContextHMM(params: params, temperatureActivity: 1.5, temperaturePlace: 1.0)
///   hmm.reset()
///   let (belief, shouldSwitch) = hmm.step(activityLogits: aLogits, placeLogits: lLogits)
///
/// The instance is a reference type because it owns mutable recursion state (`alpha` and the gate
/// counter). It is not thread-safe; drive it from a single actor/queue.
public final class ContextHMM {
    public let params: FusionParams
    public let calibration: FusionCalibration

    /// Current forward message in LOG space, length 25. `nil` until the first `step` after a `reset`.
    private var logAlpha: [Double]?
    /// How many consecutive hops the belief argmax has stayed above theta on the *same* state.
    private var hopsAboveTheta: Int
    /// The joint-state index the run above theta is currently on (for the "same state" rule).
    private var runState: Int

    private static let nStates = JointState.count            // 25
    private static let nActivities = Activity.allCases.count // 5
    private static let nPlaces = Place.allCases.count        // 5

    public init(params: FusionParams, calibration: FusionCalibration = .identity) {
        precondition(params.logTransition.count == Self.nStates,
                     "log_transition must have 25 rows")
        for row in params.logTransition {
            precondition(row.count == Self.nStates, "log_transition must be 25x25")
        }
        precondition(params.priorActivity.count == Self.nActivities, "prior_activity must have 5 entries")
        precondition(params.priorPlace.count == Self.nPlaces, "prior_place must have 5 entries")
        self.params = params
        self.calibration = calibration
        self.logAlpha = nil
        self.hopsAboveTheta = 0
        self.runState = -1
    }

    /// Convenience initialiser that takes the temperatures directly instead of a calibration struct.
    public convenience init(params: FusionParams,
                            temperatureActivity: Double,
                            temperaturePlace: Double) {
        self.init(params: params,
                  calibration: FusionCalibration(temperatureActivity: temperatureActivity,
                                                 temperaturePlace: temperaturePlace))
    }

    /// Clears the forward message and the gate counter, so the next `step` starts a fresh sequence.
    public func reset() {
        logAlpha = nil
        hopsAboveTheta = 0
        runState = -1
    }

    /// One forward hop. Consumes the two per-window logit vectors (length 5 each), updates the
    /// internal forward message and gate counter, and returns the fused belief plus the gate decision.
    ///
    /// - Returns: `belief` summing to ~1 over the 25 joint states, and `shouldSwitch` true on the hop
    ///   that reaches `k` consecutive hops with the argmax probability above `theta` on one state.
    public func step(activityLogits: [Double], placeLogits: [Double]) -> (belief: ContextBelief, shouldSwitch: Bool) {
        precondition(activityLogits.count == Self.nActivities, "activityLogits must have 5 entries")
        precondition(placeLogits.count == Self.nPlaces, "placeLogits must have 5 entries")

        // 1. Calibrated per-sensor posteriors q_A, q_L (temperature-scaled softmax).
        let qA = softmax(activityLogits, temperature: calibration.temperatureActivity)
        let qL = softmax(placeLogits, temperature: calibration.temperaturePlace)

        // 2. Log emission per joint state:
        //    log e(a,l) = kappa * ( log q_A(a) - log pi_A(a) + log q_L(l) - log pi_L(l) ).
        //    Done in log space to avoid underflow once raised to kappa.
        var logEmission = [Double](repeating: 0, count: Self.nStates)
        let logQA = qA.map { safeLog($0) }
        let logQL = qL.map { safeLog($0) }
        let logPiA = params.priorActivity.map { safeLog($0) }
        let logPiL = params.priorPlace.map { safeLog($0) }
        for a in 0..<Self.nActivities {
            let actTerm = logQA[a] - logPiA[a]
            for l in 0..<Self.nPlaces {
                let s = a * Self.nPlaces + l
                logEmission[s] = params.kappa * (actTerm + logQL[l] - logPiL[l])
            }
        }

        // 3. Forward recursion in log space.
        //    First hop: alpha_0 ∝ e_0 (flat prior over states times the emission).
        //    Otherwise: log pred(j) = logsumexp_i ( logAlpha[i] + logTransition[i][j] ), which is the
        //    log of (T^T alpha)_j, then add the log emission.
        var logNext = [Double](repeating: 0, count: Self.nStates)
        if let prev = logAlpha {
            for j in 0..<Self.nStates {
                var terms = [Double](repeating: 0, count: Self.nStates)
                for i in 0..<Self.nStates {
                    terms[i] = prev[i] + params.logTransition[i][j]
                }
                logNext[j] = logSumExp(terms) + logEmission[j]
            }
        } else {
            logNext = logEmission
        }

        // 4. Normalise in log space (subtract log-sum-exp) so the stored message stays bounded.
        let norm = logSumExp(logNext)
        if norm == -Double.infinity {
            // Degenerate: every state has zero probability. Fall back to a uniform belief rather than
            // producing NaNs. This should not happen with well-formed params but keeps `step` total.
            let uniform = [Double](repeating: 1.0 / Double(Self.nStates), count: Self.nStates)
            logAlpha = uniform.map { Foundation.log($0) }
        } else {
            for j in 0..<Self.nStates { logNext[j] -= norm }
            logAlpha = logNext
        }

        // 5. Exponentiate to the probability belief and renormalise (guards tiny floating drift).
        var joint = logAlpha!.map { Foundation.exp($0) }
        let s = joint.reduce(0, +)
        if s > 0 { for i in joint.indices { joint[i] /= s } }
        let belief = ContextBelief(joint: joint)

        // 6. Change gate. Track a run of hops where the argmax probability exceeds theta, requiring the
        //    argmax to stay on the same state for the run to continue.
        let top = argmax(joint)
        let shouldSwitch: Bool
        if joint[top] > params.theta {
            if top == runState {
                hopsAboveTheta += 1
            } else {
                runState = top
                hopsAboveTheta = 1
            }
            if hopsAboveTheta >= params.k {
                shouldSwitch = true
                hopsAboveTheta = 0   // fire once, then require another k hops
                runState = -1
            } else {
                shouldSwitch = false
            }
        } else {
            hopsAboveTheta = 0
            runState = -1
            shouldSwitch = false
        }

        return (belief, shouldSwitch)
    }
}

/// log that maps 0 to -inf instead of trapping, for use inside the log-space recursion.
@usableFromInline
func safeLog(_ x: Double) -> Double {
    x <= 0 ? -Double.infinity : Foundation.log(x)
}
