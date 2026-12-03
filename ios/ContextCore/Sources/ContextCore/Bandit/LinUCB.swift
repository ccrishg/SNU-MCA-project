// On-device contextual bandit for playback (docs/PLAN.md, section 5 "LinUCB (reproducción)").
// Pure Swift, no CoreML, so it builds and tests on macOS and matches the Python reference in T11.
//
// One arm per mood (5). The context vector is, in this fixed order (36 dims):
//     x = [ 1, P(a) (5 activity marginals), P(l) (5 place marginals), joint belief (25) ]
// Each arm m keeps A_m = lambda*I + sum x x^T and b_m = sum r x, with theta_m = A_m^-1 b_m.
// Score(m) = theta_m . x + alpha * sqrt(x^T A_m^-1 x). The played arm is argmax score.
//
// Cold start: the onboarding lookup table (LUT: joint state -> mood) is injected as n0
// pseudo-observations per joint state, so on day 0 the bandit reproduces the LUT and then departs
// from it as real rewards arrive. Rewards (section 5): skip <30 s -> 0; listen >=80% or like -> 1;
// manual override -> 0 for the played mood and 1 for the chosen mood; a context-driven switch gives
// no reward. State persists as JSON (BanditState) with a reset to the prior.

import Foundation

// MARK: - Config (JSON contract: ml/artifacts/bandit_config.json)

public struct BanditConfig: Codable, Sendable, Equatable {
    public var moods: [String]          // arm order, must match Mood.allCases
    public var alphaUcb: Double         // exploration weight
    public var lambda: Double           // ridge prior (A = lambda I + ...)
    public var n0: Double               // pseudo-observations per joint state for the LUT prior
    public var skipThresholdS: Double   // a skip before this many seconds scores 0
    public var listenFraction: Double   // listening at least this fraction scores 1

    private enum CodingKeys: String, CodingKey {
        case moods, lambda, n0
        case alphaUcb = "alpha_ucb"
        case skipThresholdS = "skip_threshold_s"
        case listenFraction = "listen_fraction"
    }

    public init(moods: [String] = Mood.allCases.map(\.id), alphaUcb: Double = 0.3, lambda: Double = 1.0,
                n0: Double = 2.0, skipThresholdS: Double = 30.0, listenFraction: Double = 0.8) {
        self.moods = moods
        self.alphaUcb = alphaUcb
        self.lambda = lambda
        self.n0 = n0
        self.skipThresholdS = skipThresholdS
        self.listenFraction = listenFraction
    }
}

/// Onboarding lookup table: for each of the 25 joint states, the mood the user mapped to it.
public struct OnboardingTable: Codable, Sendable, Equatable {
    /// 25 mood indices (Mood.rawValue), indexed by JointState.index.
    public var moodForState: [Int]

    public init(moodForState: [Int]) {
        precondition(moodForState.count == JointState.count, "LUT must cover 25 joint states")
        self.moodForState = moodForState
    }

    public func mood(for state: JointState) -> Mood { Mood(rawValue: moodForState[state.index])! }
}

// MARK: - Context

public enum BanditContext {
    public static let dimension = 1 + Activity.allCases.count + Place.allCases.count + JointState.count // 36

    /// Build x = [1, activity marginals, place marginals, joint belief].
    public static func vector(from belief: ContextBelief) -> [Double] {
        [1.0] + belief.activityMarginal + belief.placeMarginal + belief.joint
    }

    /// One-hot joint belief for a pure state (used to inject the LUT prior).
    public static func oneHot(_ state: JointState) -> [Double] {
        var joint = [Double](repeating: 0, count: JointState.count)
        joint[state.index] = 1
        return vector(from: ContextBelief(joint: joint))
    }
}

// MARK: - Persisted state

/// Per-arm A (flattened row-major d*d) and b (d). Codable so the bandit survives app restarts.
public struct BanditState: Codable, Sendable, Equatable {
    public var dimension: Int
    public var A: [[Double]]   // per arm: flattened d*d
    public var b: [[Double]]   // per arm: d
}

// MARK: - LinUCB

public final class LinUCB {
    public let config: BanditConfig
    private let d: Int
    private var A: [[Double]]     // [arm][d*d]
    private var b: [[Double]]     // [arm][d]

    public var armCount: Int { config.moods.count }

    public init(config: BanditConfig = BanditConfig(), prior: OnboardingTable? = nil) {
        let dim = BanditContext.dimension
        let arms = config.moods.count
        let lambda = config.lambda
        self.config = config
        self.d = dim
        self.A = (0..<arms).map { _ in Self.identity(dim, scale: lambda) }
        self.b = (0..<arms).map { _ in [Double](repeating: 0, count: dim) }
        if let prior { injectPrior(prior) }
    }

    public init(config: BanditConfig, state: BanditState) {
        self.config = config
        self.d = state.dimension
        self.A = state.A
        self.b = state.b
    }

    /// Inject the LUT as n0 pseudo-observations per joint state with reward 1 for the LUT mood.
    private func injectPrior(_ lut: OnboardingTable) {
        for i in 0..<JointState.count {
            let x = BanditContext.oneHot(JointState(index: i))
            let arm = lut.moodForState[i]
            for _ in 0..<Int(config.n0.rounded()) { update(arm: arm, x: x, reward: 1.0) }
        }
    }

    /// Score every arm for context x; returns [score] over arms.
    public func scores(_ x: [Double]) -> [Double] {
        precondition(x.count == d, "context dimension mismatch")
        return (0..<armCount).map { arm in
            let Ainv = Self.invert(A[arm], d)
            let theta = Self.matVec(Ainv, b[arm], d)
            let mean = Self.dot(theta, x)
            let variance = Self.dot(x, Self.matVec(Ainv, x, d))
            return mean + config.alphaUcb * max(variance, 0).squareRoot()
        }
    }

    /// Choose the best arm (mood) for the current belief.
    public func selectArm(_ belief: ContextBelief) -> Int {
        argmax(scores(BanditContext.vector(from: belief)))
    }

    public func selectMood(_ belief: ContextBelief) -> Mood {
        Mood(rawValue: selectArm(belief))!
    }

    /// Apply a reward for a played arm at the context where it was chosen.
    public func update(arm: Int, x: [Double], reward: Double) {
        precondition(x.count == d, "context dimension mismatch")
        for i in 0..<d {
            b[arm][i] += reward * x[i]
            let row = i * d
            for j in 0..<d { A[arm][row + j] += x[i] * x[j] }
        }
    }

    /// Translate user feedback into reward updates (section 5).
    public func apply(feedback: FeedbackEvent, playedArm: Int, belief: ContextBelief) {
        let x = BanditContext.vector(from: belief)
        switch feedback {
        case .skip(let s):
            update(arm: playedArm, x: x, reward: s < config.skipThresholdS ? 0.0 : 1.0)
        case .like, .listenedThrough:
            update(arm: playedArm, x: x, reward: 1.0)
        case .manualOverride(let to):
            update(arm: playedArm, x: x, reward: 0.0)
            update(arm: to.rawValue, x: x, reward: 1.0)
        }
    }

    public func snapshot() -> BanditState { BanditState(dimension: d, A: A, b: b) }

    // MARK: linear algebra (small dense, Gauss-Jordan; d = 36)

    static func identity(_ n: Int, scale: Double) -> [Double] {
        var m = [Double](repeating: 0, count: n * n)
        for i in 0..<n { m[i * n + i] = scale }
        return m
    }

    static func dot(_ a: [Double], _ b: [Double]) -> Double {
        var s = 0.0
        for i in 0..<a.count { s += a[i] * b[i] }
        return s
    }

    static func matVec(_ m: [Double], _ v: [Double], _ n: Int) -> [Double] {
        var out = [Double](repeating: 0, count: n)
        for i in 0..<n {
            let row = i * n
            var s = 0.0
            for j in 0..<n { s += m[row + j] * v[j] }
            out[i] = s
        }
        return out
    }

    /// Invert an n*n row-major matrix by Gauss-Jordan with partial pivoting.
    static func invert(_ m: [Double], _ n: Int) -> [Double] {
        var a = m
        var inv = identity(n, scale: 1.0)
        for col in 0..<n {
            // pivot
            var piv = col
            var best = abs(a[col * n + col])
            for r in (col + 1)..<n {
                let v = abs(a[r * n + col])
                if v > best { best = v; piv = r }
            }
            if piv != col {
                for j in 0..<n {
                    a.swapAt(col * n + j, piv * n + j)
                    inv.swapAt(col * n + j, piv * n + j)
                }
            }
            let diag = a[col * n + col]
            let d = diag == 0 ? 1e-12 : diag
            for j in 0..<n { a[col * n + j] /= d; inv[col * n + j] /= d }
            for r in 0..<n where r != col {
                let f = a[r * n + col]
                if f == 0 { continue }
                for j in 0..<n {
                    a[r * n + j] -= f * a[col * n + j]
                    inv[r * n + j] -= f * inv[col * n + j]
                }
            }
        }
        return inv
    }
}
