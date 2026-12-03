// Contract types shared across the app and the core logic (docs/PLAN.md, section 8).
// These enums and their order MUST match ml/src/ctx/labels.py (Python) exactly, because the
// Core ML models and the JSON artifacts are produced there.

import Foundation

/// Activity classes, in the training order. Index must match `ACTIVITIES` in labels.py.
public enum Activity: Int, CaseIterable, Sendable, Codable {
    case still, walking, running, cycling, vehicle

    public var id: String {
        ["still", "walking", "running", "cycling", "vehicle"][rawValue]
    }
}

/// Place classes, in the training order. Index must match `PLACES` in labels.py.
public enum Place: Int, CaseIterable, Sendable, Codable {
    case library, lecture, cafeteria, parking, other

    public var id: String {
        ["library", "lecture", "cafeteria", "parking", "other"][rawValue]
    }
}

/// Music moods, in the bandit-arm order. Index must match `MOODS` in labels.py.
public enum Mood: Int, CaseIterable, Sendable, Codable {
    case calm, relaxed, energetic, groove, commute

    public var id: String {
        ["calm", "relaxed", "energetic", "groove", "commute"][rawValue]
    }
}

/// A joint (activity, place) state. Index == activity.rawValue * PLACES + place.rawValue,
/// the same convention as `joint_index` in labels.py (25 states).
public struct JointState: Hashable, Sendable, Codable {
    public let activity: Activity
    public let place: Place

    public init(_ activity: Activity, _ place: Place) {
        self.activity = activity
        self.place = place
    }

    public static let count = Activity.allCases.count * Place.allCases.count  // 25

    public var index: Int { activity.rawValue * Place.allCases.count + place.rawValue }

    public init(index: Int) {
        precondition((0..<Self.count).contains(index), "joint index out of range")
        self.init(Activity(rawValue: index / Place.allCases.count)!,
                  Place(rawValue: index % Place.allCases.count)!)
    }
}

/// Belief over the joint state plus the activity/place marginals, after temporal fusion.
public struct ContextBelief: Sendable, Equatable {
    /// 25 probabilities over the joint states, summing to ~1.
    public let joint: [Double]

    public init(joint: [Double]) {
        precondition(joint.count == JointState.count, "joint belief must have 25 entries")
        self.joint = joint
    }

    public var activityMarginal: [Double] {
        var m = [Double](repeating: 0, count: Activity.allCases.count)
        for s in 0..<JointState.count { m[s / Place.allCases.count] += joint[s] }
        return m
    }

    public var placeMarginal: [Double] {
        var m = [Double](repeating: 0, count: Place.allCases.count)
        for s in 0..<JointState.count { m[s % Place.allCases.count] += joint[s] }
        return m
    }

    public var mostLikely: JointState { JointState(index: argmax(joint)) }

    public func probability(of state: JointState) -> Double { joint[state.index] }
}

/// Emitted by the perception engine each hop; drives the player and the S0-vs-S3 log.
public struct ContextEvent: Sendable {
    public let timestamp: TimeInterval
    public let belief: ContextBelief
    public let mostLikely: JointState
    /// True when the gated threshold decided the music should change.
    public let shouldSwitch: Bool
    /// Baseline S0 decision (lookup table over the per-window argmax), logged in parallel.
    public let baselineState: JointState

    public init(timestamp: TimeInterval, belief: ContextBelief, mostLikely: JointState,
                shouldSwitch: Bool, baselineState: JointState) {
        self.timestamp = timestamp
        self.belief = belief
        self.mostLikely = mostLikely
        self.shouldSwitch = shouldSwitch
        self.baselineState = baselineState
    }
}

/// User feedback used as the bandit reward signal.
public enum FeedbackEvent: Sendable, Equatable {
    case skip(withinSeconds: Double)
    case like
    case listenedThrough
    case manualOverride(to: Mood)
}

@inlinable
public func argmax(_ xs: [Double]) -> Int {
    precondition(!xs.isEmpty, "argmax of empty array")
    var best = 0
    for i in 1..<xs.count where xs[i] > xs[best] { best = i }
    return best
}
