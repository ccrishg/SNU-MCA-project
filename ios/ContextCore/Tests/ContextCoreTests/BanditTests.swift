import Foundation
import Testing
@testable import ContextCore

private func pureBelief(_ state: JointState) -> ContextBelief {
    var joint = [Double](repeating: 0, count: JointState.count)
    joint[state.index] = 1
    return ContextBelief(joint: joint)
}

/// A simple LUT: activity decides the mood (still->calm, walking->relaxed, running->energetic,
/// cycling->groove, vehicle->commute), for all places.
private func activityLUT() -> OnboardingTable {
    var m = [Int](repeating: 0, count: JointState.count)
    for i in 0..<JointState.count {
        m[i] = JointState(index: i).activity.rawValue  // activity index == same-named mood index
    }
    return OnboardingTable(moodForState: m)
}

@Suite("LinUCB bandit")
struct BanditTests {
    @Test("Context vector has the contract dimension and layout")
    func contextVector() {
        #expect(BanditContext.dimension == 36)
        let x = BanditContext.vector(from: pureBelief(JointState(.walking, .cafeteria)))
        #expect(x.count == 36)
        #expect(x[0] == 1.0)                                   // bias
        #expect(x[1 + Activity.walking.rawValue] == 1.0)       // activity marginal
        #expect(x[1 + 5 + Place.cafeteria.rawValue] == 1.0)    // place marginal
    }

    @Test("With the LUT prior and no feedback, day-0 choice equals the LUT")
    func coldStartMatchesLUT() {
        let lut = activityLUT()
        let bandit = LinUCB(config: BanditConfig(alphaUcb: 0.0, n0: 5), prior: lut)
        for i in 0..<JointState.count {
            let state = JointState(index: i)
            #expect(bandit.selectMood(pureBelief(state)) == lut.mood(for: state))
        }
    }

    @Test("Reward moves the chosen arm's score up deterministically")
    func rewardShiftsScore() {
        let bandit = LinUCB(config: BanditConfig(alphaUcb: 0.0))
        let belief = pureBelief(JointState(.running, .parking))
        let x = BanditContext.vector(from: belief)
        let before = bandit.scores(x)[Mood.energetic.rawValue]
        bandit.update(arm: Mood.energetic.rawValue, x: x, reward: 1.0)
        let after = bandit.scores(x)[Mood.energetic.rawValue]
        #expect(after > before)
        // deterministic: same update twice gives the same state
        let b2 = LinUCB(config: BanditConfig(alphaUcb: 0.0))
        b2.update(arm: Mood.energetic.rawValue, x: x, reward: 1.0)
        #expect(abs(b2.scores(x)[Mood.energetic.rawValue] - after) < 1e-12)
    }

    @Test("Feedback mapping: early skip = 0, listen-through = 1, override flips")
    func feedbackRewards() {
        let belief = pureBelief(JointState(.still, .library))
        let x = BanditContext.vector(from: belief)

        let skipped = LinUCB(config: BanditConfig(alphaUcb: 0.0))
        skipped.apply(feedback: .skip(withinSeconds: 5), playedArm: Mood.energetic.rawValue, belief: belief)
        #expect(skipped.scores(x)[Mood.energetic.rawValue] == 0.0)  // reward 0 leaves theta at 0

        let kept = LinUCB(config: BanditConfig(alphaUcb: 0.0))
        kept.apply(feedback: .listenedThrough, playedArm: Mood.calm.rawValue, belief: belief)
        #expect(kept.scores(x)[Mood.calm.rawValue] > 0.0)

        let override = LinUCB(config: BanditConfig(alphaUcb: 0.0))
        override.apply(feedback: .manualOverride(to: .relaxed), playedArm: Mood.calm.rawValue, belief: belief)
        #expect(override.scores(x)[Mood.relaxed.rawValue] > override.scores(x)[Mood.calm.rawValue])
    }

    @Test("Matrix inverse is correct on a known small case")
    func inverse() {
        // [[4,7],[2,6]]^-1 = [[0.6,-0.7],[-0.2,0.4]]
        let inv = LinUCB.invert([4, 7, 2, 6], 2)
        let exp = [0.6, -0.7, -0.2, 0.4]
        for i in 0..<4 { #expect(abs(inv[i] - exp[i]) < 1e-9) }
    }

    @Test("Swift LinUCB reproduces the Python golden cold-start scores within 1e-9")
    func pythonParity() throws {
        let url = try #require(Bundle.module.url(forResource: "bandit_cold_start", withExtension: "json",
                                                 subdirectory: "Fixtures"))
        let obj = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        let lut = try #require(obj["lut"] as? [Int])
        let cfg = try #require(obj["config"] as? [String: Any])
        let n0 = (cfg["n0"] as? NSNumber)?.doubleValue ?? 2
        let alpha = (cfg["alpha_ucb"] as? NSNumber)?.doubleValue ?? 0
        let cases = try #require(obj["cases"] as? [[String: Any]])

        let bandit = LinUCB(config: BanditConfig(alphaUcb: alpha, n0: n0),
                            prior: OnboardingTable(moodForState: lut))
        for c in cases {
            let state = (c["state_index"] as? NSNumber)!.intValue
            let expectedArm = (c["selected_arm"] as? NSNumber)!.intValue
            let expectedScores = (c["scores"] as? [Any] ?? []).map { ($0 as? NSNumber)?.doubleValue ?? 0 }
            let x = BanditContext.oneHot(JointState(index: state))
            let got = bandit.scores(x)
            for (g, e) in zip(got, expectedScores) { #expect(abs(g - e) < 1e-9) }
            #expect(argmax(got) == expectedArm)
        }
    }

    @Test("State snapshot round-trips through Codable and reproduces scores")
    func persistence() throws {
        let bandit = LinUCB(config: BanditConfig(alphaUcb: 0.3), prior: activityLUT())
        let belief = pureBelief(JointState(.cycling, .other))
        let x = BanditContext.vector(from: belief)
        let expected = bandit.scores(x)

        let data = try JSONEncoder().encode(bandit.snapshot())
        let state = try JSONDecoder().decode(BanditState.self, from: data)
        let restored = LinUCB(config: BanditConfig(alphaUcb: 0.3), state: state)
        let got = restored.scores(x)
        for i in 0..<got.count { #expect(abs(got[i] - expected[i]) < 1e-9) }
    }
}
