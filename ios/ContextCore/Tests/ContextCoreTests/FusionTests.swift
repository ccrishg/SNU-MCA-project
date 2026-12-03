import Foundation
import Testing
@testable import ContextCore

@Suite("HMM fusion")
struct FusionTests {

    // MARK: - Helpers for building small inline params (no golden fixtures yet; T10 adds those).

    /// Identity transition in natural log: diagonal 0 (= log 1), off-diagonal a large negative
    /// number (≈ log 0). With this, the forward recursion keeps each state's mass on itself.
    static func logIdentity(offDiagonal: Double = -1e9) -> [[Double]] {
        let n = JointState.count
        var m = [[Double]](repeating: [Double](repeating: offDiagonal, count: n), count: n)
        for i in 0..<n { m[i][i] = 0.0 }
        return m
    }

    /// Params that reduce the HMM to the per-window joint argmax (S0): identity transition,
    /// kappa = 1, uniform priors, so the emission argmax is (argmax q_A, argmax q_L).
    static func s0Params(theta: Double = 0.0, k: Int = 1) -> FusionParams {
        FusionParams(
            states: [],
            logTransition: logIdentity(),
            priorActivity: [Double](repeating: 0.2, count: 5),
            priorPlace: [Double](repeating: 0.2, count: 5),
            kappa: 1.0,
            theta: theta,
            k: k,
            hopS: 2.5
        )
    }

    /// Uniform transition in log space (every target equally likely): log(1/25) everywhere.
    static func logUniformTransition() -> [[Double]] {
        let n = JointState.count
        let v = Foundation.log(1.0 / Double(n))
        return [[Double]](repeating: [Double](repeating: v, count: n), count: n)
    }

    /// A tiny deterministic LCG so the "random logits" tests are reproducible.
    struct LCG {
        var state: UInt64
        init(_ seed: UInt64) { state = seed }
        mutating func next() -> Double {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            // top 53 bits -> [0, 1)
            return Double(state >> 11) * (1.0 / 9007199254740992.0)
        }
        mutating func logits(_ n: Int, scale: Double = 4.0) -> [Double] {
            (0..<n).map { _ in (next() - 0.5) * 2.0 * scale }
        }
    }

    // MARK: - Test 1: reduces to S0 (per-window joint argmax) under identity T, kappa 1, uniform priors.

    @Test("Belief argmax equals the per-window joint argmax under identity transition")
    func reducesToS0() {
        // S0 is the per-WINDOW joint argmax. With an identity transition the forward recursion keeps
        // temporal memory (alpha_t ∝ e_t ⊙ alpha_{t-1}), so a running sequence accumulates evidence and
        // need not match the latest window's argmax. The "reduces to S0" property therefore holds for a
        // single window with no carry-over: reset before each window and check the first-hop belief,
        // whose argmax is exactly (argmax q_A, argmax q_L) under kappa=1 and uniform priors.
        let hmm = ContextHMM(params: Self.s0Params())
        var rng = LCG(42)
        for _ in 0..<200 {
            let aLogits = rng.logits(5)
            let lLogits = rng.logits(5)
            hmm.reset()  // single-window check: no temporal carry-over
            let (belief, _) = hmm.step(activityLogits: aLogits, placeLogits: lLogits)

            let expected = JointState(Activity(rawValue: argmax(aLogits))!,
                                      Place(rawValue: argmax(lLogits))!)
            #expect(belief.mostLikely == expected)
        }
    }

    // MARK: - Test 2: the belief always sums to ~1 over several steps with random logits.

    @Test("Belief sums to ~1 over many steps with random logits")
    func beliefNormalised() {
        // Use a non-trivial (uniform) transition and non-unit kappa/temperatures to exercise the
        // log-space recursion, not just the diagonal case.
        let params = FusionParams(
            states: [],
            logTransition: Self.logUniformTransition(),
            priorActivity: [0.3, 0.25, 0.1, 0.1, 0.25],
            priorPlace: [0.2, 0.2, 0.2, 0.2, 0.2],
            kappa: 1.7,
            theta: 0.5,
            k: 3,
            hopS: 2.5
        )
        let hmm = ContextHMM(params: params,
                             temperatureActivity: 1.3,
                             temperaturePlace: 0.9)
        hmm.reset()
        var rng = LCG(7)
        for _ in 0..<500 {
            let (belief, _) = hmm.step(activityLogits: rng.logits(5),
                                       placeLogits: rng.logits(5))
            let sum = belief.joint.reduce(0, +)
            #expect(abs(sum - 1.0) < 1e-9)
            #expect(belief.joint.allSatisfy { $0 >= 0 && $0.isFinite })
        }
    }

    // MARK: - Test 3: the gate only fires after k consecutive hops above theta.

    @Test("Change gate fires only after k consecutive hops above theta")
    func gateAfterKHops() {
        // theta low, k = 3, identity transition. Feed strongly-peaked logits for the SAME state so the
        // top probability is above theta every hop; the gate must stay false for hops 1 and 2 and fire
        // on hop 3, then reset and fire again on hop 6.
        let params = Self.s0Params(theta: 0.5, k: 3)
        let hmm = ContextHMM(params: params)
        hmm.reset()

        // Peaked logits: (walking, cafeteria) dominates -> belief[7] well above 0.5.
        let aLogits: [Double] = [0, 10, 0, 0, 0]   // walking
        let lLogits: [Double] = [0, 0, 10, 0, 0]   // cafeteria
        let target = JointState(.walking, .cafeteria)

        var fired: [Bool] = []
        for _ in 0..<6 {
            let (belief, shouldSwitch) = hmm.step(activityLogits: aLogits, placeLogits: lLogits)
            #expect(belief.mostLikely == target)
            #expect(belief.probability(of: target) > 0.5)  // precondition for the gate
            fired.append(shouldSwitch)
        }
        // hops:      1      2      3     4      5      6
        #expect(fired == [false, false, true, false, false, true])
    }

    @Test("Change gate resets when confidence drops below theta before reaching k")
    func gateResetsOnDrop() {
        // Use a UNIFORM (memoryless) transition so each hop's belief reflects only the current window:
        // with identity transition the accumulated alpha would keep confidence high across a single flat
        // window, which would defeat the drop we want to test. Uniform T gives alpha_t ∝ e_t each hop.
        let params = FusionParams(
            states: [],
            logTransition: Self.logUniformTransition(),
            priorActivity: [Double](repeating: 0.2, count: 5),
            priorPlace: [Double](repeating: 0.2, count: 5),
            kappa: 1.0,
            theta: 0.5,
            k: 3,
            hopS: 2.5
        )
        let hmm = ContextHMM(params: params)
        hmm.reset()

        let peakedA: [Double] = [0, 10, 0, 0, 0]
        let peakedL: [Double] = [0, 0, 10, 0, 0]
        let flat: [Double] = [0, 0, 0, 0, 0]  // uniform softmax -> top prob 1/25, below theta

        // Two confident hops (counter -> 2), then a flat hop (counter resets), then it needs 3 more.
        var fired: [Bool] = []
        let inputs: [(a: [Double], l: [Double])] = [
            (peakedA, peakedL),  // 1: count 1
            (peakedA, peakedL),  // 2: count 2
            (flat, flat),        // reset to 0 (below theta)
            (peakedA, peakedL),  // count 1
            (peakedA, peakedL),  // count 2
            (peakedA, peakedL),  // count 3 -> fire
        ]
        for input in inputs {
            let (_, shouldSwitch) = hmm.step(activityLogits: input.a, placeLogits: input.l)
            fired.append(shouldSwitch)
        }
        #expect(fired == [false, false, false, false, false, true])
    }

    // MARK: - Test 4: Codable round-trip of FusionParams from a small JSON string.

    @Test("FusionParams round-trips through the JSON contract")
    func codableRoundTrip() throws {
        // A 2-state-shaped example would not match the 25-state preconditions, so give a valid-shaped
        // but tiny-valued document. Only the JSON *key names* matter for the contract check here, so we
        // build the matrix programmatically and splice numeric values the decoder must preserve.
        let json = """
        {
          "states": ["still|library", "walking|cafeteria"],
          "log_transition": \(Self.jsonMatrix()),
          "prior_activity": [0.3, 0.25, 0.1, 0.1, 0.25],
          "prior_place": [0.2, 0.2, 0.2, 0.2, 0.2],
          "kappa": 1.5,
          "theta": 0.62,
          "k": 4,
          "hop_s": 2.5
        }
        """
        let data = Data(json.utf8)
        let params = try JSONDecoder().decode(FusionParams.self, from: data)

        #expect(params.states == ["still|library", "walking|cafeteria"])
        #expect(params.logTransition.count == 25)
        #expect(params.logTransition[0].count == 25)
        #expect(params.priorActivity == [0.3, 0.25, 0.1, 0.1, 0.25])
        #expect(params.priorPlace == [0.2, 0.2, 0.2, 0.2, 0.2])
        #expect(params.kappa == 1.5)
        #expect(params.theta == 0.62)
        #expect(params.k == 4)
        #expect(params.hopS == 2.5)

        // Encode again and decode: the values must survive a full round-trip.
        let encoded = try JSONEncoder().encode(params)
        let back = try JSONDecoder().decode(FusionParams.self, from: encoded)
        #expect(back == params)

        // The encoded JSON uses the contract's snake_case keys, not the Swift property names.
        let encodedString = String(decoding: encoded, as: UTF8.self)
        #expect(encodedString.contains("log_transition"))
        #expect(encodedString.contains("prior_activity"))
        #expect(encodedString.contains("prior_place"))
        #expect(encodedString.contains("hop_s"))
    }

    /// Produces a 25x25 identity-ish matrix as a JSON array literal string for the round-trip test.
    static func jsonMatrix() -> String {
        let m = logIdentity(offDiagonal: -20.0)
        let rows = m.map { row in "[" + row.map { String($0) }.joined(separator: ",") + "]" }
        return "[" + rows.joined(separator: ",") + "]"
    }

    // MARK: - softmax helper sanity.

    @Test("softmax sums to 1 and respects temperature ordering")
    func softmaxHelper() {
        let s = softmax([1.0, 2.0, 3.0])
        #expect(abs(s.reduce(0, +) - 1.0) < 1e-12)
        #expect(argmax(s) == 2)
        // Higher temperature flattens: the max probability should shrink toward uniform.
        let hot = softmax([1.0, 2.0, 3.0], temperature: 5.0)
        #expect(hot.max()! < s.max()!)
    }
}
