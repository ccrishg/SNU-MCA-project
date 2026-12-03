import Foundation
import Testing
@testable import ContextCore

@Suite("Contract types")
struct TypesTests {
    @Test("Class orders match labels.py")
    func classOrders() {
        #expect(Activity.allCases.map(\.id) == ["still", "walking", "running", "cycling", "vehicle"])
        #expect(Place.allCases.map(\.id) == ["library", "lecture", "cafeteria", "parking", "other"])
        #expect(Mood.allCases.map(\.id) == ["calm", "relaxed", "energetic", "groove", "commute"])
    }

    @Test("Joint index matches activity*5 + place")
    func jointIndex() {
        #expect(JointState.count == 25)
        #expect(JointState(.still, .library).index == 0)
        #expect(JointState(.vehicle, .other).index == 24)
        // round-trip every state
        for i in 0..<JointState.count {
            #expect(JointState(index: i).index == i)
        }
    }

    @Test("Marginals sum to the joint total and pick the right class")
    func marginals() {
        // all mass on (walking, cafeteria) -> index 1*5 + 2 = 7
        var joint = [Double](repeating: 0, count: 25)
        joint[JointState(.walking, .cafeteria).index] = 1.0
        let b = ContextBelief(joint: joint)
        #expect(b.mostLikely == JointState(.walking, .cafeteria))
        #expect(abs(b.activityMarginal[Activity.walking.rawValue] - 1.0) < 1e-12)
        #expect(abs(b.placeMarginal[Place.cafeteria.rawValue] - 1.0) < 1e-12)
        #expect(abs(b.activityMarginal.reduce(0, +) - 1.0) < 1e-12)
    }

    @Test("argmax returns the first max")
    func argmaxFirstMax() {
        #expect(argmax([0.1, 0.5, 0.5, 0.2]) == 1)
        #expect(argmax([3.0]) == 0)
    }

    @Test("Codable round-trip for the enums")
    func codable() throws {
        let data = try JSONEncoder().encode([Activity.vehicle, .still])
        let back = try JSONDecoder().decode([Activity].self, from: data)
        #expect(back == [.vehicle, .still])
    }
}
