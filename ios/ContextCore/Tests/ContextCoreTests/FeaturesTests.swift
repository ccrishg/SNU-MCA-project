import Foundation
import Testing
@testable import ContextCore

/// Loads a golden fixture JSON from the test bundle.
private func fixture(_ name: String) throws -> [String: Any] {
    let url = try #require(Bundle.module.url(forResource: name, withExtension: "json", subdirectory: "Fixtures"))
    let data = try Data(contentsOf: url)
    return try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
}

private func matrix(_ any: Any?) -> [[Double]] {
    (any as? [[Any]] ?? []).map { row in row.map { ($0 as? NSNumber)?.doubleValue ?? 0 } }
}

private func vectors(_ any: Any?) -> [Vector3] { matrix(any).map(Vector3.init) }

private func maxAbsDiff(_ a: [[Double]], _ b: [[Double]]) -> Double {
    var m = 0.0
    for (ra, rb) in zip(a, b) {
        for (x, y) in zip(ra, rb) { m = max(m, abs(x - y)) }
    }
    return m
}

@Suite("Feature parity with Python golden fixtures")
struct FeaturesTests {
    @Test("resample matches Python within 1e-4")
    func resample() throws {
        let f = try fixture("features_resample")
        let tIn = (f["t_in"] as? [Any] ?? []).map { ($0 as? NSNumber)?.doubleValue ?? 0 }
        let vIn = matrix(f["v_in"])
        let hz = (f["hz"] as? NSNumber)?.doubleValue ?? 50
        let (grid, out) = Resample.toGrid(times: tIn, values: vIn, hz: hz)
        let gExp = (f["t_out"] as? [Any] ?? []).map { ($0 as? NSNumber)?.doubleValue ?? 0 }
        #expect(grid.count == gExp.count)
        #expect(maxAbsDiff([grid], [gExp]) < 1e-4)
        #expect(maxAbsDiff(out, matrix(f["v_out"])) < 1e-4)
    }

    @Test("activity features match Python within 1e-4")
    func activity() throws {
        let f = try fixture("features_activity")
        let got = Features.activity(a: vectors(f["a"]), w: vectors(f["w"]))
        let exp = matrix(f["features"])
        #expect(got.count == 6 && got[0].count == 250)
        #expect(maxAbsDiff(got, exp) < 1e-4)
    }

    @Test("place features match Python within 1e-4")
    func place() throws {
        let f = try fixture("features_place")
        let comps = Features.magneticComponents(b: vectors(f["b"]), down: vectors(f["down"]))
        let got = Features.place(components: comps)
        let exp = matrix(f["features"])
        #expect(got.count == 3 && got[0].count == 100)
        #expect(maxAbsDiff(got, exp) < 1e-4)
    }
}
