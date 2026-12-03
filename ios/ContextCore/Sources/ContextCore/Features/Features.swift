// Feature extraction, the Swift port of ctx/features.py and ctx/dsp/magnetic.py
// (docs/PLAN.md, section 5). Must reproduce the Python golden fixtures within 1e-4.

import Foundation

public enum Features {
    /// Activity features for a window of total acceleration `a` and gyroscope `w` (both [T] vectors).
    /// Returns 6 channels, each length T: |a|, a_v, a_h, |w|, w_v, w_h, as a [6][T] row-major array
    /// (channel-first, the model's input layout).
    public static func activity(a: [Vector3], w: [Vector3]) -> [[Double]] {
        precondition(a.count == w.count && !a.isEmpty, "a and w must align and be non-empty")
        let gHat = a.mean().unit()
        let t = a.count
        var aMag = [Double](repeating: 0, count: t)
        var aV = [Double](repeating: 0, count: t)
        var aH = [Double](repeating: 0, count: t)
        var wMag = [Double](repeating: 0, count: t)
        var wV = [Double](repeating: 0, count: t)
        var wH = [Double](repeating: 0, count: t)
        for i in 0..<t {
            aMag[i] = a[i].norm
            aV[i] = a[i].dot(gHat)
            aH[i] = (a[i] - gHat * aV[i]).norm
            wMag[i] = w[i].norm
            wV[i] = w[i].dot(gHat)
            wH[i] = (w[i] - gHat * wV[i]).norm
        }
        return [aMag, aV, aH, wMag, wV, wH]
    }

    /// Yaw-invariant magnetic components (B_v, B_h, |B|) for a calibrated field `b` and ground
    /// direction `down` (both [T] vectors). Returns [T] triples. Mirrors magnetic_components().
    public static func magneticComponents(b: [Vector3], down: [Vector3]) -> [(bv: Double, bh: Double, babs: Double)] {
        precondition(b.count == down.count, "b and down must align")
        return zip(b, down).map { bi, di in
            let d = di.unit()
            let babs = bi.norm
            let bv = bi.dot(d)
            let bh = (babs * babs - bv * bv >= 0 ? (babs * babs - bv * bv) : 0).squareRoot()
            return (bv, bh, babs)
        }
    }

    /// Place features as 3 channels, each length T: B_v, B_h, |B| (channel-first).
    public static func place(components: [(bv: Double, bh: Double, babs: Double)]) -> [[Double]] {
        [components.map(\.bv), components.map(\.bh), components.map(\.babs)]
    }
}
