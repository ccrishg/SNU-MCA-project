// Linear resampling to a fixed grid. Mirrors ctx/dsp/resample.py (docs/PLAN.md, section 5):
// linear interpolation by timestamp, no antialias, so Python and Swift agree bit-for-bit within
// floating tolerance. Verified against the golden fixture features_resample.json.

import Foundation

public enum Resample {
    /// Interpolate `values` (one [k]-vector per sample) onto a uniform grid at `hz`.
    /// `times` must be non-decreasing seconds. Returns (grid, resampled) with resampled[i] a [k]-vector.
    public static func toGrid(times: [Double], values: [[Double]], hz: Double,
                              t0: Double? = nil, t1: Double? = nil) -> (grid: [Double], values: [[Double]]) {
        precondition(times.count == values.count && !times.isEmpty, "times and values must align and be non-empty")
        let a = t0 ?? times.first!
        let b = t1 ?? times.last!
        let n = max(Int((b - a) * hz) + 1, 1)   // matches numpy floor((b-a)*hz)+1 for the grids we use
        let grid = (0..<n).map { a + Double($0) / hz }
        let k = values[0].count
        var out = [[Double]](repeating: [Double](repeating: 0, count: k), count: n)
        for ch in 0..<k {
            let col = values.map { $0[ch] }
            for (i, t) in grid.enumerated() {
                out[i][ch] = interp(t, xs: times, ys: col)
            }
        }
        return (grid, out)
    }

    /// Scalar linear interpolation with numpy-style clamping outside the range.
    static func interp(_ x: Double, xs: [Double], ys: [Double]) -> Double {
        if x <= xs.first! { return ys.first! }
        if x >= xs.last! { return ys.last! }
        var lo = 0
        var hi = xs.count - 1
        while hi - lo > 1 {
            let mid = (lo + hi) / 2
            if xs[mid] <= x { lo = mid } else { hi = mid }
        }
        let span = xs[hi] - xs[lo]
        if span == 0 { return ys[lo] }
        let w = (x - xs[lo]) / span
        return ys[lo] + w * (ys[hi] - ys[lo])
    }
}
