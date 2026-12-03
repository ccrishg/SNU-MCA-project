// Minimal 3-vector helpers used by the feature extractors. Kept dependency-free (no simd) so the
// maths is identical to the Python reference and easy to audit.

import Foundation

public struct Vector3: Sendable, Equatable {
    public var x, y, z: Double
    public init(_ x: Double, _ y: Double, _ z: Double) { self.x = x; self.y = y; self.z = z }
    public init(_ a: [Double]) { precondition(a.count == 3); self.init(a[0], a[1], a[2]) }

    public static func + (l: Vector3, r: Vector3) -> Vector3 { Vector3(l.x + r.x, l.y + r.y, l.z + r.z) }
    public static func - (l: Vector3, r: Vector3) -> Vector3 { Vector3(l.x - r.x, l.y - r.y, l.z - r.z) }
    public static func * (l: Vector3, s: Double) -> Vector3 { Vector3(l.x * s, l.y * s, l.z * s) }

    public func dot(_ o: Vector3) -> Double { x * o.x + y * o.y + z * o.z }
    public var norm: Double { (x * x + y * y + z * z).squareRoot() }
    public func unit(eps: Double = 1e-12) -> Vector3 { self * (1.0 / Swift.max(norm, eps)) }
    public var array: [Double] { [x, y, z] }
}

extension Array where Element == Vector3 {
    /// Component-wise mean of a window of vectors.
    func mean() -> Vector3 {
        guard !isEmpty else { return Vector3(0, 0, 0) }
        var s = Vector3(0, 0, 0)
        for v in self { s = s + v }
        return s * (1.0 / Double(count))
    }
}
