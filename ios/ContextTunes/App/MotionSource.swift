// CoreMotion device-motion source at 100 Hz. Converts to the common convention used by the
// features (a = -9.80665*(userAcceleration + gravity); down = gravity/|gravity|; calibrated
// magnetic field in µT) and yields Sendable samples to an AsyncStream.
//
// Swift 6 note: CMDeviceMotionHandler is not @Sendable, so the handler is built in a nonisolated
// context and only copies plain Doubles into a Sendable struct before yielding.

import CoreMotion
import Foundation
import ContextCore

/// One resampled-ready sample in the common convention.
/// `nonisolated`: the app target defaults to MainActor isolation (SWIFT_DEFAULT_ACTOR_ISOLATION), but
/// this struct is built on the CoreMotion queue.
nonisolated struct MotionSample: Sendable {
    let t: Double          // seconds since start
    let a: Vector3         // total acceleration, m/s^2 (common/SHL sign)
    let w: Vector3         // gyroscope, rad/s
    let down: Vector3      // unit vector to the ground, device axes
    let field: Vector3     // calibrated magnetic field, µT
    let fieldAccuracy: Int // CMMagneticFieldCalibrationAccuracy rawValue
}

// `nonisolated` so the device-motion handler below is NOT inferred as MainActor-isolated (the
// target's default isolation). It runs on `queue`; with Swift 6 runtime isolation checks a
// MainActor-inferred handler would trap on the first sample.
nonisolated final class MotionSource: @unchecked Sendable {
    private let manager = CMMotionManager()
    private let queue = OperationQueue()
    private let g0 = 9.80665
    private var t0: TimeInterval?

    var isAvailable: Bool { manager.isDeviceMotionAvailable }

    func start(hz: Double = 100, _ onSample: @escaping @Sendable (MotionSample) -> Void) {
        guard manager.isDeviceMotionAvailable else { return }
        t0 = nil  // reset before updates begin; no handler is running yet, so this is safe
        manager.deviceMotionUpdateInterval = 1.0 / hz
        queue.maxConcurrentOperationCount = 1  // serial: the handler never runs concurrently with itself
        // xArbitraryCorrectedZVertical: magnetometer-corrected yaw, calibrated magnetic field.
        manager.startDeviceMotionUpdates(using: .xArbitraryCorrectedZVertical, to: queue) { [weak self] dm, _ in
            guard let self, let dm else { return }
            if self.t0 == nil { self.t0 = dm.timestamp }
            let t = dm.timestamp - (self.t0 ?? dm.timestamp)
            let acc = Vector3(dm.userAcceleration.x, dm.userAcceleration.y, dm.userAcceleration.z)
            let grav = Vector3(dm.gravity.x, dm.gravity.y, dm.gravity.z)
            // CoreMotion acceleration/gravity are in g; total accel common sign = -9.80665*(user+gravity)
            let a = (acc + grav) * (-self.g0)
            let down = grav.unit()  // gravity in g, direction is what we need
            let f = dm.magneticField.field
            let sample = MotionSample(
                t: t,
                a: a,
                w: Vector3(dm.rotationRate.x, dm.rotationRate.y, dm.rotationRate.z),
                down: down,
                field: Vector3(f.x, f.y, f.z),
                fieldAccuracy: Int(dm.magneticField.accuracy.rawValue)
            )
            onSample(sample)
        }
    }

    func stop() {
        manager.stopDeviceMotionUpdates()
        // t0 is left untouched here (it is owned by the serial motion queue); start() resets it.
    }
}
