// swift-tools-version: 6.2
import PackageDescription

// Pure-Swift core logic for ContextTunes: value types, feature extraction, HMM fusion and the
// LinUCB bandit. No UIKit/CoreMotion/CoreML so it builds and tests on macOS with `swift test`.
// The iOS app target (ios/ContextTunes, created in Xcode) depends on this package.
let package = Package(
    name: "ContextCore",
    platforms: [.iOS(.v26), .macOS(.v26)],
    products: [
        .library(name: "ContextCore", targets: ["ContextCore"])
    ],
    targets: [
        .target(name: "ContextCore"),
        .testTarget(
            name: "ContextCoreTests",
            dependencies: ["ContextCore"],
            resources: [.copy("Fixtures")]
        ),
    ]
)
