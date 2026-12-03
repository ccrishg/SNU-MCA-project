# iOS app (ContextTunes)

- `ContextCore/` — pure-Swift core logic as a local Swift Package: contract types (`Types.swift`),
  and later feature extraction, HMM fusion and the LinUCB bandit. Builds and tests on macOS with
  `swift test` (run it from `ios/ContextCore`). No UIKit/CoreMotion/CoreML, so the maths is testable
  off-device against the Python golden fixtures.
- `Config/` — build settings. `Base.xcconfig` is selected in Xcode; it `#include?`s your own
  `Signing.local.xcconfig` (copy it from `Signing.example.xcconfig`; it is gitignored).
- `ContextTunes/` — the SwiftUI app target, created in Xcode in T7 (see docs/PLAN.md). It depends on
  the `ContextCore` package and holds the CoreMotion / Core ML / AVFoundation adapters and the UI.

## Build the core logic

```bash
cd ios/ContextCore
swift test
```

## Create the app (T7, in Xcode, once)

1. New App, SwiftUI, name `ContextTunes`, location `ios/`, deployment target iOS 26.0.
2. Add Background Modes > Audio and the `NSMotionUsageDescription` Info key.
3. Project > Info > Configurations: set the config file to `ios/Config/Base.xcconfig`.
4. Add the local package `ios/ContextCore` (File > Add Package Dependencies > Add Local).
5. Copy `Config/Signing.example.xcconfig` to `Config/Signing.local.xcconfig` and fill it in.
