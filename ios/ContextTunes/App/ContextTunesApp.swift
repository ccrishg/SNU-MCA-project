// App entry point. Wires the motion source -> engine -> player and shows the Now / Sensors / Lab UI.

import SwiftUI
import ContextCore

@main
struct ContextTunesApp: App {
    @StateObject private var model = AppModel()

    var body: some Scene {
        WindowGroup {
            RootView().environmentObject(model)
        }
    }
}

@MainActor
final class AppModel: ObservableObject {
    let engine: ContextEngine?
    let player: MoodPlayer
    private let motion = MotionSource()
    @Published var running = false
    @Published var initError: String?

    init() {
        player = MoodPlayer()
        var eng: ContextEngine?
        do { eng = try ContextEngine(variant: .w8) }
        catch { eng = nil; self.initError = "\(error.localizedDescription)" }
        engine = eng
    }

    func start() {
        guard let engine else { return }
        running = true
        motion.start { [weak self] sample in
            Task { @MainActor in
                guard let self else { return }
                engine.ingest(sample)
                if let event = engine.latest, let belief = engine.belief {
                    self.player.updateContext(belief, forceSwitch: event.shouldSwitch)
                }
            }
        }
    }

    func stop() { motion.stop(); running = false }
}
