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
    private let engine: ContextEngine?
    private let player: MoodPlayer
    private let motion = MotionSource()

    @Published var running = false
    @Published var initError: String?

    // Mirrored state so SwiftUI redraws (nested ObservableObjects are not observed transitively).
    @Published var moodName: String = "—"
    @Published var trackTitle: String = "—"
    @Published var belief: ContextBelief?
    @Published var mostLikely: JointState?
    @Published var baselineState: JointState?
    @Published var shouldSwitch = false
    @Published var magneticAccuracyLow = false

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
                self.refresh()
                if let event = engine.latest, let belief = engine.belief {
                    self.player.updateContext(belief, forceSwitch: event.shouldSwitch)
                    self.refreshPlayer()
                }
            }
        }
    }

    func stop() { motion.stop(); running = false }

    func skip() { player.skip(); refreshPlayer() }
    func like() { player.like() }
    func override(to mood: Mood) { player.override(to: mood); refreshPlayer() }

    private func refresh() {
        guard let engine else { return }
        belief = engine.belief
        mostLikely = engine.latest?.mostLikely
        baselineState = engine.latest?.baselineState
        shouldSwitch = engine.latest?.shouldSwitch ?? false
        magneticAccuracyLow = engine.magneticAccuracyLow
    }

    private func refreshPlayer() {
        moodName = player.currentMood?.id.capitalized ?? "—"
        trackTitle = player.currentTitle
    }
}
