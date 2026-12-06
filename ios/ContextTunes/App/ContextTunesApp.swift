// App entry point. Wires the motion source -> engine -> player and shows the Now / Sensors / Lab UI.

import Combine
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
    @Published var isLiked = false
    @Published var belief: ContextBelief?
    @Published var mostLikely: JointState?
    @Published var baselineState: JointState?
    @Published var shouldSwitch = false
    @Published var magneticAccuracyLow = false

    // Ground truth marked in the Lab tab during the acceptance walk (logged with every hop).
    @Published var truthActivity: Activity?
    @Published var truthPlace: Place?
    @Published var sessionFileURL: URL?
    private let logger = SessionLogger()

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
        logger.start()
        sessionFileURL = logger.fileURL
        motion.start { [weak self] sample in
            Task { @MainActor in
                guard let self else { return }
                let previous = engine.latest?.timestamp
                engine.ingest(sample)
                // Act once per hop (every 2.5 s), not on every 100 Hz sample: `engine.latest` stays
                // the same between hops, and re-applying it would re-trigger the player hundreds of
                // times per gate event.
                guard let event = engine.latest, event.timestamp != previous else { return }
                self.refresh()
                let moodBefore = self.player.currentMood
                self.player.updateContext(event.belief, forceSwitch: event.shouldSwitch)
                self.refreshPlayer()
                self.logger.log(event: event, mood: self.player.currentMood,
                                musicChanged: moodBefore != nil && self.player.currentMood != moodBefore,
                                truthActivity: self.truthActivity, truthPlace: self.truthPlace)
            }
        }
    }

    func stop() { motion.stop(); logger.stop(); player.stop(); refreshPlayer(); running = false }

    func skip() { player.skip(); refreshPlayer() }
    func like() { player.like(); refreshPlayer() }
    func override(to mood: Mood) { player.override(to: mood); refreshPlayer() }
    func resetLearning() { player.resetLearning() }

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
        isLiked = player.isLiked
    }
}
