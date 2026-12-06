// Plays bundled Creative-Commons tracks for the mood chosen by the LinUCB bandit. Uses AVFoundation
// with the .playback category so audio continues with the screen locked (needs the Audio background
// mode). Skips / listen-through / likes feed the bandit as rewards.

import AVFoundation
import Combine
import Foundation
import ContextCore
import MediaPlayer

@MainActor
final class MoodPlayer: ObservableObject {
    @Published private(set) var currentMood: Mood?
    @Published private(set) var currentTitle: String = "—"
    @Published private(set) var isPlaying = false

    private var player: AVQueuePlayer?
    private var bandit: LinUCB
    private var lastBelief: ContextBelief?
    private var startTime: Date?
    private var tracks: [Mood: [URL]] = [:]

    init() {
        bandit = Self.loadBandit()
        loadTracks()
        configureSession()
        configureRemoteCommands()
    }

    // MARK: Bandit persistence (T20: learning survives app restarts; reset returns to the table)

    private static var stateURL: URL? {
        try? FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                     appropriateFor: nil, create: true)
            .appendingPathComponent("bandit_state.json")
    }

    /// The saved bandit if there is a compatible one, else a fresh bandit from the onboarding table.
    private static func loadBandit() -> LinUCB {
        let config = Artifacts.banditConfig()
        if let url = stateURL, let data = try? Data(contentsOf: url),
           let state = try? JSONDecoder().decode(BanditState.self, from: data),
           state.dimension == BanditContext.dimension,
           state.A.count == config.moods.count, state.b.count == config.moods.count {
            return LinUCB(config: config, state: state)
        }
        return LinUCB(config: config, prior: Artifacts.onboarding())
    }

    private func saveBandit() {
        guard let url = Self.stateURL, let data = try? JSONEncoder().encode(bandit.snapshot()) else { return }
        try? data.write(to: url, options: .atomic)
    }

    /// Forget everything learned and go back to the onboarding table.
    func resetLearning() {
        if let url = Self.stateURL { try? FileManager.default.removeItem(at: url) }
        bandit = LinUCB(config: Artifacts.banditConfig(), prior: Artifacts.onboarding())
    }

    private func loadTracks() {
        let exts = ["m4a", "mp3"]
        for mood in Mood.allCases {
            // Preferred layout: a folder reference keeps the "Music/<mood>/" subdirectory in the
            // bundle. m4a and mp3 together: with `??`, a non-nil but empty m4a result would hide
            // the mp3s.
            var urls = exts.flatMap {
                Bundle.main.urls(forResourcesWithExtension: $0, subdirectory: "Music/\(mood.id)") ?? []
            }
            // Fallback for synchronized resource folders (Xcode 16), where the build flattens the
            // subdirectories and every track lands at the bundle root. The files keep their
            // "<mood>__" prefix, so we recover the mood from the file name.
            if urls.isEmpty {
                urls = exts.flatMap { Bundle.main.urls(forResourcesWithExtension: $0, subdirectory: nil) ?? [] }
                    .filter { $0.lastPathComponent.hasPrefix("\(mood.id)__") }
            }
            tracks[mood] = urls
        }
    }

    /// Turn a bundled file name into a readable track title: drop the extension, strip the
    /// "<mood>__" prefix used by the flattened layout, and turn underscores into spaces.
    /// "calm__At_Rest.mp3" -> "At Rest".
    private static func displayTitle(for url: URL) -> String {
        var name = url.deletingPathExtension().lastPathComponent
        if let range = name.range(of: "__") {
            name = String(name[range.upperBound...])
        }
        return name.replacingOccurrences(of: "_", with: " ")
    }

    private func configureSession() {
        try? AVAudioSession.sharedInstance().setCategory(.playback)
        try? AVAudioSession.sharedInstance().setActive(true)
    }

    /// Called by the engine when the gate says the context changed. A context-driven switch gives
    /// NO reward (per the bandit contract) — we just re-select and play without recording a skip.
    ///
    /// Only the HMM gate may change the music (plus the very first selection): the belief moves a
    /// little every hop, and re-selecting outside the gate would bring back the spurious switches the
    /// HMM is there to remove. The gate also re-fires every k hops while the context is stable, so a
    /// gate event only changes the music when the bandit now prefers a DIFFERENT mood (the Python
    /// evaluation, ctx.fusion.metrics.music_change_hops, applies the same idea at the state level);
    /// otherwise the track keeps playing.
    func updateContext(_ belief: ContextBelief, forceSwitch: Bool) {
        lastBelief = belief
        guard currentMood == nil || forceSwitch else { return }
        let mood = bandit.selectMood(belief)
        if currentMood == nil || mood != currentMood {
            play(mood: mood)
        }
    }

    private func play(mood: Mood) {
        guard let urls = tracks[mood], !urls.isEmpty else {
            currentMood = mood
            currentTitle = "(no tracks for \(mood.id))"
            isPlaying = false
            return
        }
        currentMood = mood
        let ordered = urls.shuffled()
        let items = ordered.map { AVPlayerItem(url: $0) }
        let q = AVQueuePlayer(items: items)
        player = q
        currentTitle = ordered.first.map(Self.displayTitle) ?? "—"
        startTime = Date()
        observeEndOfTrack(items.first)
        q.play()
        isPlaying = true
        updateNowPlaying()
    }

    private var endObserver: NSObjectProtocol?
    /// When a track plays to the end, that is the main positive signal (listened-through -> reward 1).
    private func observeEndOfTrack(_ item: AVPlayerItem?) {
        if let endObserver { NotificationCenter.default.removeObserver(endObserver) }
        guard let item else { return }
        endObserver = NotificationCenter.default.addObserver(
            forName: .AVPlayerItemDidPlayToEndTime, object: item, queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                guard let self, let belief = self.lastBelief, let mood = self.currentMood else { return }
                self.bandit.apply(feedback: .listenedThrough, playedArm: mood.rawValue, belief: belief)
                self.saveBandit()
            }
        }
    }

    /// Stop playback entirely. Used when the user stops the session: the music should not keep
    /// playing once sensing is off. We only reset playback state; the learned bandit stays as is.
    func stop() {
        player?.pause()
        player = nil
        isPlaying = false
        currentMood = nil
        currentTitle = "—"
        startTime = nil
    }

    func skip() {
        guard let belief = lastBelief, let mood = currentMood, let start = startTime else { return }
        bandit.apply(feedback: .skip(withinSeconds: Date().timeIntervalSince(start)),
                     playedArm: mood.rawValue, belief: belief)
        saveBandit()
        if let b = lastBelief { play(mood: bandit.selectMood(b)) }
    }

    func like() {
        guard let belief = lastBelief, let mood = currentMood else { return }
        bandit.apply(feedback: .like, playedArm: mood.rawValue, belief: belief)
        saveBandit()
    }

    func override(to mood: Mood) {
        guard let belief = lastBelief, let played = currentMood else { return }
        bandit.apply(feedback: .manualOverride(to: mood), playedArm: played.rawValue, belief: belief)
        saveBandit()
        play(mood: mood)
    }

    private func updateNowPlaying() {
        var info: [String: Any] = [MPMediaItemPropertyTitle: currentTitle]
        if let mood = currentMood { info[MPMediaItemPropertyArtist] = "ContextTunes · \(mood.id)" }
        MPNowPlayingInfoCenter.default().nowPlayingInfo = info
    }

    private func configureRemoteCommands() {
        let c = MPRemoteCommandCenter.shared()
        c.nextTrackCommand.addTarget { [weak self] _ in Task { @MainActor in self?.skip() }; return .success }
        c.playCommand.addTarget { [weak self] _ in self?.player?.play(); return .success }
        c.pauseCommand.addTarget { [weak self] _ in self?.player?.pause(); return .success }
    }
}
