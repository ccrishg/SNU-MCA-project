// Plays bundled Creative-Commons tracks for the mood chosen by the LinUCB bandit. Uses AVFoundation
// with the .playback category so audio continues with the screen locked (needs the Audio background
// mode). Skips / listen-through / likes feed the bandit as rewards.

import AVFoundation
import Foundation
import ContextCore
import MediaPlayer

@MainActor
final class MoodPlayer: ObservableObject {
    @Published private(set) var currentMood: Mood?
    @Published private(set) var currentTitle: String = "—"
    @Published private(set) var isPlaying = false

    private var player: AVQueuePlayer?
    private let bandit: LinUCB
    private var lastBelief: ContextBelief?
    private var startTime: Date?
    private var tracks: [Mood: [URL]] = [:]

    init() {
        bandit = LinUCB(config: Artifacts.banditConfig(), prior: Artifacts.onboarding())
        loadTracks()
        configureSession()
        configureRemoteCommands()
    }

    private func loadTracks() {
        for mood in Mood.allCases {
            let urls = Bundle.main.urls(forResourcesWithExtension: "m4a", subdirectory: "Music/\(mood.id)")
                ?? Bundle.main.urls(forResourcesWithExtension: "mp3", subdirectory: "Music/\(mood.id)")
                ?? []
            tracks[mood] = urls
        }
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
        currentTitle = ordered.first?.deletingPathExtension().lastPathComponent ?? "—"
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
            }
        }
    }

    func skip() {
        guard let belief = lastBelief, let mood = currentMood, let start = startTime else { return }
        bandit.apply(feedback: .skip(withinSeconds: Date().timeIntervalSince(start)),
                     playedArm: mood.rawValue, belief: belief)
        if let b = lastBelief { play(mood: bandit.selectMood(b)) }
    }

    func like() {
        guard let belief = lastBelief, let mood = currentMood else { return }
        bandit.apply(feedback: .like, playedArm: mood.rawValue, belief: belief)
    }

    func override(to mood: Mood) {
        guard let belief = lastBelief, let played = currentMood else { return }
        bandit.apply(feedback: .manualOverride(to: mood), playedArm: played.rawValue, belief: belief)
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
