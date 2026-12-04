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

    /// Called by the engine when the gate says the context changed.
    func updateContext(_ belief: ContextBelief, forceSwitch: Bool) {
        lastBelief = belief
        let mood = bandit.selectMood(belief)
        if forceSwitch || currentMood == nil || mood != currentMood {
            play(mood: mood)
        }
    }

    private func play(mood: Mood) {
        guard let urls = tracks[mood], !urls.isEmpty else {
            currentMood = mood
            currentTitle = "(no tracks for \(mood.id))"
            return
        }
        // If the previous track was skipped early, record a skip reward first.
        recordSkipIfEarly()
        currentMood = mood
        let items = urls.shuffled().map { AVPlayerItem(url: $0) }
        let q = AVQueuePlayer(items: items)
        player = q
        currentTitle = urls.first?.deletingPathExtension().lastPathComponent ?? "—"
        startTime = Date()
        q.play()
        isPlaying = true
        updateNowPlaying()
    }

    private func recordSkipIfEarly() {
        guard let belief = lastBelief, let mood = currentMood, let start = startTime else { return }
        let elapsed = Date().timeIntervalSince(start)
        bandit.apply(feedback: .skip(withinSeconds: elapsed), playedArm: mood.rawValue, belief: belief)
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
