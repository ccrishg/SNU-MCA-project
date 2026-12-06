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
    /// Whether the user has liked the track currently playing. Resets on every track change so the
    /// heart in the UI reflects only the current song.
    @Published private(set) var isLiked = false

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
        // credits.csv is the source of truth for which track belongs to which mood. Using it (instead
        // of a "<mood>__" filename prefix) means ANY file name works — including the user-added tracks
        // that have no prefix — and it is robust to Xcode 16 flattening the Resources folder in the
        // bundle (every mp3 lands at the root, so we locate each one by its base file name).
        for mood in Mood.allCases { tracks[mood] = [] }
        for entry in Self.creditsEntries() {
            guard let mood = Mood.allCases.first(where: { $0.id == entry.mood }) else { continue }
            if let url = Self.bundleURL(forTrackPath: entry.file) {
                tracks[mood, default: []].append(url)
            }
        }
        // Fallback: if credits.csv could not be read (or is empty), load every bundled audio file and
        // bin it by the legacy "<mood>__" filename prefix, so the app still plays something.
        if tracks.values.allSatisfy(\.isEmpty) {
            let exts = ["m4a", "mp3"]
            for mood in Mood.allCases {
                var urls = exts.flatMap {
                    Bundle.main.urls(forResourcesWithExtension: $0, subdirectory: "Music/\(mood.id)") ?? []
                }
                if urls.isEmpty {
                    urls = exts.flatMap { Bundle.main.urls(forResourcesWithExtension: $0, subdirectory: nil) ?? [] }
                        .filter { $0.lastPathComponent.hasPrefix("\(mood.id)__") }
                }
                tracks[mood] = urls
            }
        }
    }

    /// One row of credits.csv: the bundled file path (e.g. "commute/Hype Boy.mp3") and its mood.
    private struct CreditEntry { let file: String; let mood: String }

    /// Parse credits.csv from the bundle. Columns: file,mood,title,artist,source_url,license.
    /// Only `file` and `mood` are needed here; the rest is attribution metadata.
    private static func creditsEntries() -> [CreditEntry] {
        let url = Bundle.main.url(forResource: "credits", withExtension: "csv", subdirectory: "Music")
            ?? Bundle.main.url(forResource: "credits", withExtension: "csv")
        guard let url, let text = try? String(contentsOf: url, encoding: .utf8) else { return [] }
        var out: [CreditEntry] = []
        for (i, rawLine) in text.split(whereSeparator: \.isNewline).enumerated() {
            if i == 0 { continue } // header
            let cols = Self.parseCSVLine(String(rawLine))
            guard cols.count >= 2 else { continue }
            let file = cols[0].trimmingCharacters(in: .whitespaces)
            let mood = cols[1].trimmingCharacters(in: .whitespaces)
            if !file.isEmpty && !mood.isEmpty { out.append(CreditEntry(file: file, mood: mood)) }
        }
        return out
    }

    /// Minimal CSV splitter that respects double-quoted fields (so a comma inside quotes is kept).
    private static func parseCSVLine(_ line: String) -> [String] {
        var fields: [String] = []
        var current = ""
        var inQuotes = false
        for ch in line {
            if ch == "\"" { inQuotes.toggle() }
            else if ch == "," && !inQuotes { fields.append(current); current = "" }
            else { current.append(ch) }
        }
        fields.append(current)
        return fields
    }

    /// Find a bundled track by the path in credits.csv. Tries the subdirectory layout first
    /// ("Music/<mood>/<name>"), then the flattened bundle (just "<name>"), for both common extensions.
    private static func bundleURL(forTrackPath path: String) -> URL? {
        let name = (path as NSString).lastPathComponent
        let base = (name as NSString).deletingPathExtension
        let subdir = (path as NSString).deletingLastPathComponent  // e.g. "commute"
        let ext = (name as NSString).pathExtension.isEmpty ? "mp3" : (name as NSString).pathExtension
        let candidates: [(String, String?)] = [
            (base, "Music/\(subdir)"),   // Music/commute/Hype Boy
            (base, "Music"),             // Music/Hype Boy (credits path had no subdir)
            (base, nil),                 // flattened bundle root
        ]
        for (res, dir) in candidates {
            if let url = Bundle.main.url(forResource: res, withExtension: ext, subdirectory: dir) {
                return url
            }
        }
        // Last resort: scan all bundled audio and match by base file name (handles odd layouts).
        for e in ["mp3", "m4a"] {
            if let hit = (Bundle.main.urls(forResourcesWithExtension: e, subdirectory: nil) ?? [])
                .first(where: { ($0.deletingPathExtension().lastPathComponent) == base }) {
                return hit
            }
        }
        return nil
    }

    /// Turn a bundled file name into a readable track title: drop the extension, strip the
    /// "<mood>__" prefix used by the flattened layout, and turn underscores into spaces.
    /// "calm__At_Rest.mp3" -> "At Rest".
    private static func displayTitle(for url: URL) -> String {
        var name = url.deletingPathExtension().lastPathComponent
        if let range = name.range(of: "__") {
            name = String(name[range.upperBound...])
        }
        name = name.replacingOccurrences(of: "_", with: " ")
        // Strip download-tool tags like "(SPOTISAVER)" and collapse the leftover spaces.
        name = name.replacingOccurrences(of: #"\s*\(SPOTISAVER\)"#, with: "",
                                         options: [.regularExpression, .caseInsensitive])
        return name.trimmingCharacters(in: .whitespaces)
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
        q.play()
        isPlaying = true
        beginTrack(items.first)
    }

    /// Set up the per-track state for whatever item is now current: title, like reset, listen timer,
    /// the end-of-track observer and the lock-screen info. Called both on a mood change (`play`) and
    /// on a skip that advances within the same mood.
    private func beginTrack(_ item: AVPlayerItem?) {
        let url = (item?.asset as? AVURLAsset)?.url
        currentTitle = url.map(Self.displayTitle) ?? "—"
        isLiked = false
        startTime = Date()
        observeEndOfTrack(item)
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
        isLiked = false
        startTime = nil
    }

    /// Skip advances to the NEXT track within the SAME mood; it never changes the mood. The mood
    /// only changes through the context gate (`updateContext`) or a manual override. The skip still
    /// feeds the bandit as a reward for the current mood (skip <30 s -> 0), per the paper.
    func skip() {
        guard let belief = lastBelief, let mood = currentMood, let start = startTime else { return }
        bandit.apply(feedback: .skip(withinSeconds: Date().timeIntervalSince(start)),
                     playedArm: mood.rawValue, belief: belief)
        saveBandit()
        guard let q = player else { return }
        q.advanceToNextItem()
        // End of the shuffled queue: re-shuffle the same mood and keep going, so Skip never changes
        // the mood and never runs out.
        if q.currentItem == nil {
            play(mood: mood)
        } else {
            beginTrack(q.currentItem)
        }
    }

    /// Like gives reward 1 to the CURRENT mood (fiel al paper: the preference is over the mood, not
    /// the individual track). The heart stays filled for the current track as visible confirmation.
    func like() {
        guard let belief = lastBelief, let mood = currentMood else { return }
        bandit.apply(feedback: .like, playedArm: mood.rawValue, belief: belief)
        saveBandit()
        isLiked = true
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
