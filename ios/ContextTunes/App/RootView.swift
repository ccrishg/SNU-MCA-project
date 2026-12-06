// Minimal functional UI (polished later in T18). Three tabs: Now, Sensors, Lab.
// All observed state lives on AppModel (mirrored from the engine/player) so SwiftUI redraws.

import SwiftUI
import ContextCore

struct RootView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        TabView {
            NowView().tabItem { Label("Now", systemImage: "music.note") }
            SensorsView().tabItem { Label("Sensors", systemImage: "waveform.path.ecg") }
            LabView().tabItem { Label("Lab", systemImage: "gauge.with.dots.needle.33percent") }
        }
    }
}

struct NowView: View {
    @EnvironmentObject var model: AppModel
    var body: some View {
        NavigationStack {
            VStack(spacing: 20) {
                if let err = model.initError {
                    ContentUnavailableView("Models not loaded", systemImage: "exclamationmark.triangle",
                                           description: Text(err))
                }
                Text(model.moodName)
                    .font(.system(size: 44, weight: .bold))
                Text(model.trackTitle).foregroundStyle(.secondary)
                if let state = model.mostLikely {
                    Text("\(state.activity.id) · \(state.place.id)").font(.headline)
                }
                HStack(spacing: 16) {
                    Button { model.skip() } label: { Label("Skip", systemImage: "forward.fill") }
                    Button { model.like() } label: {
                        Label("Like", systemImage: model.isLiked ? "heart.fill" : "heart")
                    }
                    .tint(model.isLiked ? .pink : nil)
                }.buttonStyle(.bordered)
                // Manual mood selection: overrides the context-chosen mood and teaches the bandit
                // (reward 0 to the old mood, 1 to the chosen one). The context gate still changes the
                // mood on its own when it is not overridden.
                Menu {
                    ForEach(Mood.allCases, id: \.self) { m in
                        Button {
                            model.override(to: m)
                        } label: {
                            if model.moodName == m.id.capitalized {
                                Label(m.id.capitalized, systemImage: "checkmark")
                            } else {
                                Text(m.id.capitalized)
                            }
                        }
                    }
                } label: {
                    Label("Change mood", systemImage: "slider.horizontal.3")
                }
                .buttonStyle(.bordered)
                .disabled(!model.running)
                Button(model.running ? "Stop" : "Start") {
                    model.running ? model.stop() : model.start()
                }.buttonStyle(.borderedProminent)
            }
            .padding()
            .navigationTitle("ContextTunes")
        }
    }
}

struct SensorsView: View {
    @EnvironmentObject var model: AppModel
    var body: some View {
        NavigationStack {
            List {
                if let b = model.belief {
                    Section("Activity") {
                        ForEach(Array(Activity.allCases.enumerated()), id: \.offset) { i, a in
                            HStack { Text(a.id); Spacer(); Text(String(format: "%.2f", b.activityMarginal[i])) }
                        }
                    }
                    Section("Place") {
                        ForEach(Array(Place.allCases.enumerated()), id: \.offset) { i, p in
                            HStack { Text(p.id); Spacer(); Text(String(format: "%.2f", b.placeMarginal[i])) }
                        }
                    }
                } else {
                    ContentUnavailableView("No readings yet", systemImage: "waveform",
                                           description: Text("Tap Start on the Now tab."))
                }
                if model.magneticAccuracyLow {
                    Label("Low magnetic accuracy — move the phone in a figure-8", systemImage: "info.circle")
                        .foregroundStyle(.orange)
                }
            }.navigationTitle("Sensors")
        }
    }
}

struct LabView: View {
    @EnvironmentObject var model: AppModel
    var body: some View {
        NavigationStack {
            List {
                Section {
                    LabeledContent("Should switch", value: model.shouldSwitch ? "yes" : "no")
                    if let s0 = model.baselineState {
                        LabeledContent("Baseline (lookup)", value: "\(s0.activity.id)·\(s0.place.id)")
                    }
                    if let s3 = model.mostLikely {
                        LabeledContent("Fusion (HMM)", value: "\(s3.activity.id)·\(s3.place.id)")
                    }
                } header: {
                    Text("Context fusion")
                } footer: {
                    Text("Baseline is the simple per-window lookup; Fusion is the calibrated HMM that smooths it over time. Both are logged so we can compare them (S0 vs S3 in the paper).")
                }
                Section("Override mood") {
                    ForEach(Array(Mood.allCases.enumerated()), id: \.offset) { _, m in
                        Button(m.id.capitalized) { model.override(to: m) }
                    }
                }
                Section {
                    Button("Reset learning", role: .destructive) { model.resetLearning() }
                } footer: {
                    Text("Forget what the app learned from skips, likes and overrides, and go back to the onboarding table.")
                }
                Section {
                    Picker("Activity", selection: $model.truthActivity) {
                        Text("—").tag(Activity?.none)
                        ForEach(Activity.allCases, id: \.self) { a in Text(a.id).tag(Activity?.some(a)) }
                    }
                    Picker("Place", selection: $model.truthPlace) {
                        Text("—").tag(Place?.none)
                        ForEach(Place.allCases, id: \.self) { p in Text(p.id).tag(Place?.some(p)) }
                    }
                    if let url = model.sessionFileURL {
                        ShareLink(item: url) { Label("Share session log (CSV)", systemImage: "square.and.arrow.up") }
                    }
                } header: {
                    Text("Ground truth (walk)")
                } footer: {
                    Text("Set what you are really doing and where, every time it changes. Every 2.5 s hop is logged with the baseline (S0), the fusion (S3) and this ground truth.")
                }
                BenchmarkSection()
                HowItWorksSection()
            }.navigationTitle("Lab")
        }
    }
}

/// Plain-language explanation of the on-device learning and the playback controls, for the demo.
struct HowItWorksSection: View {
    var body: some View {
        Section {
            VStack(alignment: .leading, spacing: 10) {
                Text("The app learns which of the five moods you prefer in each context (your activity and place). It starts from an onboarding table and adapts on the phone with a LinUCB contextual bandit — no data leaves the device.")
                    .fixedSize(horizontal: false, vertical: true)
                Divider()
                label("Skip", "Plays the next song of the same mood. A skip in the first 30 s tells the app you did not like that mood here; after 30 s it counts as a listen.")
                label("Like", "Marks the current song and rewards the current mood, so that mood is preferred more in this context. The preference is per mood, not per song.")
                label("Change mood", "Manually picks a mood: the app lowers the mood that was playing and raises the one you chose. Otherwise the mood changes on its own when your context changes.")
                label("Listen to the end", "Counts as a positive signal for the current mood, like a like.")
                label("Reset learning", "Forgets everything learned from skips, likes and overrides, and returns to the onboarding table.")
            }
            .font(.footnote)
            .padding(.vertical, 4)
        } header: {
            Text("How learning works")
        }
    }

    private func label(_ title: String, _ body: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.footnote.weight(.semibold))
            Text(body)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
