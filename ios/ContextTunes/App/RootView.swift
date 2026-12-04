// Minimal functional UI (polished later in T18). Three tabs: Now, Sensors, Lab.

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
                Text(model.player.currentMood?.id.capitalized ?? "—")
                    .font(.system(size: 44, weight: .bold))
                Text(model.player.currentTitle).foregroundStyle(.secondary)
                if let state = model.engine?.latest?.mostLikely {
                    Text("\(state.activity.id) · \(state.place.id)").font(.headline)
                }
                HStack(spacing: 16) {
                    Button { model.player.skip() } label: { Label("Skip", systemImage: "forward.fill") }
                    Button { model.player.like() } label: { Label("Like", systemImage: "heart.fill") }
                }.buttonStyle(.bordered)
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
                if let b = model.engine?.belief {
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
                if model.engine?.magneticAccuracyLow == true {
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
                Section("Fusion") {
                    LabeledContent("Should switch", value: (model.engine?.latest?.shouldSwitch ?? false) ? "yes" : "no")
                    if let s0 = model.engine?.latest?.baselineState {
                        LabeledContent("S0 (lookup)", value: "\(s0.activity.id)·\(s0.place.id)")
                    }
                    if let s3 = model.engine?.latest?.mostLikely {
                        LabeledContent("S3 (HMM)", value: "\(s3.activity.id)·\(s3.place.id)")
                    }
                }
                Section("Override mood") {
                    ForEach(Array(Mood.allCases.enumerated()), id: \.offset) { _, m in
                        Button(m.id.capitalized) { model.player.override(to: m) }
                    }
                }
            }.navigationTitle("Lab")
        }
    }
}
