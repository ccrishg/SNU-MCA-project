// T14/T20: per-hop CSV log of the live context decisions, for the acceptance walk.
//
// One row per ContextEvent (every 2.5 s): the S0 lookup-table decision and the S3 HMM decision side
// by side, the gate output, the mood playing, whether the music changed on that hop, and the ground
// truth the user marks in the Lab tab during the walk. `ml` turns the CSV into the live metrics
// (accuracy S0 vs S3, spurious switches per hour, detection delay, gaps with the screen locked):
//   uv run python -m ctx.ondevice.walk results/ondevice/session_<...>.csv
//
// The file lives in Documents/ and is shared from the Lab tab.

import Foundation
import ContextCore

final class SessionLogger {
    private(set) var fileURL: URL?
    private var handle: FileHandle?
    private let iso = ISO8601DateFormatter()

    static let header = "t_s,wall_time,s0_activity,s0_place,s3_activity,s3_place,p_top,should_switch,"
        + "mood,music_changed,truth_activity,truth_place\n"

    func start() {
        stop()
        do {
            let dir = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask,
                                                  appropriateFor: nil, create: true)
            let stamp = iso.string(from: Date()).replacingOccurrences(of: ":", with: "-")
            let url = dir.appendingPathComponent("session_\(LatencyBenchmark.machine())_\(stamp).csv")
            try Data(Self.header.utf8).write(to: url)
            handle = try FileHandle(forWritingTo: url)
            handle?.seekToEndOfFile()
            fileURL = url
        } catch {
            handle = nil
        }
    }

    func log(event: ContextEvent, mood: Mood?, musicChanged: Bool,
             truthActivity: Activity?, truthPlace: Place?) {
        guard let handle else { return }
        let s0 = event.baselineState
        let s3 = event.mostLikely
        let pTop = event.belief.joint.max() ?? 0
        let fields: [String] = [
            String(format: "%.3f", event.timestamp),
            iso.string(from: Date()),
            s0.activity.id, s0.place.id,
            s3.activity.id, s3.place.id,
            String(format: "%.4f", pTop),
            event.shouldSwitch ? "1" : "0",
            mood?.id ?? "",
            musicChanged ? "1" : "0",
            truthActivity?.id ?? "",
            truthPlace?.id ?? "",
        ]
        handle.write(Data((fields.joined(separator: ",") + "\n").utf8))
    }

    func stop() {
        try? handle?.close()
        handle = nil
    }
}
