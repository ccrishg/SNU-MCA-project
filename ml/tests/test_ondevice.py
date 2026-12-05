"""T16/T20: on-device result ingestion (session CSV -> walk metrics; latency JSON -> tables)."""

import json

from ctx import report_tables
from ctx.ondevice import walk

HEADER = ("t_s,wall_time,s0_activity,s0_place,s3_activity,s3_place,p_top,should_switch,"
                        "mood,music_changed,truth_activity,truth_place\n")


def _row(t, s0, s3, sw=0, changed=0, truth=("", "")):
    return (f"{t:.3f},2026-12-06T00:00:00Z,{s0[0]},{s0[1]},{s3[0]},{s3[1]},0.9,{sw},calm,{changed},"
            f"{truth[0]},{truth[1]}\n")


def _write(tmp_path, rows):
    p = tmp_path / "session_test.csv"
    p.write_text(HEADER + "".join(rows))
    return p


def test_walk_metrics_on_a_toy_session(tmp_path):
    lib, caf = ("still", "library"), ("walking", "other")
    rows = []
    # 0..60 s in the library: S3 steady, S0 flickers once at 20 s (spurious, no true change nearby
    # once the window is +/-30 s and the true change happens at 62.5 s... flicker at 20 s is 42.5 s away)
    for i in range(25):
        t = i * 2.5
        s0 = caf if t == 20.0 else lib
        rows.append(_row(t, s0, lib, sw=1 if i == 2 else 0, truth=lib))
    # 62.5 s: the user leaves; S0 follows at once, S3 at 70 s (delay 7.5 s)
    for i in range(25, 50):
        t = i * 2.5
        s3 = caf if t >= 70.0 else lib
        rows.append(_row(t, caf, s3, sw=1 if t == 70.0 else 0, changed=1 if t == 70.0 else 0, truth=caf))
    res = walk.summarise(walk.load_rows(_write(tmp_path, rows)))

    assert res["n_hops"] == 50 and res["n_true_changes"] == 1
    assert res["accuracy"]["s3"]["joint"] == (25 + 22) / 50   # 62.5 and 65 and 67.5 still on library
    assert res["accuracy"]["s0"]["joint"] == 49 / 50
    assert res["detection_delay"]["S3"]["median_s"] == 7.5
    assert res["detection_delay"]["S0"]["median_s"] == 0.0
    # S0: switches at 20 (spurious: 42.5 s before the change), 22.5 (back, 40 s before: spurious),
    # 62.5 (true). S3: one music change at 70 (true).
    hours = 122.5 / 3600
    assert abs(res["spurious_switches_per_hour"]["S0"] - 2 / hours) < 1e-9
    assert res["spurious_switches_per_hour"]["S3_music"] == 0
    assert res["spurious_switches_per_hour"]["S3_state"] == 0
    assert res["gaps"]["passes"] is True


def test_walk_flags_gaps_and_ignores_unlabelled_hops(tmp_path):
    lib = ("still", "library")
    rows = [_row(0.0, lib, lib, truth=lib), _row(2.5, lib, lib), _row(12.5, lib, lib, truth=lib)]
    res = walk.summarise(walk.load_rows(_write(tmp_path, rows)))
    assert res["n_hops_labelled"] == 2
    assert res["gaps"]["n_gaps_over_5s"] == 1 and res["gaps"]["passes"] is False
    assert res["accuracy"]["s3"]["joint"] == 1.0


def _fake_report(device, date):
    results = [
        {"model": m, "variant": v, "compute_units": u, "load_ms": 12.0, "median_ms": 0.25,
         "p90_ms": 0.31, "mean_ms": 0.26, "min_ms": 0.2, "warmup": 20, "runs": 500,
         "thermal_start": "nominal", "thermal_end": "nominal"}
        for m in ("activity", "place") for v in ("fp32", "fp16", "w8", "w8a8")
        for u in ("cpuOnly", "cpuAndGPU", "cpuAndNeuralEngine", "all")
    ]
    return {"device": device, "os": "Version 27.2.1 (Build 25C1)", "build": "Release",
            "date": date, "results": results}


def test_latency_tables_from_app_json(tmp_path, monkeypatch):
    monkeypatch.setattr(report_tables, "results_dir", lambda: tmp_path)
    assert "pending" in report_tables.quantization_ondevice()

    d = tmp_path / "ondevice"
    d.mkdir()
    (d / "latency_a_old.json").write_text(json.dumps(_fake_report("iPhone18,1", "2026-12-05T10:00:00Z")))
    newer = _fake_report("iPhone18,1", "2026-12-06T10:00:00Z")
    newer["results"][0]["median_ms"] = 0.111
    (d / "latency_a_new.json").write_text(json.dumps(newer))
    (d / "latency_b.json").write_text(json.dumps(_fake_report("iPhone18,3", "2026-12-06T09:00:00Z")))

    reports = report_tables.load_ondevice_latency()
    assert [r["device"] for r in reports] == ["iPhone18,1", "iPhone18,3"]   # latest per device kept

    tex = report_tables.quantization_ondevice()
    assert "0.111 (0.310)" in tex and "iPhone18,3 (iOS 27.2.1)" in tex
    assert tex.count("fp32 &") == 4          # 2 devices x 2 models
    assert tex.count("\\\\\n") == 16         # one row per device/model/variant

    q = tmp_path / "quantization"
    q.mkdir()
    (q / "activity_mac.csv").write_text("variant,size_kb,accuracy,macro_f1,argmax_agree_vs_pytorch,path\n"
                                        "w8,41.1,0.90,0.905,0.99,x\n")
    md = report_tables.quantization_markdown()
    assert "| activity | w8 | 41.1 | 0.905 | 0.990 | 0.250 | 0.250 |" in md


def test_playback_table(tmp_path, monkeypatch):
    monkeypatch.setattr(report_tables, "results_dir", lambda: tmp_path)
    assert "pending" in report_tables.playback()
    (tmp_path / "playback").mkdir()
    r = {"final_regret_mean": 44.07, "final_regret_std": 21.8, "skip_rate_last_day": 0.194,
         "recover_rate": 1.0, "recover_days_median_if_recovered": 0.0}
    (tmp_path / "playback" / "metrics.json").write_text(json.dumps({"linucb": r}))
    tex = report_tables.playback()
    assert "LinUCB (ours) & 44.1 $\\pm$ 21.8 & 0.19 & 100\\% \\\\" in tex
