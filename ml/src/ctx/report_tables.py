r"""Generate LaTeX result tables from results/ into paper/final/tables/*.tex (`make tables`).

Keeps the report numbers in sync with the pipeline: the report \input{}s these files, so editing the
prose never desynchronises the figures. Each table degrades to a 'not available yet' stub if its
source file is missing (e.g. on-device latency before T16).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from ctx.paths import repo_root, results_dir

TABLES = repo_root() / "paper" / "final" / "tables"


def _load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _stub(title: str) -> str:
    return f"%% {title}: source not available yet (run the corresponding make target).\n" \
           f"\\textit{{({title} pending.)}}\n"


def activity_cv() -> str:
    m = _load_json(results_dir() / "activity" / "metrics.json")
    if not m:
        return _stub("activity recognition")
    cv, cu = m["cross_validation"], m["cross_user"]
    return (
        "\\begin{table}[t]\\centering\n\\caption{Activity recognition (SHL).}\\label{tab:act}\n"
        "\\begin{tabular}{lcc}\\toprule\nProtocol & Accuracy & Macro-F1 \\\\\\midrule\n"
        f"Block CV within User 1 & {cv['accuracy_mean']:.3f} & {cv['macro_f1_mean']:.3f} \\\\\n"
        f"Cross-user (Users 2, 3) & {cu['accuracy']:.3f} & {cu['macro_f1']:.3f} \\\\\n"
        "\\bottomrule\\end{tabular}\\end{table}\n"
    )


def place_cv() -> str:
    m = _load_json(results_dir() / "place" / "metrics.json")
    if not m:
        return _stub("place recognition")
    cnn, lb = m["cnn"], m["logistic_baseline"]
    return (
        "\\begin{table}[t]\\centering\n"
        "\\caption{Place recognition (self-collected, 4 classes present).}\\label{tab:place}\n"
        "\\begin{tabular}{lcc}\\toprule\nModel / protocol & Acc & Macro-F1 \\\\\\midrule\n"
        f"CNN, leave-one-recording-out & {cnn['loso']['accuracy']:.3f} & {cnn['loso']['macro_f1']:.3f} \\\\\n"
        f"CNN, cross-phone & -- & {cnn['cross_phone']['macro_f1_mean']:.3f} \\\\\n"
        f"Logistic baseline, LOSO & {lb['loso']['accuracy']:.3f} & {lb['loso']['macro_f1']:.3f} \\\\\n"
        "\\bottomrule\\end{tabular}\\end{table}\n"
    )


def quantization() -> str:
    rows = {}
    for which in ("activity", "place"):
        p = results_dir() / "quantization" / f"{which}_mac.csv"
        if p.exists():
            with p.open() as f:
                rows[which] = list(csv.DictReader(f))
    if not rows:
        return _stub("quantization")
    out = ["\\begin{table}[t]\\centering\n\\caption{Quantization before/after (Mac).}\\label{tab:quant}\n"
           "\\begin{tabular}{llccc}\\toprule\nModel & Variant & Size (KB) & Macro-F1 & vs PyTorch \\\\\\midrule\n"]
    for which, rs in rows.items():
        for i, r in enumerate(rs):
            name = which if i == 0 else ""
            out.append(f"{name} & {r['variant']} & {float(r['size_kb']):.1f} & "
                       f"{float(r['macro_f1']):.3f} & {float(r['argmax_agree_vs_pytorch']):.3f} \\\\\n")
        out.append("\\midrule\n")
    out[-1] = "\\bottomrule\\end{tabular}\\end{table}\n"
    return "".join(out)


def fusion() -> str:
    m = _load_json(results_dir() / "fusion" / "metrics.json")
    if not m:
        return _stub("fusion")
    real = m["real_place_only"]
    out = ["\\begin{table}[t]\\centering\n"
           "\\caption{Fusion vs lookup table (place-only, real OOF sequences). S0 is the proposal's "
           "lookup-table baseline.}\\label{tab:fusion}\n"
           "\\begin{tabular}{lccc}\\toprule\nSystem & Place acc. & Macro-F1 & Spurious/h \\\\\\midrule\n"]
    names = {"S0": "S0 lookup table", "S1": "S1 majority vote",
             "S2": "S2 HMM, uncalib.", "S3": "S3 HMM + gate"}
    for key, label in names.items():
        if key in real:
            r = real[key]
            out.append(f"{label} & {r['place_accuracy']:.3f} & {r['place_macro_f1']:.3f} & "
                       f"{r['spurious_switches_per_hour']:.0f} \\\\\n")
    out.append("\\bottomrule\\end{tabular}\\end{table}\n")
    return "".join(out)


def playback() -> str:
    m = _load_json(results_dir() / "playback" / "metrics.json")
    if not m:
        return _stub("playback")
    names = {"lut": "Lookup table", "egreedy": "$\\epsilon$-greedy", "linucb": "LinUCB"}
    out = ["\\begin{table}[t]\\centering\n"
           "\\caption{Playback policies on the simulated user (30 seeds, 10 days, preferences change on "
           "day 6).}\\label{tab:playback}\n"
           "\\begin{tabular}{lccc}\\toprule\n"
           "Policy & Regret & Skip, day 10 & Recovered \\\\\\midrule\n"]
    for key, label in names.items():
        if key in m:
            r = m[key]
            out.append(f"{label} & {r['final_regret_mean']:.1f} $\\pm$ {r['final_regret_std']:.1f} & "
                       f"{r['skip_rate_last_day']:.2f} & {100 * r['recover_rate']:.0f}\\% \\\\\n")
    out.append("\\bottomrule\\end{tabular}\\end{table}\n")
    return "".join(out)


UNIT_ORDER = ("cpuOnly", "cpuAndGPU", "cpuAndNeuralEngine", "all")
UNIT_SHORT = {"cpuOnly": "CPU", "cpuAndGPU": "GPU", "cpuAndNeuralEngine": "ANE", "all": "All"}


def load_ondevice_latency() -> list[dict]:
    """All T16 reports exported by the app (results/ondevice/latency_*.json), sorted by device."""
    d = results_dir() / "ondevice"
    reports = [json.loads(p.read_text()) for p in sorted(d.glob("latency_*.json"))] if d.is_dir() else []
    # Keep only the latest report per device (re-runs overwrite older ones).
    latest: dict[str, dict] = {}
    for r in reports:
        if r["device"] not in latest or r["date"] > latest[r["device"]]["date"]:
            latest[r["device"]] = r
    return [latest[k] for k in sorted(latest)]


def _device_label(report: dict) -> str:
    os_ = report.get("os", "").replace("Version ", "iOS ").split(" (")[0]
    build = "" if report.get("build") == "Release" else f", {report.get('build')}"
    return f"{report['device']} ({os_}{build})"


def quantization_ondevice() -> str:
    """Median latency (ms) per model/variant/compute unit, one block per device (T16)."""
    reports = load_ondevice_latency()
    if not reports:
        return _stub("on-device latency")
    out = ["\\begin{table*}[t]\\centering\n"
           "\\caption{On-device latency of one prediction, median (P90) in ms over 500 runs after 20 "
           "warm-up runs; model load time for the \\emph{All} configuration.}\\label{tab:latency}\n"
           "\\begin{tabular}{lll" + "c" * len(UNIT_ORDER) + "c}\\toprule\n"
           "Device & Model & Variant & " + " & ".join(UNIT_SHORT[u] for u in UNIT_ORDER)
           + " & Load (ms) \\\\\\midrule\n"]
    for ri, rep in enumerate(reports):
        by_key = {(r["model"], r["variant"], r["compute_units"]): r for r in rep["results"]}
        first_row = True
        for model in ("activity", "place"):
            for vi, variant in enumerate(("fp32", "fp16", "w8", "w8a8")):
                cells = []
                for u in UNIT_ORDER:
                    r = by_key.get((model, variant, u))
                    cells.append(f"{r['median_ms']:.3f} ({r['p90_ms']:.3f})" if r else "--")
                load = by_key.get((model, variant, "all"))
                dev = _device_label(rep) if first_row else ""
                name = model if vi == 0 else ""
                load_cell = f"{load['load_ms']:.1f}" if load else "--"
                out.append(f"{dev} & {name} & {variant} & " + " & ".join(cells)
                           + f" & {load_cell} \\\\\n")
                first_row = False
        out.append("\\midrule\n" if ri < len(reports) - 1 else "")
    out.append("\\bottomrule\\end{tabular}\\end{table*}\n")
    return "".join(out)


def quantization_markdown() -> str:
    """results/quantization/table.md: Mac size/accuracy joined with the on-device medians (T16 demo)."""
    lines = ["# Quantization before/after", "",
             "Size and macro-F1 measured on the Mac (Core ML, held-out block; in-sample for the exported "
             "model, so it measures the drift caused by quantization). Latency: median ms of one "
             "prediction with compute units `all`, per device (T16).", ""]
    reports = load_ondevice_latency()
    header = ["Model", "Variant", "Size (KB)", "Macro-F1", "Agree vs PyTorch"] + \
             [f"{_device_label(r)} median ms" for r in reports]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for which in ("activity", "place"):
        p = results_dir() / "quantization" / f"{which}_mac.csv"
        if not p.exists():
            continue
        with p.open() as f:
            for r in csv.DictReader(f):
                row = [which, r["variant"], f"{float(r['size_kb']):.1f}", f"{float(r['macro_f1']):.3f}",
                       f"{float(r['argmax_agree_vs_pytorch']):.3f}"]
                for rep in reports:
                    hit = next((x for x in rep["results"] if x["model"] == which
                                and x["variant"] == r["variant"] and x["compute_units"] == "all"), None)
                    row.append(f"{hit['median_ms']:.3f}" if hit else "--")
                lines.append("| " + " | ".join(row) + " |")
    if not reports:
        lines += ["", "_On-device latency pending (T16): run the benchmark in the app's Lab tab and copy "
                  "the JSON to results/ondevice/._"]
    return "\n".join(lines) + "\n"


FIGURES = TABLES.parent / "figures"
FIGURE_SOURCES = {"timeline.png": ("fusion", "timeline.png")}


def copy_figures() -> list[str]:
    """Copy the report figures next to report.tex so paper/final is self-contained (Overleaf)."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    copied = []
    for name, parts in FIGURE_SOURCES.items():
        src = results_dir().joinpath(*parts)
        if src.exists():
            (FIGURES / name).write_bytes(src.read_bytes())
            copied.append(name)
    return copied


def run() -> list[str]:
    TABLES.mkdir(parents=True, exist_ok=True)
    copy_figures()
    files = {
        "activity_cv.tex": activity_cv(),
        "place_cv.tex": place_cv(),
        "quantization.tex": quantization(),
        "fusion.tex": fusion(),
        "playback.tex": playback(),
        "quantization_ondevice.tex": quantization_ondevice(),
    }
    for name, content in files.items():
        (TABLES / name).write_text(content)
    md = results_dir() / "quantization" / "table.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(quantization_markdown())
    return list(files) + [str(md.relative_to(repo_root()))]


def main() -> int:
    written = run()
    print(f"Wrote {len(written)} LaTeX tables to {TABLES}:")
    for n in written:
        print(" ", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
