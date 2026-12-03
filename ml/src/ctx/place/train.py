"""T9 (Cristina): train and evaluate the place 1D-CNN on the SNU magnetic fingerprint.

Pipeline (kept short on purpose: course demo, a small net and few epochs):

1. Load the place windows (ctx.snu.ingest) from data/interim/snu/windows_place.npz:
   X [n,3,100] (B_v, B_h, |B|), place (strings), group (recording_id), phone (A/B), visit_id.
2. Leave-one-recording-out GroupKFold using `group`: each held-out recording is one visit. We
   assert no recording appears in both the train and the test side of a fold (no group leakage).
   Out-of-fold predictions are pooled for the overall confusion matrix and for T10.
3. Cross-phone split: train on phone A, test on phone B, and vice versa. With only 2 recordings
   per place (4 for lecture, two of which are the walking sub-visits), LOSO and the cross-phone
   split answer different questions, so both are reported.
4. A logistic-regression baseline on per-window mean+std of the 3 channels (sklearn), on the same
   folds, so the CNN is measured against a cheap baseline.
5. A single temperature fit on one held-out fold's logits (NLL minimisation).
6. Save:
   - results/place/oof_predictions.parquet (window_index, group, phone, true_place and the 5
     softmax probs prob_<class>) -- consumed by T10 (fusion);
   - results/place/metrics.json and results/place/confusion_matrix.png;
   - the final model (trained on all recordings) + temperature to data/interim/place/ (gitignored),
     so ctx.place.export can reload it without retraining;
   - a golden fixture ios/.../Fixtures/place_logits_smoke.json (a few windows -> logits), NEW file.

Metrics are reported over the 4 classes present in the data (library, lecture, cafeteria,
parking). `other` has no data, so it is excluded from macro-F1 and accuracy counts but kept as a
(dead) 5th output to honour the section-8 contract and the joint-state index used by the HMM.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ctx.place.model import N_CHANNELS, N_CLASSES, PlaceCNN, example_input
from ctx.labels import PLACES
from ctx.paths import interim_dir, repo_root, results_dir

FIXTURES = repo_root() / "ios" / "ContextCore" / "Tests" / "ContextCoreTests" / "Fixtures"
WEIGHTS_DIR = interim_dir() / "place"
# Classes actually present in the 2026-12-03 recordings (no `other`). Metrics use these indices.
PRESENT_PLACES = ["library", "lecture", "cafeteria", "parking"]
PRESENT_IDX = [PLACES.index(p) for p in PRESENT_PLACES]


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_windows() -> dict:
    path = interim_dir() / "snu" / "windows_place.npz"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}; run `make ingest` first (SNU ingest, T8).")
    with np.load(path, allow_pickle=True) as d:
        data = {k: d[k] for k in d.files}
    data["y"] = np.array([PLACES.index(str(p)) for p in data["place"]], dtype=np.int64)
    return data


def class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=N_CLASSES).astype(np.float64)
    inv = np.where(counts > 0, counts.sum() / (np.count_nonzero(counts) * np.maximum(counts, 1)), 0.0)
    return torch.tensor(inv, dtype=torch.float32)


def _standardization(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std over [N, 3, 100] -> [3], from the training fold only."""
    return X.mean(axis=(0, 2)), X.std(axis=(0, 2))


def train_model(Xtr: np.ndarray, ytr: np.ndarray, *, epochs: int, batch: int, lr: float,
                dev: torch.device, seed: int = 0) -> PlaceCNN:
    torch.manual_seed(seed)
    mean, std = _standardization(Xtr)
    model = PlaceCNN(mean, std).to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(ytr).to(dev))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xt = torch.from_numpy(Xtr.astype(np.float32))
    yt = torch.from_numpy(ytr.astype(np.int64))
    n = len(xt)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx].to(dev)), yt[idx].to(dev))
            loss.backward()
            opt.step()
    return model


def _cpu_state(model: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, dev: torch.device, batch: int = 512) -> np.ndarray:
    model.eval()
    out = []
    xt = torch.from_numpy(X.astype(np.float32))
    for i in range(0, len(xt), batch):
        out.append(model(xt[i:i + batch].to(dev)).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, N_CLASSES), np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def macro_f1_present(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-F1 over the classes present in the data only (ignores `other`)."""
    f1s = []
    for c in PRESENT_IDX:
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        if tp == 0 and (fp or fn):
            f1s.append(0.0)
        elif tp == 0:
            continue
        else:
            prec = tp / (tp + fp)
            rec = tp / (tp + fn)
            f1s.append(2 * prec * rec / (prec + rec))
    return float(np.mean(f1s)) if f1s else 0.0


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_pred == y_true).mean()) if len(y_true) else 0.0


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def group_kfold(groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Leave-one-group-out: one fold per unique group (recording). Returns (train_idx, test_idx)."""
    uniq = sorted(set(groups.tolist()))
    folds = []
    for g in uniq:
        test = np.flatnonzero(groups == g)
        train = np.flatnonzero(groups != g)
        folds.append((train, test))
    return folds


def assert_no_group_leakage(folds: list[tuple[np.ndarray, np.ndarray]], groups: np.ndarray) -> None:
    for train, test in folds:
        gtr = set(groups[train].tolist())
        gte = set(groups[test].tolist())
        assert not (gtr & gte), f"group leakage: {gtr & gte} in both train and test"


def fit_temperature(logits: np.ndarray, y: np.ndarray, iters: int = 200) -> float:
    log_t = torch.zeros(1, requires_grad=True)
    lg = torch.from_numpy(logits.astype(np.float32))
    yt = torch.from_numpy(y.astype(np.int64))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=iters)
    loss_fn = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = loss_fn(lg / torch.exp(log_t), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).item())


# ---- logistic-regression baseline (per-window mean+std of the 3 channels) ----

def meanstd_features(X: np.ndarray) -> np.ndarray:
    """[n,3,100] -> [n,6]: per-channel mean then per-channel std."""
    return np.concatenate([X.mean(axis=2), X.std(axis=2)], axis=1).astype(np.float64)


def logreg_cv(X: np.ndarray, y: np.ndarray,
              folds: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    feats = meanstd_features(X)
    oof_pred = np.full(len(y), -1, dtype=np.int64)
    for train, test in folds:
        scaler = StandardScaler().fit(feats[train])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(scaler.transform(feats[train]), y[train])
        oof_pred[test] = clf.predict(scaler.transform(feats[test]))
    return {"accuracy": accuracy(y, oof_pred), "macro_f1": macro_f1_present(y, oof_pred),
            "confusion_matrix": confusion_matrix(y, oof_pred).tolist()}


def logreg_cross_phone(X: np.ndarray, y: np.ndarray, phone: np.ndarray) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    feats = meanstd_features(X)
    out = {}
    for tr, te in (("A", "B"), ("B", "A")):
        tri = np.flatnonzero(phone == tr)
        tei = np.flatnonzero(phone == te)
        scaler = StandardScaler().fit(feats[tri])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(scaler.transform(feats[tri]), y[tri])
        pred = clf.predict(scaler.transform(feats[tei]))
        out[f"train_{tr}_test_{te}"] = {"accuracy": accuracy(y[tei], pred),
                                        "macro_f1": macro_f1_present(y[tei], pred)}
    out["macro_f1_mean"] = float(np.mean([v["macro_f1"] for v in out.values()
                                          if isinstance(v, dict)]))
    return out


# ---- CNN evaluation ----

def loso_cnn(X: np.ndarray, y: np.ndarray, groups: np.ndarray, *, epochs: int, batch: int,
             lr: float, dev: torch.device) -> tuple[np.ndarray, dict]:
    """Leave-one-recording-out. Returns pooled OOF logits [n,5] and a metrics dict."""
    folds = group_kfold(groups)
    assert_no_group_leakage(folds, groups)
    oof_logits = np.zeros((len(y), N_CLASSES), dtype=np.float64)
    per_fold = []
    for fi, (train, test) in enumerate(folds):
        model = train_model(X[train], y[train], epochs=epochs, batch=batch, lr=lr, dev=dev, seed=fi)
        logits = predict_logits(model, X[test], dev)
        oof_logits[test] = logits
        pred = logits.argmax(1)
        g = str(groups[test][0])
        per_fold.append({"held_out": g, "n": int(len(test)),
                         "accuracy": accuracy(y[test], pred),
                         "macro_f1": macro_f1_present(y[test], pred)})
    oof_pred = oof_logits.argmax(1)
    metrics = {
        "n_folds": len(folds),
        "accuracy": accuracy(y, oof_pred),
        "macro_f1": macro_f1_present(y, oof_pred),
        "confusion_matrix": confusion_matrix(y, oof_pred).tolist(),
        "per_fold": per_fold,
    }
    return oof_logits, metrics


def cross_phone_cnn(X: np.ndarray, y: np.ndarray, phone: np.ndarray, *, epochs: int, batch: int,
                    lr: float, dev: torch.device) -> dict:
    out = {}
    for tr, te in (("A", "B"), ("B", "A")):
        tri = np.flatnonzero(phone == tr)
        tei = np.flatnonzero(phone == te)
        model = train_model(X[tri], y[tri], epochs=epochs, batch=batch, lr=lr, dev=dev, seed=0)
        pred = predict_logits(model, X[tei], dev).argmax(1)
        out[f"train_{tr}_test_{te}"] = {
            "n": int(len(tei)), "accuracy": accuracy(y[tei], pred),
            "macro_f1": macro_f1_present(y[tei], pred),
            "confusion_matrix": confusion_matrix(y[tei], pred).tolist()}
    out["macro_f1_mean"] = float(np.mean([out[k]["macro_f1"]
                                          for k in ("train_A_test_B", "train_B_test_A")]))
    return out


def save_confusion_png(cm: np.ndarray, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row = cm.sum(axis=1, keepdims=True)
    norm = cm / np.maximum(row, 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(N_CLASSES), PLACES, rotation=45, ha="right")
    ax.set_yticks(range(N_CLASSES), PLACES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, f"{norm[i, j]:.2f}\n{cm[i, j]}", ha="center", va="center",
                    fontsize=7, color="black" if norm[i, j] < 0.6 else "white")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_oof_parquet(path: Path, oof_logits: np.ndarray, temperature: float, data: dict) -> None:
    import pandas as pd

    probs = softmax(oof_logits / temperature)
    cols = {
        "window_index": np.arange(len(oof_logits), dtype=np.int64),
        "group": data["group"].astype(str),
        "phone": data["phone"].astype(str),
        "true_place": data["place"].astype(str),
    }
    for ci, name in enumerate(PLACES):
        cols[f"prob_{name}"] = probs[:, ci]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cols).to_parquet(path, index=False)


def _round(x) -> list:
    return np.asarray(x, dtype=np.float64).round(6).tolist()


def export_logits_fixtures(model: PlaceCNN, X: np.ndarray, y: np.ndarray, temperature: float,
                           dev: torch.device, n: int = 16) -> str:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    idx = np.linspace(0, len(X) - 1, min(n, len(X)), dtype=int)
    logits = predict_logits(model, X[idx], dev)
    payload = {
        "classes": PLACES,
        "temperature": temperature,
        "features": [_round(X[i]) for i in idx],   # [n, 3, 100]
        "logits": [_round(row) for row in logits],  # [n, 5]
        "labels": [int(v) for v in y[idx]],
    }
    name = "place_logits_smoke.json"
    (FIXTURES / name).write_text(json.dumps(payload, indent=0))
    return name


def run(args) -> dict:
    t_start = time.time()
    dev = device()
    print(f"device: {dev}")

    data = load_windows()
    X, y = data["X"].astype(np.float32), data["y"]
    groups, phone = data["group"], data["phone"]
    present = {PLACES[i]: int((y == i).sum()) for i in PRESENT_IDX}
    print(f"{len(X)} place windows over {len(set(groups.tolist()))} recordings; "
          f"class counts (present) = {present}")

    folds = group_kfold(groups)
    assert_no_group_leakage(folds, groups)

    print("\nLeave-one-recording-out (CNN):")
    oof_logits, loso = loso_cnn(X, y, groups, epochs=args.epochs, batch=args.batch, lr=args.lr, dev=dev)
    for pf in loso["per_fold"]:
        print(f"  held-out {pf['held_out']:<26} n={pf['n']:>4}  "
              f"acc={pf['accuracy']:.3f}  macroF1={pf['macro_f1']:.3f}")
    print(f"  LOSO pooled: acc={loso['accuracy']:.3f}  macroF1={loso['macro_f1']:.3f}")

    print("\nCross-phone (CNN):")
    cross = cross_phone_cnn(X, y, phone, epochs=args.epochs, batch=args.batch, lr=args.lr, dev=dev)
    for k in ("train_A_test_B", "train_B_test_A"):
        print(f"  {k}: acc={cross[k]['accuracy']:.3f}  macroF1={cross[k]['macro_f1']:.3f}")
    print(f"  cross-phone mean macroF1={cross['macro_f1_mean']:.3f}")

    print("\nLogistic-regression baseline (mean+std of the 3 channels):")
    lr_loso = logreg_cv(X, y, folds)
    lr_cross = logreg_cross_phone(X, y, phone)
    print(f"  LOSO:        acc={lr_loso['accuracy']:.3f}  macroF1={lr_loso['macro_f1']:.3f}")
    print(f"  cross-phone: macroF1={lr_cross['macro_f1_mean']:.3f}")

    # Temperature fit on the pooled out-of-fold logits. Every window here was predicted by a
    # model that did not see its recording, and the pool spans all 4 present classes, so NLL
    # calibration is meaningful. (Fitting on a single held-out recording is degenerate: one
    # recording is a single class, so NLL collapses to sharpening toward that class.)
    temperature = fit_temperature(oof_logits, y)
    print(f"\nFitted temperature on pooled out-of-fold logits: T = {temperature:.3f}")

    # Final model trained on all recordings for export (T9 Core ML) and fixtures.
    print("\nTraining final model on all recordings ...")
    final = train_model(X, y, epochs=args.epochs, batch=args.batch, lr=args.lr, dev=dev, seed=7)

    out_dir = results_dir() / "place"
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = np.array(loso["confusion_matrix"])
    save_confusion_png(cm, out_dir / "confusion_matrix.png",
                       f"Place LOSO (macro-F1 {loso['macro_f1']:.2f})")
    write_oof_parquet(out_dir / "oof_predictions.parquet", oof_logits, temperature, data)

    metrics = {
        "classes": PLACES,
        "present_classes": PRESENT_PLACES,
        "note": ("Only 4 of 5 place classes have data (no `other`); metrics are over the present "
                 "classes. The 5th output is kept for the section-8 contract and is a dead logit. "
                 "Each held-out recording is a single place, so per-fold macro-F1 (over 4 classes "
                 "with 1 present) is not meaningful on its own; the pooled out-of-fold "
                 "accuracy/macro-F1 is the headline LOSO number. Per-fold accuracy shows which "
                 "recordings are hard (parking_hand_B and the short lecture-walking visits)."),
        "n_windows": int(len(X)),
        "class_counts_present": present,
        "cnn": {"loso": loso, "cross_phone": cross},
        "logistic_baseline": {"loso": lr_loso, "cross_phone": lr_cross},
        "temperature": temperature,
        "config": {"epochs": args.epochs, "batch": args.batch, "lr": args.lr, "device": str(dev)},
        "wall_seconds": round(time.time() - t_start, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    mean, std = _standardization(X)
    torch.save({"state_dict": _cpu_state(final), "mean": mean, "std": std,
                "temperature": temperature, "classes": PLACES},
               WEIGHTS_DIR / "place_model.pt")

    fixture = export_logits_fixtures(final, X, y, temperature, dev)
    print(f"\nWrote {out_dir}/metrics.json, confusion_matrix.png, oof_predictions.parquet; "
          f"fixture {fixture}; weights {WEIGHTS_DIR / 'place_model.pt'}")
    print(f"Total wall time: {metrics['wall_seconds']} s")

    # Lightweight activity-on-iPhone baseline (part of T9). Best-effort: it must never block or
    # fail the place model, so any error is swallowed after writing a SKIPPED note.
    if not args.no_iphone:
        print("\n--- Activity-on-iPhone baseline (lightweight) ---")
        try:
            from ctx.place.iphone_activity import evaluate as iphone_eval

            iphone_eval()
        except Exception as exc:  # pragma: no cover - defensive
            from ctx.place.iphone_activity import _skip

            _skip(f"baseline raised {type(exc).__name__}: {exc}",
                  "see the traceback; the place model above is unaffected.")
    return metrics


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train/evaluate the place 1D-CNN (T9).")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--no-iphone", action="store_true",
                   help="skip the activity-on-iPhone baseline (run only the place model)")
    args = p.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
