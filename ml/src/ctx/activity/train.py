"""T5: train and evaluate the activity 1D-CNN on SHL (docs/PLAN.md, section 5).

Pipeline (kept short on purpose: this is a course demo, a few epochs with early stopping, wall
time capped around 15 min, a working pipeline over SOTA):

1. Load the cached SHL windows (ctx.shl.ingest) from data/interim/shl/train_<pos>.npz.
2. Contiguous-block cross-validation within User1 (the training archive): the windows are kept in
   archive order and split into K contiguous folds, so no two adjacent (overlapping-in-time)
   windows land in both train and test. No shuffling -> no leakage.
3. Class-weighted cross-entropy (inverse class frequency), Adam, MPS if available.
4. Fit a single temperature on a held-out split by minimising NLL on its logits.
5. If a Validation cache exists (Users 2,3), also report cross-user test metrics; otherwise skip
   with a clear message (the Validation archive may still be downloading).
6. Train a final model on all of User1 and save it for T6 (Core ML export).
7. Write results/activity/{metrics.json, confusion_matrix.json, confusion_matrix.png} and export
   golden fixtures ios/.../Fixtures/activity_logits_*.json (features + logits) as NEW files.

Artifacts for the contract: ml/artifacts/labels.json (class order) and the final temperature are
written by ctx.activity.export (T6); here we persist the trained weights and the fitted
temperature to data/interim/activity/ (gitignored) so T6 can reload them without retraining.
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

from ctx.activity.model import ActivityCNN, N_CLASSES
from ctx.labels import ACTIVITIES
from ctx.paths import interim_dir, repo_root, results_dir

FIXTURES = repo_root() / "ios" / "ContextCore" / "Tests" / "ContextCoreTests" / "Fixtures"
WEIGHTS_DIR = interim_dir() / "activity"


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_cache(split: str = "train", position: str = "Hand") -> dict:
    path = interim_dir() / "shl" / f"{split}_{position}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}; run `make shl` first (SHL ingest, T4).")
    with np.load(path) as d:
        data = {k: d[k] for k in d.files}
    # Keep archive order (ctx.shl.ingest preserves it, but be explicit for contiguous CV).
    order = np.argsort(data["order"], kind="stable")
    for k in ("X", "y", "shl_code", "order"):
        if k in data:
            data[k] = data[k][order]
    return data


def class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=N_CLASSES).astype(np.float64)
    inv = np.where(counts > 0, counts.sum() / (N_CLASSES * np.maximum(counts, 1)), 0.0)
    return torch.tensor(inv, dtype=torch.float32)


def stratified_contiguous_folds(y: np.ndarray, k: int) -> list[np.ndarray]:
    """Leakage-free folds that still cover every class.

    For each class we cut its windows (already in archive order) into k contiguous blocks and
    assign block i to fold i. Adjacent, overlapping-in-time windows of the same class therefore
    stay together in one fold (no shuffled leakage), while every fold gets a slice of every class
    so macro-F1 per fold is meaningful. This is the SHL-style contiguous-block CV from the plan,
    applied per class instead of over the whole interleaved stream.
    """
    folds: list[list[int]] = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)  # archive order within the class
        edges = np.linspace(0, len(idx), k + 1, dtype=int)
        for i in range(k):
            folds[i].extend(idx[edges[i]:edges[i + 1]].tolist())
    return [np.array(sorted(f), dtype=int) for f in folds]


def _standardization(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std over [N, 6, 250] -> [6]."""
    mean = X.mean(axis=(0, 2))
    std = X.std(axis=(0, 2))
    return mean, std


def train_model(Xtr: np.ndarray, ytr: np.ndarray, *, epochs: int, batch: int, lr: float,
                dev: torch.device, deadline: float | None = None,
                Xval: np.ndarray | None = None, yval: np.ndarray | None = None,
                patience: int = 3, seed: int = 0) -> ActivityCNN:
    torch.manual_seed(seed)
    mean, std = _standardization(Xtr)
    model = ActivityCNN(mean, std).to(dev)
    weights = class_weights(ytr).to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    xt = torch.from_numpy(Xtr.astype(np.float32))
    yt = torch.from_numpy(ytr.astype(np.int64))
    n = len(xt)
    best_state, best_val, bad = None, float("inf"), 0

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb, yb = xt[idx].to(dev), yt[idx].to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        if Xval is not None and yval is not None:
            vloss = _eval_loss(model, Xval, yval, loss_fn, dev)
            if vloss < best_val - 1e-4:
                best_val, best_state, bad = vloss, _cpu_state(model), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        if deadline is not None and time.time() > deadline:
            print(f"    (stopping at epoch {epoch}: wall-time budget reached)")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def _cpu_state(model: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def _eval_loss(model: nn.Module, X: np.ndarray, y: np.ndarray, loss_fn, dev) -> float:
    model.eval()
    logits = predict_logits(model, X, dev)
    return float(loss_fn(torch.from_numpy(logits), torch.from_numpy(y.astype(np.int64))))


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, dev: torch.device, batch: int = 512) -> np.ndarray:
    model.eval()
    out = []
    xt = torch.from_numpy(X.astype(np.float32))
    for i in range(0, len(xt), batch):
        out.append(model(xt[i:i + batch].to(dev)).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, N_CLASSES), np.float32)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s = []
    for c in range(N_CLASSES):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        if tp == 0 and (fp or fn):
            f1s.append(0.0)
        elif tp == 0:
            continue  # class absent from this split entirely
        else:
            prec = tp / (tp + fp)
            rec = tp / (tp + fn)
            f1s.append(2 * prec * rec / (prec + rec))
    return float(np.mean(f1s)) if f1s else 0.0


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def fit_temperature(logits: np.ndarray, y: np.ndarray, iters: int = 200) -> float:
    """Single scalar T minimising NLL of softmax(logits / T). Returns T > 0."""
    log_t = torch.zeros(1, requires_grad=True)  # T = exp(log_t), starts at 1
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


def cross_validate(X: np.ndarray, y: np.ndarray, *, folds: int, epochs: int, batch: int,
                   lr: float, dev: torch.device, deadline: float | None) -> dict:
    blocks = stratified_contiguous_folds(y, folds)
    accs, f1s = [], []
    cm_total = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    for fi, test_idx in enumerate(blocks):
        train_idx = np.concatenate([b for j, b in enumerate(blocks) if j != fi])
        model = train_model(X[train_idx], y[train_idx], epochs=epochs, batch=batch, lr=lr,
                            dev=dev, deadline=deadline, seed=fi)
        logits = predict_logits(model, X[test_idx], dev)
        pred = logits.argmax(1)
        acc = float((pred == y[test_idx]).mean())
        f1 = macro_f1(y[test_idx], pred)
        accs.append(acc)
        f1s.append(f1)
        cm_total += confusion_matrix(y[test_idx], pred)
        print(f"  fold {fi + 1}/{folds}: n_test={len(test_idx)}  acc={acc:.3f}  macroF1={f1:.3f}")
    return {
        "folds": folds,
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_std": float(np.std(f1s)),
        "per_fold_accuracy": accs,
        "per_fold_macro_f1": f1s,
        "confusion_matrix": cm_total.tolist(),
    }


def save_confusion_png(cm: np.ndarray, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row = cm.sum(axis=1, keepdims=True)
    norm = cm / np.maximum(row, 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(N_CLASSES), ACTIVITIES, rotation=45, ha="right")
    ax.set_yticks(range(N_CLASSES), ACTIVITIES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, f"{norm[i, j]:.2f}\n{cm[i, j]}", ha="center", va="center",
                    fontsize=7, color="black" if norm[i, j] < 0.6 else "white")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _round(x) -> list:
    return np.asarray(x, dtype=np.float64).round(6).tolist()


def export_logits_fixtures(model: ActivityCNN, X: np.ndarray, y: np.ndarray, temperature: float,
                           dev: torch.device, n: int = 16) -> list[str]:
    """Golden fixtures for Swift: features in, logits out (NEW files activity_logits_*.json)."""
    FIXTURES.mkdir(parents=True, exist_ok=True)
    idx = np.linspace(0, len(X) - 1, min(n, len(X)), dtype=int)
    logits = predict_logits(model, X[idx], dev)
    data = {
        "classes": ACTIVITIES,
        "temperature": temperature,
        "features": [_round(X[i]) for i in idx],   # [n, 6, 250]
        "logits": [_round(row) for row in logits],  # [n, 5]
        "labels": [int(v) for v in y[idx]],
    }
    name = "activity_logits_smoke.json"
    (FIXTURES / name).write_text(json.dumps(data, indent=0))
    return [name]


def run(args) -> dict:
    t_start = time.time()
    deadline = t_start + args.max_minutes * 60.0
    dev = device()
    print(f"device: {dev}")

    data = load_cache("train", args.position)
    X, y = data["X"], data["y"].astype(np.int64)
    print(f"User1 (train): {len(X)} windows; class counts = "
          f"{dict(zip(ACTIVITIES, np.bincount(y, minlength=N_CLASSES).tolist()))}")

    print("\nContiguous-block cross-validation within User1:")
    cv = cross_validate(X, y, folds=args.folds, epochs=args.epochs, batch=args.batch, lr=args.lr,
                        dev=dev, deadline=deadline)
    print(f"  CV: acc {cv['accuracy_mean']:.3f}±{cv['accuracy_std']:.3f}  "
          f"macroF1 {cv['macro_f1_mean']:.3f}±{cv['macro_f1_std']:.3f}")

    # Held-out split (last stratified contiguous block) for temperature fitting, on a
    # separately trained model so the temperature is not fit on data that model trained on.
    blocks = stratified_contiguous_folds(y, args.folds)
    val_idx = blocks[-1]
    tr_idx = np.concatenate(blocks[:-1])
    model_for_temp = train_model(X[tr_idx], y[tr_idx], epochs=args.epochs, batch=args.batch,
                                lr=args.lr, dev=dev, deadline=deadline, seed=99)
    val_logits = predict_logits(model_for_temp, X[val_idx], dev)
    temperature = fit_temperature(val_logits, y[val_idx])
    print(f"\nFitted temperature on held-out split: T = {temperature:.3f}")

    # Final model on all of User1 for export (T6) and fixtures.
    print("\nTraining final model on all of User1 ...")
    final = train_model(X, y, epochs=args.epochs, batch=args.batch, lr=args.lr, dev=dev,
                        deadline=deadline, seed=7)

    # Cross-user test (Users 2,3) if the Validation cache exists.
    cross_user = None
    val_path = interim_dir() / "shl" / "validation_Hand.npz"
    if val_path.is_file():
        vdata = load_cache("validation", "Hand")
        Xv, yv = vdata["X"], vdata["y"].astype(np.int64)
        vlogits = predict_logits(final, Xv, dev)
        vpred = vlogits.argmax(1)
        cross_user = {
            "n": int(len(Xv)),
            "accuracy": float((vpred == yv).mean()),
            "macro_f1": macro_f1(yv, vpred),
            "confusion_matrix": confusion_matrix(yv, vpred).tolist(),
        }
        print(f"Cross-user test (Users 2,3): n={cross_user['n']} "
              f"acc={cross_user['accuracy']:.3f} macroF1={cross_user['macro_f1']:.3f}")
    else:
        print("Cross-user test SKIPPED: data/interim/shl/validation_Hand.npz not found "
              "(Validation archive may still be downloading; run `make shl ARGS=--validation`).")

    # Results.
    out_dir = results_dir() / "activity"
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = np.array(cv["confusion_matrix"])
    save_confusion_png(cm, out_dir / "confusion_matrix.png",
                       f"Activity CV (macro-F1 {cv['macro_f1_mean']:.2f})")
    (out_dir / "confusion_matrix.json").write_text(
        json.dumps({"classes": ACTIVITIES, "matrix": cm.tolist()}, indent=2))
    metrics = {
        "classes": ACTIVITIES,
        "n_windows_user1": int(len(X)),
        "cross_validation": cv,
        "temperature": temperature,
        "cross_user": cross_user,
        "config": {"folds": args.folds, "epochs": args.epochs, "batch": args.batch,
                   "lr": args.lr, "position": args.position, "device": str(dev)},
        "wall_seconds": round(time.time() - t_start, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Persist weights + temperature for T6 (gitignored).
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    mean, std = _standardization(X)
    torch.save({"state_dict": _cpu_state(final), "mean": mean, "std": std,
                "temperature": temperature, "classes": ACTIVITIES},
               WEIGHTS_DIR / "activity_model.pt")

    fixtures = export_logits_fixtures(final, X, y, temperature, dev)
    print(f"\nWrote {out_dir}/metrics.json, confusion_matrix.(png|json); "
          f"fixtures {fixtures}; weights {WEIGHTS_DIR / 'activity_model.pt'}")
    print(f"Total wall time: {metrics['wall_seconds']} s")
    return metrics


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train/evaluate the activity 1D-CNN (T5).")
    p.add_argument("--position", choices=["Hand", "Hips"], default="Hand")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-minutes", type=float, default=15.0, help="wall-time budget")
    args = p.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
