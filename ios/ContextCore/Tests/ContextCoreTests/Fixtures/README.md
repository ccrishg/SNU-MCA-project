# Golden fixtures

Shared test vectors produced in Python so the Swift core matches the training pipeline:

- `features_*.json` — raw window in, expected features out (tolerance 1e-4). Written by T5/T8.
- `hmm_*.json` — logits sequence in, expected beliefs out (tolerance 1e-6). Written by T10.
- `bandit_*.json` — context + rewards in, expected arm scores out (tolerance 1e-9). Written by T11.

Each fixture is a small JSON file loaded in tests via `Bundle.module`. Keep them small; they are
tracked in git (unlike `.npy/.npz`, which are gitignored).
