# Golden fixtures

Shared test vectors produced in Python so the Swift core matches the training pipeline:

- `features_*.json` — raw window in, expected features out (tolerance 1e-4). Written by T5/T8.
- `hmm_*.json` — logits sequence in, expected beliefs + shouldSwitch out (tolerance 1e-6). Written
  by T10 (`make fusion`). Each file has `params` (the full fusion_params.json contract),
  `temperature_activity`/`temperature_place`, and `steps[]` of
  `{activity_logits[5], place_logits[5], expected_joint[25], expected_should_switch}` computed by the
  Python `ctx.fusion.hmm.ContextHMM`. Files:
  - `hmm_sequence.json` — the deployed calibrated params over a 13-hop sequence that triggers the gate.
  - `hmm_reduction.json` — flat transition, kappa=1, flat priors, temp=1, theta=0 (S3 reduces to S0).
  T13a's current Swift tests build params inline (LCG), so they do NOT load these yet; a future Swift
  golden test can decode them and assert `ContextHMM` matches `expected_joint` within 1e-6.
- `bandit_*.json` — context + rewards in, expected arm scores out (tolerance 1e-9). Written by T11.

Each fixture is a small JSON file loaded in tests via `Bundle.module`. Keep them small; they are
tracked in git (unlike `.npy/.npz`, which are gitignored).
