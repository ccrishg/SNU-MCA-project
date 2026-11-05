# Milestone 1 — Project Proposal (paper)

Files:
- `MCA_Project_2026-81884_2026-81549.tex` — the 2-page proposal (ACM `sigconf`).
- `refs.bib` — bibliography (does **not** count toward the 2-page limit).
- `MCA_Project_2026-81884_2026-81549.pdf` — compiled PDF (2 pages).

## Compile on Overleaf
1. Create a project from the ACM template (the link in the course slides), or a
   blank project, and upload the `.tex` and `refs.bib`.
2. Menu → Settings → **Compiler: pdfLaTeX**.
3. Recompile (run twice so the bibliography/citations resolve).

## Notes
- **Length:** the compiled body fits in **2 pages** (references excluded).
- **Author field:** currently the SNU IDs (2026-81884 / 2026-81549). Swap for
  real emails if the professor expects them.

## Scope captured in the proposal
- App: context-aware music, fully on-device.
- Activity classifier (inertial): `{sitting/still, walking, running, cycling, in vehicle}`, each a distinct musical mood.
- Place classifier (magnetic, orientation-normalised `B_fixed = R·B_device`):
  `{library reading room, lecture hall, gym, dining hall/cafeteria, underground parking}`.
- Optimization: post-training **quantization of both models**, before/after
  accuracy + latency + size.
- Platform: two options, iOS (Swift/Core ML, iPhone 17) or Android (Kotlin/TFLite) if a device is provided.
- Evaluation: leave-one-session-out (LOSO), accuracy + macro-F1, `predict()` latency, model size.
