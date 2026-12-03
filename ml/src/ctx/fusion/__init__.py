"""Temporal context fusion (T10, docs/PLAN.md section 5 "HMM (fusión)").

This package learns the 25-state joint HMM parameters, runs the forward recursion that mirrors the
Swift consumer `ios/ContextCore/Sources/ContextCore/Fusion/ContextHMM.swift` exactly (log-space,
same normalisation, 1e-6 parity), and compares the four fusion systems S0..S3 on the place
out-of-fold sequences (real) plus synthetic joint activity+place routines (clearly labelled).

Public entry points:
- `ctx.fusion.hmm`      the forward recursion + the S0..S3 systems.
- `ctx.fusion.params`   learn/export ml/artifacts/fusion_params.json (section 8 contract).
- `ctx.fusion.routines` build the real place sequences and the synthetic joint routines.
- `ctx.fusion.run`      the `make fusion` driver (params + metrics + figures + golden fixtures).
"""
