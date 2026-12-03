"""Activity model: 1D-CNN trained on SHL (T5, T6; docs/PLAN.md, section 5). Owner: Hugo.

5 classes in ctx.labels.ACTIVITIES order. Input `x` is [1, 6, 250] activity features; output `logits`
is [1, 5]. Input normalisation (training mean/std) lives inside the graph so Swift and Core ML get
raw features and the exported model is self-contained.
"""
