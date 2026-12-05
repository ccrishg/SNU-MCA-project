# Quantization before/after

Size and macro-F1 measured on the Mac (Core ML, held-out block; in-sample for the exported model, so it measures the drift caused by quantization). Latency: median ms of one prediction with compute units `all`, per device (T16).

| Model | Variant | Size (KB) | Macro-F1 | Agree vs PyTorch |
|---|---|---|---|---|
| activity | fp32 | 134.5 | 0.901 | 1.000 |
| activity | fp16 | 72.0 | 0.901 | 0.999 |
| activity | w8 | 41.1 | 0.905 | 0.990 |
| activity | w8a8 | 45.1 | 0.910 | 0.969 |
| place | fp32 | 17.7 | 0.859 | 1.000 |
| place | fp16 | 12.8 | 0.858 | 0.999 |
| place | w8 | 10.3 | 0.856 | 0.997 |
| place | w8a8 | 13.6 | 0.849 | 0.967 |

_On-device latency pending (T16): run the benchmark in the app's Lab tab and copy the JSON to results/ondevice/._
