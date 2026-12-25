# Changelog

## 0.1.0

First release prepared for public distribution.

- Scan local safetensors on CPU and compare per-tensor and grouped INT4 error, outliers, zero fractions and learned quantization grids.
- Screen candidate bit widths against a relative squared error limit. Try the scanner with `quantgran --demo`.
- Measure projection sensitivity, estimate diagonal empirical Fisher information and compare selected uniform, NF4, GPTQ and AWQ interventions.
- Evaluate loaded models and recommend measured formats under memory, throughput and quality constraints.
- Generate offline HTML and JSON reports. Reproduce the bundled CPU and GPU examples from the source distribution.
- Provide opt-in experimental NF4 kernels and CUDA graph replay for the supported Qwen configuration.
