# Benchmarks

Stores reproducible benchmark scripts and curated Markdown/JSON summaries (never commit raw `.ncu-rep` or `.nsys-rep` profiler captures).

Use `hpc_kernels.core.benchmark.benchmark_callable` and `render_markdown_table` so every benchmark report includes latency percentiles, speedup vs reference, achieved TFLOP/s, HBM bandwidth (GB/s), and Roofline efficiency %.
