# Blackwell Personal Benchmark

Personal benchmarks for NVIDIA Blackwell-generation GPUs, focused on local LLM inference.

## Contents

| Folder | GPU | Model | Highlights |
|--------|-----|-------|-----------|
| [`Gemma4-31B/`](./Gemma4-31B) | RTX PRO 6000 Blackwell | Gemma4-31B-Q8 | Power scaling 150 – 600 W, Ollama + q8 KV cache |

## Notes

- All tests run entirely on GPU (no CPU/RAM offloading).
- Numbers are single-sample personal measurements, not manufacturer claims.
- Reproducibility: each folder contains raw JSON data and the plotting script used.
