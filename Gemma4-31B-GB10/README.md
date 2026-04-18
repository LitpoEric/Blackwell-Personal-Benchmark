# Gemma4-31B-Q8 on GB10

Personal benchmark of **Gemma4-31B-Q8** inference on an NVIDIA **GB10** Superchip platform, plus a side-by-side comparison against the RTX PRO 6000 Blackwell running the same model at a 200 W power cap.

---

## 1. Environment

### Hardware
| Item | Value |
|------|-------|
| Platform | NVIDIA GB10 Superchip |
| Architecture | ARM + Blackwell, unified memory |
| Power management | Not user-adjustable (default platform power profile) |

### Software
| Item | Value |
|------|-------|
| Inference Engine | Ollama v0.20.7 |
| Placement | 100% GPU (entire 52.4 GB VRAM footprint reported by `/api/ps`) |
| Context Window | 131,072 tokens |

### Model
- **Gemma4-31B-Q8** (GGUF Q8_0 quantization)
- Size on disk: 32 GB / in-memory footprint ≈ 52 GB (incl. KV cache)

---

## 2. Methodology

- **Rounds per bucket:** 25 (100 rounds total)
- **Prompt length buckets:** short / medium / long / xlong
- **Metrics:** Ollama `prompt_eval_duration` + `eval_duration` from `/api/generate`

### Prompt Buckets
| Bucket | `num_predict` | Avg prompt tokens | Avg gen tokens |
|--------|---------------|-------------------|----------------|
| short  | 100  | 24 | ~96  |
| medium | 300  | 28 | 300  |
| long   | 600  | 47 | 600  |
| xlong  | 1200 | 56 | 1200 |

---

## 3. Results

### 3.1 Generation Speed (tokens/s)

| Bucket | Mean | Median | p95 | Min | Max |
|--------|------|--------|-----|-----|-----|
| short  | **5.73** | 5.90 | 6.10 | 4.18 | 6.13 |
| medium | **6.00** | 6.04 | 6.04 | 5.06 | 6.04 |
| long   | **6.01** | 6.17 | 6.17 | 4.86 | 6.17 |
| xlong  | **6.03** | 6.10 | 6.11 | 5.57 | 6.13 |

**Overall mean: 5.94 tokens/s**

![GB10 generation speed](./01_gb10_gen_speed.png)

### 3.2 Prompt Processing Speed (tokens/s)

| Bucket | Prompt Eval (tok/s) |
|--------|--------------------|
| short  | 77.8 |
| medium | 124.5 |
| long   | 186.2 |
| xlong  | 255.4 |

![GB10 prompt speed](./02_gb10_prompt_speed.png)

> Prompt throughput scales up with prompt length (batch-efficiency dominates at this platform's memory bandwidth).

---

## 4. GB10 vs RTX PRO 6000 @ 200 W

Same Ollama + same GGUF model. The RTX PRO 6000 is compared at its **200 W** power cap (see [`../Gemma4-31B/`](../Gemma4-31B)).

### 4.1 Raw Numbers

| Bucket | GB10 gen (t/s) | RTX @ 200 W gen (t/s) | Speedup |
|--------|----------------|-----------------------|---------|
| short  | 5.73  | 26.77 | **4.67×** |
| medium | 6.00  | 25.17 | **4.20×** |
| long   | 6.01  | 24.48 | **4.07×** |
| xlong  | 6.03  | 24.35 | **4.04×** |

| Bucket | GB10 prompt (t/s) | RTX @ 200 W prompt (t/s) | Speedup |
|--------|-------------------|--------------------------|---------|
| short  | 77.8  | 663.5  | **8.53×** |
| medium | 124.5 | 785.2  | **6.31×** |
| long   | 186.2 | 1212.1 | **6.51×** |
| xlong  | 255.4 | 1419.4 | **5.56×** |

![GB10 vs RTX](./03_gb10_vs_rtx.png)

![Speedup ratio](./04_speedup_ratio.png)

### 4.2 Observations

1. **Generation is ~4× slower on GB10** — Fairly uniform across prompt lengths. On long outputs GB10 delivers ~6 t/s; the RTX PRO 6000 at 200 W delivers ~24 t/s.
2. **Prompt processing gap is larger (~5–8×)** — Prefill is memory-bandwidth bound, and the RTX PRO 6000's dedicated GDDR7 bandwidth dwarfs GB10's unified-memory bandwidth.
3. **GB10 output is very stable** — p95 vs p50 is effectively flat; the few sub-5 t/s outliers are most likely thermal or background scheduling noise.
4. **GB10 can load the full 31B Q8 model** — Unified memory means the entire 52 GB footprint fits without offload, which is GB10's main value prop for local inference beyond its raw speed.

### 4.3 Use-case Framing

| Need | GB10 | RTX PRO 6000 |
|------|------|--------------|
| Small footprint desktop LLM host | ✅ | — |
| Max throughput for 31B+ models | — | ✅ |
| Energy-efficient background worker | ✅ | 200-250 W cap is also efficient |
| Inference against 70B+ Q4/Q5 models | likely OK (ample memory) | may require quant or offload |

> Neither is strictly "better" — GB10 is a unified-memory desktop Superchip platform; the RTX PRO 6000 is a dedicated workstation accelerator with much higher memory bandwidth and compute throughput.

---

## 5. Files

- `bench_gb10.json` — raw GB10 timing data (100 rounds)
- `rtx_pro_6000_200w_reference.json` — reference data used in the comparison
- `plot.py` — chart generation script
- `01…04_*.png` — charts

---

*Personal benchmark, not a manufacturer claim. Results may vary with driver, firmware, thermal conditions, and workload.*
