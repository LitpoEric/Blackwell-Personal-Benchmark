# Gemma4-31B-Q8 on RTX PRO 6000 Blackwell

Personal benchmark of **Gemma4-31B-Q8** inference performance across different GPU power limits on the NVIDIA RTX PRO 6000 Blackwell Workstation Edition.

---

## 1. Environment

### Hardware
| Item | Value |
|------|-------|
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition |
| VRAM | 96 GB |
| Driver | 590.48.01 |
| CUDA | 13.1 (Compute 12.0) |
| Default TGP | 600 W (adjustable 150 – 600 W) |

### Software
| Item | Value |
|------|-------|
| Inference Engine | Ollama v0.21.0 |
| Backend | CUDA v13 |
| Flash Attention | Enabled |
| KV Cache Quantization | `q8_0` (F8) |
| Placement | 100% GPU (no CPU/RAM offloading) |
| Context Window | 131,072 tokens |

### Model
- **Gemma4-31B-Q8** (GGUF Q8_0 quantization)
- VRAM footprint: ≈ 43 GB (weights + KV cache)

---

## 2. Methodology

- **Power points tested:** 150 / 200 / 250 / 300 / 400 / 500 / 600 W
- **Prompt length buckets:** short / medium / long / xlong
- **Rounds per bucket:** 15 (200 W: 25 rounds for finer baseline)
- **Total rounds:** 60 per power point (200 W: 100)
- **Metrics captured:** Ollama-server side `prompt_eval_duration` and `eval_duration`

### Prompt Buckets
| Bucket | Target prompt | `num_predict` | Avg prompt tokens | Avg gen tokens |
|--------|---------------|---------------|-------------------|----------------|
| short  | ~50           | 100           | 24                | ~96            |
| medium | ~200          | 300           | 28                | 300            |
| long   | ~500          | 600           | 47                | 600            |
| xlong  | ~1000         | 1200          | 56                | 1200           |

---

## 3. Results

### 3.1 Generation Speed (tokens/s)

| Power | short | medium | long | xlong | **Overall Mean** | vs Peak |
|-------|-------|--------|------|-------|------------------|---------|
| 150 W | 15.86 | 14.79  | 14.47 | 14.24 | **14.84** | 36.6 % |
| 200 W | 26.77 | 25.17  | 24.48 | 24.35 | **25.19** | 62.1 % |
| 250 W | 34.90 | 33.96  | 33.45 | 33.16 | **33.87** | 83.5 % |
| 300 W | 38.35 | 37.75  | 37.45 | 37.16 | **37.68** | 92.9 % |
| 400 W | 40.76 | 40.35  | 40.14 | 39.88 | **40.29** | 99.4 % |
| 500 W | 40.97 | 40.60  | 40.44 | 40.20 | **40.55** | 100 %  |
| 600 W | 40.95 | 40.61  | 40.44 | 40.20 | **40.55** | 100 %  |

![Generation speed vs power](./01_generation_speed_vs_power.png)

### 3.2 Grouped Bar — Speed by Bucket & Power

![Grouped bar](./03_gen_speed_grouped.png)

### 3.3 Prompt Processing Speed (tokens/s)

| Power | short | medium | long | xlong |
|-------|-------|--------|------|-------|
| 150 W | 655 | 784 | 1203 | 1389 |
| 200 W | 664 | 785 | 1212 | 1419 |
| 250 W | 679 | 786 | 1206 | 1417 |
| 300 W | 683 | 789 | 1211 | 1413 |
| 400 W | 684 | 783 | 1209 | 1412 |
| 500 W | 684 | 783 | 1209 | 1408 |
| 600 W | 684 | 788 | 1207 | 1409 |

![Prompt eval speed](./04_prompt_eval_speed.png)

> Prompt processing speed is almost flat across power levels (only 2 – 4 % variation between 150 W and 600 W), indicating the prefill stage is bound by memory bandwidth rather than compute.

### 3.4 Energy Efficiency (tokens/s per Watt)

| Power | Gen rate (t/s) | **Efficiency (t/s/W)** | vs 150 W |
|-------|---------------|------------------------|----------|
| 150 W | 14.84 | 0.0989 | 100 %   |
| 200 W | 25.19 | 0.1260 | 127 %   |
| **250 W** | **33.87** | **0.1355 (best)** | **137 %** |
| 300 W | 37.68 | 0.1256 | 127 %   |
| 400 W | 40.29 | 0.1007 | 102 %   |
| 500 W | 40.55 | 0.0811 | 82 %    |
| 600 W | 40.55 | 0.0676 | 68 %    |

![Energy efficiency](./02_energy_efficiency.png)

### 3.5 Saturation Curve

![Saturation curve](./05_saturation_curve.png)

---

## 4. Key Findings

1. **500 W = 600 W** — The GPU is fully compute-saturated around ~450 W. The extra 150 W of the 600 W TGP provides **zero additional throughput**.
2. **Sweet spot is 250 W** — Best tokens-per-Watt efficiency, double that of the stock 600 W setting, while still delivering 83.5 % of peak speed.
3. **Diminishing returns after 300 W** — 300 W already captures 92.9 % of peak performance with 50 % power savings.
4. **Prompt eval is memory-bound** — Prefill throughput barely changes with power (affects GEMMs but is dominated by weight/KV read bandwidth).
5. **Stable output** — p95 versus p50 differs by < 3 % across all tests.
6. **Length sensitivity** — Generation slows 2 – 10 % from short→xlong prompts; the gap narrows as power rises, implying the bottleneck shifts from KV-cache I/O to compute as power increases.

### Recommendations by Scenario

| Scenario | Recommended Power | Rationale |
|----------|------------------|-----------|
| **Best efficiency (per-Watt)** | 250 W | Peak t/s/W, 83.5 % of max speed |
| **Balanced perf/power** | 300 W | 92.9 % speed at half the wattage |
| **Max throughput** | 400 W | 99.4 % of peak, 33 % less power than stock |
| **Dense / cool deployment** | 200 W | 62 % speed at 67 % less power |
| **Factory default (600 W)** | — | No benefit over 500 W; wastes 100 W |

---

## 5. Files

- `bench_<P>W.json` — raw timing data for each power point
- `plot.py` — chart generation script
- `01_…05_*.png` — generated charts

---

*Personal benchmark, not a manufacturer claim. Results may vary with driver, firmware, cooling, and workload.*
