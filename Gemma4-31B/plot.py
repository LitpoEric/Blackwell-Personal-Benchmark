#!/usr/bin/env python3
"""Generate performance charts from bench JSON files."""
import json
import glob
import os
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
files = sorted(glob.glob(os.path.join(HERE, "bench_*W.json")),
               key=lambda f: int(os.path.basename(f).replace("bench_", "").replace("W.json", "")))

data = {}
for f in files:
    d = json.load(open(f))
    data[d["power_watts"]] = d

powers = sorted(data.keys())
buckets = ["short", "medium", "long", "xlong"]
bucket_labels = {
    "short": "Short (~100 tok)",
    "medium": "Medium (~300 tok)",
    "long": "Long (~600 tok)",
    "xlong": "XLong (~1200 tok)",
}

# ---------- Chart 1: Generation rate vs Power, per bucket ----------
fig, ax = plt.subplots(figsize=(10, 6))
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
for i, b in enumerate(buckets):
    y = [data[p]["buckets"][b]["gen_rate_mean"] for p in powers]
    ax.plot(powers, y, marker="o", linewidth=2, markersize=8, label=bucket_labels[b], color=colors[i])

overall = [data[p]["overall"]["gen_rate_mean"] for p in powers]
ax.plot(powers, overall, marker="s", linewidth=2.5, markersize=10, linestyle="--",
        label="Overall Mean", color="black", alpha=0.7)

ax.set_xlabel("GPU Power Limit (W)", fontsize=12)
ax.set_ylabel("Generation Speed (tokens/s)", fontsize=12)
ax.set_title("Gemma4-31B-Q8 — Generation Speed vs GPU Power", fontsize=14, fontweight="bold")
ax.grid(True, alpha=0.3)
ax.legend(loc="lower right", fontsize=10)
ax.set_xticks(powers)
for p, y in zip(powers, overall):
    ax.annotate(f"{y:.1f}", xy=(p, y), xytext=(0, 10), textcoords="offset points",
                ha="center", fontsize=9, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(HERE, "01_generation_speed_vs_power.png"), dpi=140)
plt.close()

# ---------- Chart 2: Energy efficiency (tok/s/W) ----------
fig, ax = plt.subplots(figsize=(10, 6))
eff = [data[p]["overall"]["gen_rate_mean"] / p for p in powers]
bars = ax.bar([str(p) for p in powers], eff, color=["#2ca02c" if e == max(eff) else "#1f77b4" for e in eff])
ax.set_xlabel("GPU Power Limit (W)", fontsize=12)
ax.set_ylabel("Energy Efficiency (tokens/s per Watt)", fontsize=12)
ax.set_title("Gemma4-31B-Q8 — Energy Efficiency by Power Limit", fontsize=14, fontweight="bold")
ax.grid(True, alpha=0.3, axis="y")
for bar, e in zip(bars, eff):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
            f"{e:.4f}", ha="center", fontsize=10, fontweight="bold")
best_idx = eff.index(max(eff))
ax.annotate("Most Efficient", xy=(best_idx, eff[best_idx]),
            xytext=(best_idx, eff[best_idx] + 0.02),
            ha="center", fontsize=11, color="#2ca02c", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#2ca02c"))
plt.tight_layout()
plt.savefig(os.path.join(HERE, "02_energy_efficiency.png"), dpi=140)
plt.close()

# ---------- Chart 3: Grouped bar — generation speed by bucket & power ----------
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(powers))
width = 0.2
for i, b in enumerate(buckets):
    y = [data[p]["buckets"][b]["gen_rate_mean"] for p in powers]
    ax.bar(x + (i - 1.5) * width, y, width, label=bucket_labels[b], color=colors[i])
ax.set_xlabel("GPU Power Limit (W)", fontsize=12)
ax.set_ylabel("Generation Speed (tokens/s)", fontsize=12)
ax.set_title("Gemma4-31B-Q8 — Generation Speed by Prompt Length & Power", fontsize=14, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([f"{p}W" for p in powers])
ax.legend(loc="upper left", fontsize=10)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(os.path.join(HERE, "03_gen_speed_grouped.png"), dpi=140)
plt.close()

# ---------- Chart 4: Prompt eval rate ----------
fig, ax = plt.subplots(figsize=(10, 6))
for i, b in enumerate(buckets):
    y = [data[p]["buckets"][b]["prompt_rate_mean"] for p in powers]
    ax.plot(powers, y, marker="o", linewidth=2, markersize=8, label=bucket_labels[b], color=colors[i])
ax.set_xlabel("GPU Power Limit (W)", fontsize=12)
ax.set_ylabel("Prompt Eval Speed (tokens/s)", fontsize=12)
ax.set_title("Gemma4-31B-Q8 — Prompt Processing Speed vs Power", fontsize=14, fontweight="bold")
ax.grid(True, alpha=0.3)
ax.legend(loc="center right", fontsize=10)
ax.set_xticks(powers)
plt.tight_layout()
plt.savefig(os.path.join(HERE, "04_prompt_eval_speed.png"), dpi=140)
plt.close()

# ---------- Chart 5: Saturation curve with relative performance ----------
fig, ax1 = plt.subplots(figsize=(10, 6))
overall_rel = [v / max(overall) * 100 for v in overall]
ax1.plot(powers, overall, marker="o", linewidth=2.5, markersize=10, color="#1f77b4", label="Abs Gen Speed")
ax1.set_xlabel("GPU Power Limit (W)", fontsize=12)
ax1.set_ylabel("Generation Speed (tokens/s)", fontsize=12, color="#1f77b4")
ax1.tick_params(axis="y", labelcolor="#1f77b4")
ax1.grid(True, alpha=0.3)
ax1.set_xticks(powers)

ax2 = ax1.twinx()
ax2.plot(powers, overall_rel, marker="s", linewidth=2, markersize=8, color="#ff7f0e",
         linestyle="--", label="Relative to Peak")
ax2.set_ylabel("Relative Performance (% of Peak)", fontsize=12, color="#ff7f0e")
ax2.tick_params(axis="y", labelcolor="#ff7f0e")

ax1.set_title("Gemma4-31B-Q8 — Performance Saturation Curve", fontsize=14, fontweight="bold")
fig.tight_layout()
plt.savefig(os.path.join(HERE, "05_saturation_curve.png"), dpi=140)
plt.close()

print("Generated 5 charts in", HERE)
