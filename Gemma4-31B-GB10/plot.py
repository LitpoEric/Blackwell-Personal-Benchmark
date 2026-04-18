#!/usr/bin/env python3
"""Generate GB10 performance charts and comparison with RTX PRO 6000 @ 200 W."""
import json, os
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
gb = json.load(open(os.path.join(HERE, "bench_gb10.json")))
ref = json.load(open(os.path.join(HERE, "rtx_pro_6000_200w_reference.json")))

buckets = ["short", "medium", "long", "xlong"]
labels = {
    "short":  "Short (~100 tok)",
    "medium": "Medium (~300 tok)",
    "long":   "Long (~600 tok)",
    "xlong":  "XLong (~1200 tok)",
}

# ---------- Chart 1: Generation speed across buckets ----------
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(buckets))
gen = [gb["buckets"][b]["gen_rate_mean"] for b in buckets]
bars = ax.bar(x, gen, color="#2ca02c", width=0.55)
for bar, v in zip(bars, gen):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
            f"{v:.2f}", ha="center", fontsize=11, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([labels[b] for b in buckets])
ax.set_ylabel("Generation Speed (tokens/s)", fontsize=12)
ax.set_title("Gemma4-31B-Q8 on GB10 — Generation Speed by Prompt Length",
             fontsize=14, fontweight="bold")
ax.grid(True, alpha=0.3, axis="y")
ax.set_ylim(0, max(gen) * 1.3)
plt.tight_layout()
plt.savefig(os.path.join(HERE, "01_gb10_gen_speed.png"), dpi=140)
plt.close()

# ---------- Chart 2: Prompt processing speed ----------
fig, ax = plt.subplots(figsize=(10, 6))
pr = [gb["buckets"][b]["prompt_rate_mean"] for b in buckets]
bars = ax.bar(x, pr, color="#1f77b4", width=0.55)
for bar, v in zip(bars, pr):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
            f"{v:.0f}", ha="center", fontsize=11, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([labels[b] for b in buckets])
ax.set_ylabel("Prompt Eval Speed (tokens/s)", fontsize=12)
ax.set_title("Gemma4-31B-Q8 on GB10 — Prompt Processing Speed",
             fontsize=14, fontweight="bold")
ax.grid(True, alpha=0.3, axis="y")
ax.set_ylim(0, max(pr) * 1.2)
plt.tight_layout()
plt.savefig(os.path.join(HERE, "02_gb10_prompt_speed.png"), dpi=140)
plt.close()

# ---------- Chart 3: GB10 vs RTX PRO 6000 @ 200 W ----------
fig, axs = plt.subplots(1, 2, figsize=(14, 6))
width = 0.35

# (a) Generation speed
gb_gen = [gb["buckets"][b]["gen_rate_mean"] for b in buckets]
ref_gen = [ref["buckets"][b]["gen_rate_mean"] for b in buckets]
axs[0].bar(x - width/2, gb_gen, width, label="GB10", color="#2ca02c")
axs[0].bar(x + width/2, ref_gen, width, label="RTX PRO 6000 @ 200 W", color="#d62728")
axs[0].set_xticks(x)
axs[0].set_xticklabels([labels[b] for b in buckets], rotation=15)
axs[0].set_ylabel("Generation Speed (tokens/s)", fontsize=12)
axs[0].set_title("Generation Speed", fontsize=13, fontweight="bold")
axs[0].grid(True, alpha=0.3, axis="y")
axs[0].legend(fontsize=10)
for i, (g, r) in enumerate(zip(gb_gen, ref_gen)):
    axs[0].text(i - width/2, g + 0.3, f"{g:.2f}", ha="center", fontsize=9)
    axs[0].text(i + width/2, r + 0.3, f"{r:.2f}", ha="center", fontsize=9)

# (b) Prompt processing
gb_pr = [gb["buckets"][b]["prompt_rate_mean"] for b in buckets]
ref_pr = [ref["buckets"][b]["prompt_rate_mean"] for b in buckets]
axs[1].bar(x - width/2, gb_pr, width, label="GB10", color="#2ca02c")
axs[1].bar(x + width/2, ref_pr, width, label="RTX PRO 6000 @ 200 W", color="#d62728")
axs[1].set_xticks(x)
axs[1].set_xticklabels([labels[b] for b in buckets], rotation=15)
axs[1].set_ylabel("Prompt Eval Speed (tokens/s)", fontsize=12)
axs[1].set_title("Prompt Processing Speed", fontsize=13, fontweight="bold")
axs[1].grid(True, alpha=0.3, axis="y")
axs[1].legend(fontsize=10)

fig.suptitle("Gemma4-31B-Q8 — GB10 vs RTX PRO 6000 @ 200 W",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(HERE, "03_gb10_vs_rtx.png"), dpi=140)
plt.close()

# ---------- Chart 4: Ratio chart ----------
fig, ax = plt.subplots(figsize=(10, 6))
ratio_gen = [ref["buckets"][b]["gen_rate_mean"] / gb["buckets"][b]["gen_rate_mean"] for b in buckets]
ratio_pr = [ref["buckets"][b]["prompt_rate_mean"] / gb["buckets"][b]["prompt_rate_mean"] for b in buckets]
ax.bar(x - width/2, ratio_gen, width, label="Generation (RTX/GB10)", color="#ff7f0e")
ax.bar(x + width/2, ratio_pr, width, label="Prompt Eval (RTX/GB10)", color="#9467bd")
ax.axhline(y=1, color="gray", linestyle="--", linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels([labels[b] for b in buckets], rotation=15)
ax.set_ylabel("Speedup Ratio (RTX PRO 6000 @ 200 W / GB10)", fontsize=12)
ax.set_title("RTX PRO 6000 vs GB10 — Performance Ratio",
             fontsize=14, fontweight="bold")
ax.grid(True, alpha=0.3, axis="y")
ax.legend(fontsize=10)
for i, (g, p) in enumerate(zip(ratio_gen, ratio_pr)):
    ax.text(i - width/2, g + 0.05, f"{g:.2f}x", ha="center", fontsize=10, fontweight="bold")
    ax.text(i + width/2, p + 0.05, f"{p:.2f}x", ha="center", fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(HERE, "04_speedup_ratio.png"), dpi=140)
plt.close()

print("Generated 4 charts in", HERE)
