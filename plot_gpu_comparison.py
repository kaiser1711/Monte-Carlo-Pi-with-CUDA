"""
plot_gpu_comparison.py
──────────────────────
Pure plotting script — no compilation needed.
Both the Tesla T4 (AWS g4dn) and NVIDIA A10G (AWS g5) results are hardcoded
from benchmark runs so the chart can be reproduced on any machine.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Hardcoded T4 results (AWS g4dn instance) ──────────────────────────────────
T4_DATA = {
    1:  0.030450,
    2:  0.270819,
    3:  243.518172,
    4:  254.474742,
    5:  0.673425,
    6:  161.774464,
    7:  308.076478,
    8:  495.049505,
    9:  486.734813,
    10: 500.653318,
    11: 547.905625,
    12: 249.929829,
}

# ── Hardcoded A10G results (AWS g5 instance) ──────────────────────────────────
A10G_DATA = {
    1:  0.000700,
    2:  0.764694,
    3:  45.649327,
    4:  506.778074,
    5:  3.115279,
    6:  332.871012,
    7:  636.604775,
    8:  1315.504930,
    9:  1265.288386,
    10: 1316.655130,
    11: 1329.050261,
    12: 104.272738,
}

# ── Human-readable labels ─────────────────────────────────────────────────────
VERSION_LABELS = {
    1:  "v1 — Naive (single thread)",
    2:  "v2 — Parallel blocks",
    3:  "v3 — Threads per block",
    4:  "v4 — Warp shuffle reduction",
    5:  "v5 — Atomic",
    6:  "v6 — Philox float4",
    7:  "v7 — xorshift32",
    8:  "v8 — LCG",
    9:  "v9 — Cooperative groups",
    10: "v10 — LCG multistream (ILP)",
    11: "v11 — I2F-free float conversion",
    12: "v12 — NVIDIA sample style",
}

# ── Build DataFrame from hardcoded data ──────────────────────────────────────
versions = sorted(T4_DATA.keys())
df = pd.DataFrame({
    "Version":  versions,
    "T4 (ns)":  [T4_DATA[v] for v in versions],
    "A10G (ns)": [A10G_DATA.get(v, float("nan")) for v in versions],
})

print(df[["Version", "T4 (ns)", "A10G (ns)"]].to_string(index=False))

# ── FPGA reference ────────────────────────────────────────────────────────────
FPGA_LABEL = "FPGA (arXiv:2109.14801)"
FPGA_PERF  = 2800 / 8   # 350 samples/ns

# ── Build ordered label / data lists ─────────────────────────────────────────
labels   = [VERSION_LABELS.get(v, f"v{v}") for v in df["Version"]]
t4_perf  = list(df["T4 (ns)"])
a10g_perf = list(df["A10G (ns)"])   # may contain NaN

# Colour helpers
def t4_color(v):
    if v == 5:  return "#C44E52"   # red  — atomic regression
    if v == 12: return "#FF7F0E"   # orange — NVIDIA style
    return "#2166AC"               # dark blue — normal T4

def a10g_color(v):
    if v == 5:  return "#f4a0a0"   # light red
    if v == 12: return "#ffd0a0"   # light orange
    return "#92C5DE"               # light blue — normal A10G

# ── Performance chart ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 7))

BG = 0.55   # height of A10G (background) bar
FG = 0.35   # height of T4  (foreground) bar

y_positions = list(range(len(labels)))

for i, (v, label, t4, a10g) in enumerate(zip(df["Version"], labels, t4_perf, a10g_perf)):
    y = y_positions[i]

    # A10G bar (background, wider strip)
    if pd.notna(a10g):
        ax.barh(y, a10g, height=BG, color=a10g_color(v), edgecolor="white",
                align="center", zorder=2)

    # T4 bar (foreground, narrower)
    ax.barh(y, t4, height=FG, color=t4_color(v), edgecolor="white",
            align="center", zorder=3)

    # Annotations: T4 value inside/at end of T4 bar, A10G value further right
    ax.text(t4 * 1.06, y, f"{t4:.3g}", va="center", ha="left",
            fontsize=9, color=t4_color(v), fontweight="bold")
    if pd.notna(a10g) and a10g > t4 * 1.05:
        ax.text(a10g * 1.06, y + 0.13, f"{a10g:.3g}", va="center", ha="left",
                fontsize=8.5, color="#1a669a", style="italic")

# FPGA separator + bar
ax.axhline(y=len(labels) - 0.5, color="#aaa", linewidth=0.8, linestyle="--")
y_fpga = len(labels)
ax.barh(y_fpga, FPGA_PERF, height=BG, color="#2ca02c", edgecolor="white",
        align="center", zorder=2)
ax.text(FPGA_PERF * 1.06, y_fpga, f"{FPGA_PERF:.3g}", va="center", ha="left",
        fontsize=9, color="#2ca02c", fontweight="bold")

all_labels = labels + [FPGA_LABEL]
ax.set_yticks(list(y_positions) + [y_fpga])
ax.set_yticklabels(all_labels, fontsize=11)

ax.set_xscale("log")
ax.set_xlabel("Samples per ns (log scale)", fontsize=13)
ax.set_title("Monte Carlo π — Throughput: Tesla T4 vs NVIDIA A10G", fontsize=15, fontweight="bold")
ax.invert_yaxis()
ax.xaxis.grid(True, linestyle="--", alpha=0.6)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)

# Legend
legend_handles = [
    mpatches.Patch(color="#2166AC", label="NVIDIA Tesla T4"),
    mpatches.Patch(color="#92C5DE", label="NVIDIA A10G"),
    mpatches.Patch(color="#FF7F0E", label="v12 — NVIDIA sample style (T4)"),
    mpatches.Patch(color="#ffd0a0", label="v12 — NVIDIA sample style (A10G)"),
    mpatches.Patch(color="#2ca02c", label="Xilinx UltraScale+ VU9P"),
]
ax.legend(handles=legend_handles, loc="best", fontsize=10, framealpha=0.9)

plt.tight_layout()
plt.savefig("performance_chart_comparison.jpg", dpi=300, bbox_inches="tight")
print("Saved performance_chart_comparison.jpg")
