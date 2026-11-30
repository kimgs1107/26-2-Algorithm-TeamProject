import json
import csv
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from adjustText import adjust_text

# ---- Korean font ----
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
KFONT = "Noto Sans CJK KR"
print("using font:", KFONT)
plt.rcParams["font.family"] = KFONT
plt.rcParams["axes.unicode_minus"] = False

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"

COLOR = {
    "Greedy": "#257de0",
    "DP": "#f47230",
    "BranchBound": "#00b894",
    "GA": "#f2a600",
}
LABEL_KR = {
    "Greedy": "그리디",
    "DP": "DP",
    "BranchBound": "분기한정법",
    "GA": "유전 알고리즘",
}
ORDER = ["Greedy", "DP", "BranchBound", "GA"]

rows = []
with open("/home/claude/benchmark/summary.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        rows.append(r)

ks = sorted(set(int(r["k"]) for r in rows))
data = defaultdict(dict)
for r in rows:
    data[r["algo"]][int(r["k"])] = r

def style_ax(ax, ylabel, title):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=10)
    ax.set_xlabel("보유 카드 수 (k)", color=TEXT_SECONDARY, fontsize=11)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=11)
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=14, fontweight="bold", pad=14, loc="left")

# ---------------------------------------------------------------
# Chart 1: Accuracy vs k
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
texts = []
for algo in ORDER:
    xs, ys = [], []
    for k in ks:
        r = data[algo].get(k)
        if r and r["avg_accuracy_pct"]:
            xs.append(k)
            ys.append(float(r["avg_accuracy_pct"]))
    if not xs:
        continue
    ax.plot(xs, ys, color=COLOR[algo], linewidth=2, marker="o", markersize=7,
            markerfacecolor=COLOR[algo], markeredgecolor=SURFACE, markeredgewidth=1.5,
            label=LABEL_KR[algo], zorder=3)
    texts.append(ax.text(xs[-1], ys[-1], f"{ys[-1]:.0f}%", fontsize=9.5,
                          color=TEXT_PRIMARY, fontweight="bold", zorder=4))
style_ax(ax, "정확도 (%, 해당 조합 내 최고값 대비)", "카드 수에 따른 알고리즘별 정확도")
ax.set_ylim(70, 103)
ax.set_xticks(ks)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=10, borderaxespad=0)
adjust_text(texts, ax=ax, only_move={"text": "y"},
            arrowprops=dict(arrowstyle="-", color=TEXT_SECONDARY, lw=0.8))
fig.savefig("/home/claude/benchmark/chart1_accuracy.png", facecolor=SURFACE, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------
# Chart 2: runtime (log) vs k — success-only avg ms
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
texts = []
for algo in ORDER:
    xs, ys = [], []
    for k in ks:
        r = data[algo].get(k)
        if r and r["avg_ms_success_only"]:
            xs.append(k)
            ys.append(float(r["avg_ms_success_only"]))
    if not xs:
        continue
    ax.plot(xs, ys, color=COLOR[algo], linewidth=2, marker="o", markersize=7,
            markerfacecolor=COLOR[algo], markeredgecolor=SURFACE, markeredgewidth=1.5,
            label=LABEL_KR[algo], zorder=3)
    lbl = f"{ys[-1]:,.0f}ms" if ys[-1] >= 10 else f"{ys[-1]:.2f}ms"
    texts.append(ax.text(xs[-1], ys[-1], lbl, fontsize=9.5, color=TEXT_PRIMARY,
                          fontweight="bold", zorder=4))
ax.set_yscale("log")
style_ax(ax, "평균 실행시간 (ms, 로그축, 성공한 경우만)", "카드 수에 따른 알고리즘별 실행시간")
ax.set_xticks(ks)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=10, borderaxespad=0)
adjust_text(texts, ax=ax, only_move={"text": "y"},
            arrowprops=dict(arrowstyle="-", color=TEXT_SECONDARY, lw=0.8))
fig.savefig("/home/claude/benchmark/chart2_runtime.png", facecolor=SURFACE, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------
# Chart 3: failure rate vs k (DP, BranchBound only)
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
width = 0.35
x = range(len(ks))
for i, algo in enumerate(["DP", "BranchBound"]):
    vals = []
    for k in ks:
        r = data[algo].get(k)
        fail_pct = 100 - float(r["success_rate_pct"]) if r else 0
        vals.append(fail_pct)
    offset = (i - 0.5) * width
    bars = ax.bar([xi + offset for xi in x], vals, width=width, color=COLOR[algo],
                  label=LABEL_KR[algo], zorder=3)
    for xi, v in zip(x, vals):
        if v > 0:
            ax.annotate(f"{v:.0f}%", (xi + offset, v), textcoords="offset points",
                        xytext=(0, 4), ha="center", fontsize=9, color=TEXT_PRIMARY)
style_ax(ax, "안전장치(상태/노드 수 초과) 발동 비율 (%)", "카드 수에 따른 DP·분기한정법 실패율")
ax.set_xticks(list(x))
ax.set_xticklabels([str(k) for k in ks])
ax.set_ylim(0, 115)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=10, borderaxespad=0)
fig.savefig("/home/claude/benchmark/chart3_failrate.png", facecolor=SURFACE, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------
# Chart 4: accuracy vs runtime scatter (trade-off), log-x
# ---------------------------------------------------------------
SCATTER_COLOR = {
    "Greedy": "#257de0",
    "DP": "#f47230",
    "BranchBound": "#00b894",
    "GA": "#6a4ce2",
}
MARKER = {"Greedy": "o", "DP": "s", "BranchBound": "^", "GA": "*"}
MSIZE = {"Greedy": 9, "DP": 9, "BranchBound": 9, "GA": 14}

fig, ax = plt.subplots(figsize=(9, 6), dpi=200)
texts = []
for algo in ORDER:
    xs, ys, ks_lbl = [], [], []
    for k in ks:
        r = data[algo].get(k)
        if r and r["avg_ms_success_only"] and r["avg_accuracy_pct"]:
            xs.append(float(r["avg_ms_success_only"]))
            ys.append(float(r["avg_accuracy_pct"]))
            ks_lbl.append(k)
    if not xs:
        continue
    ax.scatter(xs, ys, s=MSIZE[algo] ** 2, c=SCATTER_COLOR[algo], marker=MARKER[algo],
               edgecolors=SURFACE, linewidths=1.2, label=LABEL_KR[algo], zorder=3)
    # label only the first and last k per series to avoid collisions in dense clusters
    for idx in sorted(set([0, len(xs) - 1])):
        xx, yy, kk = xs[idx], ys[idx], ks_lbl[idx]
        texts.append(ax.text(xx, yy, f"k={kk}", fontsize=8.5, color=TEXT_SECONDARY, zorder=4))
ax.set_xscale("log")
style_ax(ax, "정확도 (%)", "정확도-실행시간 트레이드오프 (점 = 카드 수 k)")
ax.set_xlabel("평균 실행시간 (ms, 로그축, 성공한 경우만)", color=TEXT_SECONDARY, fontsize=11)
ax.set_ylim(74, 104)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=10, borderaxespad=0)
adjust_text(texts, ax=ax,
            arrowprops=dict(arrowstyle="-", color=TEXT_SECONDARY, lw=0.8),
            expand=(1.6, 2.0))
fig.savefig("/home/claude/benchmark/chart4_tradeoff.png", facecolor=SURFACE, bbox_inches="tight")
plt.close(fig)

print("done")
