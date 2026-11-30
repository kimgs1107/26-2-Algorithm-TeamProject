# -*- coding: utf-8 -*-
"""러프 개념도 세트 (발표 슬라이드용 플레이스홀더 시각자료) """
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.lines import Line2D

fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
KFONT = "Noto Sans CJK KR"
plt.rcParams["font.family"] = KFONT
plt.rcParams["axes.unicode_minus"] = False

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#555555"
SURFACE = "#ffffff"
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
VIOLET = "#6a4ce2"
LIGHTGRID = "#e6e6e6"
OUT = "/home/claude/benchmark"


def new_fig(w=9, h=5):
    fig, ax = plt.subplots(figsize=(w, h), dpi=200)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    fig.patch.set_facecolor(SURFACE)
    return fig, ax


def box(ax, x, y, w, h, text, fc="#f2f6fc", ec=BLUE, fontsize=12, bold=True, textcolor=TEXT_PRIMARY, lw=1.8, rounding=0.06):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={rounding}",
                        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
            fontweight="bold" if bold else "normal", color=textcolor, zorder=3, linespacing=1.4)
    return p


def arrow(ax, x0, y0, x1, y1, color=TEXT_SECONDARY, lw=2.0, style="-|>"):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=16,
                         linewidth=lw, color=color, zorder=1)
    ax.add_patch(a)


def title(ax, w, h, text):
    ax.text(0.15, h - 0.35, text, ha="left", va="top", fontsize=15, fontweight="bold", color=TEXT_PRIMARY)


# ------------------------------------------------------------------
# 1. 문제 상황 (슬라이드 2) — 같은 결제, 카드마다 다른 혜택
# ------------------------------------------------------------------
fig, ax = new_fig(9, 5)
title(ax, 9, 5, "같은 결제, 카드마다 다른 혜택률")
box(ax, 0.6, 2.6, 2.0, 1.1, "결제\n외식 24,900원", fc="#fff7e8", ec=YELLOW, fontsize=12)
arrow(ax, 2.6, 3.15, 3.5, 3.9, color=TEXT_SECONDARY)
arrow(ax, 2.6, 3.15, 3.5, 2.4, color=TEXT_SECONDARY)
arrow(ax, 2.6, 3.15, 3.5, 0.9, color=TEXT_SECONDARY)
box(ax, 3.5, 3.55, 2.6, 0.9, "카드 A — 외식 3% 할인", fc="#f2f6fc", ec=BLUE, fontsize=11)
box(ax, 3.5, 2.05, 2.6, 0.9, "카드 B — 외식 7% 할인\n(전월실적 30만원↑)", fc="#eafaf3", ec=AQUA, fontsize=10.5)
box(ax, 3.5, 0.55, 2.6, 0.9, "카드 C — 이번달 한도 초과", fc="#fdeeee", ec="#d9534f", fontsize=11)
ax.text(6.4, 2.6, "→ 어떤 카드로 결제?\n매번 손으로 계산 어려움", ha="left", va="center",
        fontsize=12.5, color=TEXT_PRIMARY, fontweight="bold")
fig.savefig(f"{OUT}/diag1_problem.png", facecolor=SURFACE, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------
# 2. 문제 정의 & 목표 (슬라이드 3)
# ------------------------------------------------------------------
fig, ax = new_fig(9, 4.6)
title(ax, 9, 4.6, "문제 정의 → 목표")
box(ax, 0.5, 2.1, 2.3, 1.2, "보유 카드\n+ 한 달 결제내역", fc="#f2f6fc", ec=BLUE, fontsize=12)
arrow(ax, 2.8, 2.7, 3.7, 2.7)
box(ax, 3.7, 1.9, 2.4, 1.6, "조합 최적화\n(총혜택 최대화)", fc="#fff7e8", ec=YELLOW, fontsize=12.5)
arrow(ax, 6.1, 2.7, 7.0, 2.7)
box(ax, 7.0, 2.1, 1.9, 1.2, "배정결과\n+ 총혜택액", fc="#eafaf3", ec=AQUA, fontsize=12)
ax.text(4.9, 0.9, "그리디 · DP · 분기한정법 · 유전 알고리즘  (+ 완전탐색 = 정답 기준)",
        ha="center", va="center", fontsize=11.5, color=TEXT_SECONDARY)
fig.savefig(f"{OUT}/diag2_goal.png", facecolor=SURFACE, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------
# 3. 공통 알고리즘 I/O (슬라이드 4)
# ------------------------------------------------------------------
fig, ax = new_fig(9, 5)
title(ax, 9, 5, "공통 인터페이스: assign(transactions, cards, benefit_db)")
box(ax, 0.5, 3.2, 2.2, 0.9, "거래내역\ntransactions", fc="#f2f6fc", ec=BLUE, fontsize=11)
box(ax, 0.5, 2.1, 2.2, 0.9, "보유카드\ncards (고정 입력)", fc="#f2f6fc", ec=BLUE, fontsize=11)
box(ax, 0.5, 1.0, 2.2, 0.9, "혜택 DB\nbenefit_db", fc="#f2f6fc", ec=BLUE, fontsize=11)
arrow(ax, 2.7, 3.65, 3.6, 2.7)
arrow(ax, 2.7, 2.55, 3.6, 2.7)
arrow(ax, 2.7, 1.45, 3.6, 2.7)
box(ax, 3.6, 1.9, 2.3, 1.6, "4개 알고리즘\n(각자 독립 구현)\n+ 공통 전처리·채점", fc="#fff7e8", ec=YELLOW, fontsize=11.5)
arrow(ax, 5.9, 2.7, 6.8, 3.2)
arrow(ax, 5.9, 2.7, 6.8, 2.2)
box(ax, 6.8, 2.9, 2.0, 0.8, "배정결과", fc="#eafaf3", ec=AQUA, fontsize=11)
box(ax, 6.8, 1.9, 2.0, 0.8, "총혜택액", fc="#eafaf3", ec=AQUA, fontsize=11)
ax.text(4.75, 0.9, "네 명이 독립적으로 구현해도 입출력·전처리·채점 기준이 같아 결과를 그대로 비교 가능",
        ha="center", va="center", fontsize=10.5, color=TEXT_SECONDARY)
fig.savefig(f"{OUT}/diag3_io.png", facecolor=SURFACE, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------
# 4. 사용 데이터 요약 (슬라이드 5-1)
# ------------------------------------------------------------------
fig, ax = new_fig(9, 4.6)
title(ax, 9, 4.6, "사용 데이터 요약")
box(ax, 0.5, 2.6, 2.6, 1.3, "실제 데이터\n카카오뱅크 93건\n(2026.09–11)", fc="#f2f6fc", ec=BLUE, fontsize=11.5)
box(ax, 3.3, 2.6, 2.6, 1.3, "합성 데이터\n경기데이터드림 기반\n100건 · 1000건", fc="#eafaf3", ec=AQUA, fontsize=11.5)
box(ax, 6.1, 2.6, 2.4, 1.3, "카드 혜택 DB\n체크·신용 8종\n업종별 할인율·한도", fc="#fff7e8", ec=YELLOW, fontsize=11.5)
ax.text(4.75, 1.3, "결제내역 × 카드 혜택 DB → 벤치마킹 실험 입력", ha="center", va="center",
        fontsize=11.5, color=TEXT_SECONDARY, fontweight="bold")
fig.savefig(f"{OUT}/diag4_data.png", facecolor=SURFACE, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------
# 5. 카드 보유 조합 샘플링 (슬라이드 5-2, 피드백 반영)
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 4.8), dpi=200)
ks = [2, 3, 4, 5, 6, 7, 8]
possible = {2: 28, 3: 56, 4: 70, 5: 56, 6: 28, 7: 8, 8: 1}
counts = [20, 20, 20, 10, 5, 1, 1]
colors = [BLUE, BLUE, BLUE, AQUA, AQUA, AQUA, ORANGE]
bars = ax.bar([str(k) for k in ks], counts, color=colors, zorder=3, width=0.6)
for k, c in zip(ks, counts):
    label = f"{c}개\n(전체 {possible[k]}개 중)" if c < possible[k] else f"{c}개\n(전체)"
    ax.annotate(label, (str(k), c), textcoords="offset points", xytext=(0, 6),
                ha="center", fontsize=9.5, fontweight="bold", color=TEXT_PRIMARY, linespacing=1.3)
ax.set_facecolor(SURFACE)
ax.grid(axis="y", color=LIGHTGRID, zorder=0)
ax.set_axisbelow(True)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.set_xlabel("보유 카드 수 (k)", fontsize=12, color=TEXT_SECONDARY)
ax.set_ylabel("실험 조합 수", fontsize=12, color=TEXT_SECONDARY)
ax.set_title("2~4장은 동일하게 20개씩, 그 이상은 참고용으로 적게 — 총 77개 조합", fontsize=13.5,
             fontweight="bold", color=TEXT_PRIMARY, loc="left", pad=12)
ax.set_ylim(0, 27)
fig.tight_layout()
fig.savefig(f"{OUT}/diag5_sampling.png", facecolor=SURFACE)
plt.close(fig)

# ------------------------------------------------------------------
# 6. 알고리즘 5개 개념도 (슬라이드 6)
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 5, figsize=(16, 3.6), dpi=200)
fig.patch.set_facecolor(SURFACE)
names = ["그리디", "동적계획법", "분기한정법", "유전 알고리즘", "완전탐색"]
colors5 = [BLUE, ORANGE, AQUA, YELLOW, VIOLET]

ax = axes[0]
ax.set_xlim(0, 4); ax.set_ylim(0, 4); ax.axis("off")
for i in range(3):
    ax.add_patch(Circle((0.7 + i * 1.3, 2), 0.42, facecolor="#f2f6fc", edgecolor=BLUE, linewidth=1.6, zorder=2))
    ax.annotate("", xy=(0.7 + i * 1.3 + 0.42, 2), xytext=(0.7 + i * 1.3 - 0.42 if i else 0, 2),
                arrowprops=dict(arrowstyle="-|>", color=TEXT_SECONDARY, lw=1.6)) if i else None
for i in range(2):
    ax.annotate("", xy=(0.7 + (i + 1) * 1.3 - 0.42, 2), xytext=(0.7 + i * 1.3 + 0.42, 2),
                arrowprops=dict(arrowstyle="-|>", color=TEXT_SECONDARY, lw=1.6))
ax.text(2, 0.9, "매 순간 최선만 선택", ha="center", fontsize=10.5, color=TEXT_SECONDARY)

ax = axes[1]
ax.set_xlim(0, 4); ax.set_ylim(0, 4); ax.axis("off")
box(ax, 0.3, 2.2, 1.5, 1.0, "상태\n(잔여한도,\n전월실적)", fc="#fff2ea", ec=ORANGE, fontsize=8.5)
arrow(ax, 1.9, 2.7, 2.5, 2.7, color=TEXT_SECONDARY)
box(ax, 2.5, 2.2, 1.3, 1.0, "압축 저장", fc="#fff2ea", ec=ORANGE, fontsize=9)
ax.text(2, 0.9, "상태를 압축해 재사용", ha="center", fontsize=10.5, color=TEXT_SECONDARY)

ax = axes[2]
ax.set_xlim(0, 4); ax.set_ylim(0, 4); ax.axis("off")
box(ax, 1.6, 2.9, 0.9, 0.6, "root", fc="#eafaf3", ec=AQUA, fontsize=9)
box(ax, 0.5, 1.7, 0.9, 0.6, "분기", fc="#eafaf3", ec=AQUA, fontsize=9)
box(ax, 2.7, 1.7, 0.9, 0.6, "분기\n(제거)", fc="#fdeeee", ec="#d9534f", fontsize=8)
arrow(ax, 1.85, 2.9, 1.1, 2.3, color=TEXT_SECONDARY)
arrow(ax, 2.35, 2.9, 3.0, 2.3, color=TEXT_SECONDARY)
ax.text(3.4, 2.0, "X", ha="center", va="center", fontsize=15, color="#d9534f", fontweight="bold")
ax.text(2, 0.9, "상한으로 가지치기", ha="center", fontsize=10.5, color=TEXT_SECONDARY)

ax = axes[3]
ax.set_xlim(0, 4); ax.set_ylim(0, 4); ax.axis("off")
import numpy as np
t = np.linspace(0, 2 * np.pi, 200)
ax.plot(2 + 1.1 * np.cos(t), 2.3 + 1.1 * np.sin(t), color=YELLOW, linewidth=2)
for ang, lbl in zip([90, 210, 330], ["선택", "교차", "돌연변이"]):
    rx, ry = 2 + 1.1 * np.cos(np.radians(ang)), 2.3 + 1.1 * np.sin(np.radians(ang))
    ax.add_patch(Circle((rx, ry), 0.3, facecolor="#fffaf0", edgecolor=YELLOW, linewidth=1.6, zorder=2))
    ax.text(rx, ry, lbl, ha="center", va="center", fontsize=8, color=TEXT_PRIMARY)
ax.text(2, 0.5, "세대 반복 → 해 개선", ha="center", fontsize=10.5, color=TEXT_SECONDARY)

ax = axes[4]
ax.set_xlim(0, 4); ax.set_ylim(0, 4); ax.axis("off")
box(ax, 1.6, 3.0, 0.8, 0.5, "", fc="#f2edfb", ec=VIOLET, fontsize=8)
for x0 in [0.5, 1.6, 2.7]:
    box(ax, x0, 1.9, 0.8, 0.5, "", fc="#f2edfb", ec=VIOLET, fontsize=8)
    arrow(ax, 2.0, 3.0, x0 + 0.4, 2.4, color=TEXT_SECONDARY, lw=1.2)
    for x1 in [x0 - 0.2, x0 + 1.0]:
        if 0 <= x1 <= 4:
            box(ax, x1, 0.8, 0.6, 0.45, "", fc="#f2edfb", ec=VIOLET, fontsize=7)
            arrow(ax, x0 + 0.4, 1.9, x1 + 0.3, 1.25, color=TEXT_SECONDARY, lw=1.0)
ax.text(2, 0.1, "모든 경우의 수 전수 탐색", ha="center", fontsize=10.5, color=TEXT_SECONDARY)

for ax, name, c in zip(axes, names, colors5):
    ax.set_title(name, fontsize=13, fontweight="bold", color=c, pad=6)
fig.suptitle("알고리즘 5종 핵심 아이디어", fontsize=15, fontweight="bold", color=TEXT_PRIMARY, x=0.13, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(f"{OUT}/diag6_algorithms.png", facecolor=SURFACE)
plt.close(fig)

# ------------------------------------------------------------------
# 7. 평가지표 설명 (슬라이드 7, NEW)
# ------------------------------------------------------------------
fig, ax = new_fig(9.5, 4.6)
title(ax, 9.5, 4.6, "평가지표 3가지")
cols = [(0.4, BLUE, "정확도", "조합별 4개 알고리즘 중\n최고값 대비 달성 비율 (%)"),
        (3.5, AQUA, "실행시간", "성공한 경우만 평균\n(ms, 로그축)"),
        (6.6, ORANGE, "실패율", "DP·분기한정법의\n계산량 안전장치 발동 비율 (%)")]
for x, c, name, desc in cols:
    box(ax, x, 1.5, 2.6, 2.4, f"{name}\n\n{desc}", fc="#ffffff", ec=c, fontsize=11.5, textcolor=TEXT_PRIMARY)
fig.savefig(f"{OUT}/diag7_metrics.png", facecolor=SURFACE, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------
# 8. 결론 매트릭스 (슬라이드 11)
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 6.5), dpi=200)
ax.set_facecolor(SURFACE)
ax.axhline(50, color=LIGHTGRID, linewidth=1.4, zorder=1)
ax.axvline(50, color=LIGHTGRID, linewidth=1.4, zorder=1)
pts = {
    "그리디": (85, 25, BLUE),
    "DP": (12, 92, ORANGE),
    "분기한정법": (30, 98, AQUA),
    "유전 알고리즘": (88, 99, YELLOW),
    "완전탐색": (10, 108, VIOLET),
}
label_dx = {"그리디": 0, "DP": -14, "분기한정법": 14, "유전 알고리즘": 0, "완전탐색": 16}
label_dy = {"그리디": 10, "DP": -4, "분기한정법": 10, "유전 알고리즘": -20, "완전탐색": 0}
label_ha = {"그리디": "center", "DP": "right", "분기한정법": "left", "유전 알고리즘": "center", "완전탐색": "left"}
for name, (x, y, c) in pts.items():
    ax.scatter([x], [y], s=260, color=c, edgecolors=SURFACE, linewidths=1.5, zorder=3)
    ax.annotate(name, (x, y), textcoords="offset points", xytext=(label_dx[name], label_dy[name]),
                ha=label_ha[name], fontsize=11.5, fontweight="bold", color=TEXT_PRIMARY, zorder=4)
ax.set_xlim(0, 105); ax.set_ylim(0, 118)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.set_xlabel("확장성 (카드 수 · 거래 건수 증가에 강함) →", fontsize=11.5, color=TEXT_SECONDARY)
ax.text(1, 116, "정확도 ↑", ha="left", va="center", fontsize=11.5, color=TEXT_SECONDARY)
ax.set_title("결론: 유전 알고리즘 = 정확도 + 확장성 모두 확보", fontsize=14, fontweight="bold",
             color=TEXT_PRIMARY, loc="left", pad=14)
ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(f"{OUT}/diag8_conclusion.png", facecolor=SURFACE)
plt.close(fig)

print("all diagrams written")
