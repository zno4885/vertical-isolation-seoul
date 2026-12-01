"""visualize.py - 분석 결과를 그림(PNG)으로 저장하는 단계."""
import matplotlib
matplotlib.use("Agg")                       # 화면 창 없이 파일로만 저장한다
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from . import config

BLUE, ORANGE, GRAY, INK, SUB = "#257de0", "#f47230", "#b8b8b8", "#191919", "#666666"


def set_korean_font():
    """운영체제에 설치된 한글 글꼴을 찾아 설정한다. 못 찾으면 경고만 하고 계속 진행한다."""
    candidates = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "Noto Sans CJK JP"]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.family"] = name
            break
    else:
        print("[경고] 한글 글꼴을 찾지 못해 그림의 한글이 깨질 수 있습니다.")
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GRAY, "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB,
                         "text.color": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, name):
    path = config.OUT_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path


def label_points(ax, x, y, names):
    for xi, yi, name in zip(x, y, names):
        ax.annotate(name, (xi, yi), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=SUB)


def fig_stair_share(gu):
    """그림 1: 자치구별 계단 세대 비율(막대)."""
    g = gu.sort_values("계단세대비율")
    seoul = g["계단세대수"].sum() / g["주거세대수"].sum()
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    ax.barh(g["자치구"], g["계단세대비율"] * 100, color=BLUE, height=0.7)
    ax.axvline(seoul * 100, color=INK, lw=1, ls="--")
    ax.text(seoul * 100 + 0.2, -0.2, f"서울 전체 {seoul:.1%}", fontsize=8.5, va="center")
    for name, v in zip(g["자치구"], g["계단세대비율"] * 100):
        ax.text(v + 0.15, name, f"{v:.1f}", va="center", fontsize=8, color=SUB)
    ax.set_xlabel("주거 세대 중 계단 세대 비율 (%)")
    ax.set_title("승강기 없는 3~5층 건물의 3층 이상 세대 비율")
    ax.tick_params(left=False)
    return save(fig, "fig1_stair_share_by_gu.png")


def fig_aging_vs_stair(gu, r, p):
    """그림 2: 고령화율과 계단 세대 비율의 관계(가설 1)."""
    fig, ax = plt.subplots(figsize=(6.4, 5))
    x, y = gu["고령화율"] * 100, gu["계단세대비율"] * 100
    ax.scatter(x, y, s=gu["추정고립노인65"] / 60, color=BLUE, alpha=0.75, edgecolor="white", linewidth=1.5)
    label_points(ax, x, y, gu["자치구"])
    ax.set_xlabel("고령화율: 65세 이상 인구 비율 (%)")
    ax.set_ylabel("계단 세대 비율 (%)")
    ax.set_title(f"고령화율이 높다고 계단 세대가 많지는 않다 (r = {r:.2f}, p = {p:.2f})")
    ax.text(0.99, 0.02, "원의 크기 = 추정 고립 노인 수", transform=ax.transAxes, ha="right", fontsize=8, color=SUB)
    ax.grid(color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    return save(fig, "fig2_aging_vs_stair.png")


def fig_supply_vs_need(gu, h2):
    """그림 3: 필요와 공급의 관계. 왼쪽은 공공 방문건수, 오른쪽은 본인 신청형 방문요양(가설 2)."""
    rel = h2["관계표"].set_index("관계")
    panels = [("추정고립노인65", "방문건수", "방문건수 ~ 추정고립노인", "보건소 방문건강관리 방문건수 (건)", BLUE),
              ("추정고립노인65", "방문요양이용인원", "방문요양이용인원 ~ 추정고립노인", "방문요양 이용 인원 (명)", ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, (xc, yc, key, ylabel, color) in zip(axes, panels):
        x, y = gu[xc], gu[yc]
        # 점선: 필요에 정확히 비례해 배분했다면 놓였을 자리
        xs = np.array([0, x.max() * 1.05])
        ax.plot(xs, xs * y.sum() / x.sum(), color=GRAY, ls="--", lw=1.2, label="필요에 비례한 배분")
        ax.scatter(x, y, s=42, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        label_points(ax, x, y, gu["자치구"])
        ax.set_xlim(0, x.max() * 1.08)
        ax.set_ylim(0, y.max() * 1.12)
        ax.set_xlabel("추정 고립 노인 수 (명)")
        ax.set_ylabel(ylabel)
        p_value = rel.loc[key, "순열검정p"]
        p_text = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.2f}"
        ax.set_title(f"{yc}: r = {rel.loc[key, '피어슨r']:.2f} ({p_text})")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        ax.grid(color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
    fig.suptitle("공공 방문은 필요를 따라가지 않고, 본인이 신청하는 방문요양은 따라간다",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return save(fig, "fig3_supply_vs_need.png")


def fig_gap(gu):
    """그림 4: 추정 고립 노인 1인당 방문건수(방문 서비스 격차 지표)."""
    g = gu.sort_values("고립노인1인당방문건수", ascending=False)
    seoul = g["방문건수"].sum() / g["추정고립노인65"].sum()
    low = g["방문부족구"]
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    ax.barh(g["자치구"], g["고립노인1인당방문건수"], color=np.where(low, ORANGE, GRAY), height=0.7)
    ax.axvline(seoul, color=INK, lw=1, ls="--")
    ax.text(seoul + 0.15, len(g) - 0.4, f"서울 전체 {seoul:.1f}건", fontsize=8.5, va="center")
    for name, v in zip(g["자치구"], g["고립노인1인당방문건수"]):
        ax.text(v + 0.1, name, f"{v:.1f}", va="center", fontsize=8, color=SUB)
    ax.set_xlabel("추정 고립 노인 1인당 연간 방문건수 (건)")
    ax.set_title("방문 서비스 격차: 주황색은 하위 3분의 1(방문 부족 구)")
    ax.tick_params(left=False)
    return save(fig, "fig4_visit_gap_by_gu.png")


def fig_priority(efficiency):
    """그림 5: 같은 방문 예산으로 만나는 고립 노인 비율 비교(우선순위 방식별)."""
    e = efficiency
    x = np.arange(len(e))
    w = 0.26
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    series = [("균등 배분", GRAY), ("노인 수 순", ORANGE), ("고립지수 순(제안)", BLUE)]
    for i, (col, color) in enumerate(series):
        bars = ax.bar(x + (i - 1) * w, e[col] * 100, w - 0.03, color=color, label=col)
        for rect, v in zip(bars, e[col] * 100):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.6, f"{v:.0f}", ha="center", fontsize=8, color=SUB)
    ax.set_xticks(x)
    ax.set_xticklabels([f"노인의 {b:.0%} 방문" for b in e["방문 예산(전체 노인 대비)"]])
    ax.set_ylabel("만나게 되는 추정 고립 노인 비율 (%)")
    ax.set_title("같은 방문 인력으로 고립 노인을 더 많이 만나는 순서")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    return save(fig, "fig5_priority_efficiency.png")


def fig_simulation(runs):
    """그림 6: 시뮬레이션 1,000번의 결과. 왼쪽은 방문건수 탄력성의 분포, 오른쪽은 방문 순서별 효과."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.hist(runs["방문건수 탄력성"], bins=30, color=BLUE, edgecolor="white", linewidth=0.8)
    ax.axvline(1, color=INK, lw=1.2, ls="--")
    ax.text(0.985, ax.get_ylim()[1] * 0.93, "비례 배분 = 1", ha="right", fontsize=9)
    ax.set_xlim(-0.05, 1.1)
    ax.set_xlabel("방문건수 탄력성")
    ax.set_ylabel("시뮬레이션 횟수")
    ax.set_title(f"방문건수 탄력성: {len(runs):,}번 모두 1보다 작다" if (runs["방문건수 탄력성"] < 1).all()
                 else "방문건수 탄력성의 분포")
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)

    ax = axes[1]
    x = runs["서울전체경향(승산비)"]
    ax.scatter(x, runs["노인수순 배수"], s=9, color=ORANGE, alpha=0.5, label="노인 수 순")
    ax.scatter(x, runs["고립지수순 배수"], s=9, color=BLUE, alpha=0.5, label="고립지수 순(제안)")
    ax.axhline(1, color=INK, lw=1.2, ls="--")
    ax.text(x.max(), 0.45, "점선: 균등 배분 = 1", ha="right", fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.7, 1, 1.4, 2])
    ax.set_xticklabels(["0.5배", "0.7배", "1배", "1.4배", "2배"])
    ax.minorticks_off()
    ax.set_ylim(0, None)
    ax.set_xlabel("가상 상황: 노인이 계단 세대에 살 승산 (일반 세대 대비)")
    ax.set_ylabel("균등 배분 대비 만나는 고립 노인 (배)")
    ax.set_title("노인의 10%를 방문할 때 순서별 효과")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", markerscale=2)
    ax.grid(color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return save(fig, "fig6_simulation.png")


def make_all(gu, h1, h2, efficiency, sim_runs):
    set_korean_font()
    rel = h1["관계표"].iloc[0]
    return [fig_stair_share(gu), fig_aging_vs_stair(gu, rel["피어슨r"], rel["순열검정p"]),
            fig_supply_vs_need(gu, h2), fig_gap(gu), fig_priority(efficiency), fig_simulation(sim_runs)]
