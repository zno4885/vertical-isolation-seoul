"""analysis.py - 가설 검증에 쓰는 통계 함수와 가설별 분석 (문제해결 방법).

자치구는 25개뿐이라 정규분포를 가정하는 검정 대신,
자료를 직접 섞거나 다시 뽑는 방법(순열검정, 부트스트랩)을 numpy로 구현했다.
"""
import numpy as np
import pandas as pd

from . import config


# ------------------------------------------------------------------ 기본 통계 함수
def pearson(x, y):
    """피어슨 상관계수 r."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    """스피어만 순위상관: 값을 순위로 바꾼 뒤 피어슨 상관을 구한다(극단값에 덜 흔들린다)."""
    return pearson(pd.Series(x).rank(), pd.Series(y).rank())


def permutation_pvalue(x, y, n=config.N_RESAMPLE, seed=config.RANDOM_SEED):
    """순열검정 p값: 'x와 y가 아무 관계가 없다면 이 정도 상관이 우연히 나올 확률'.

    y의 순서를 무작위로 n번 섞어 상관계수를 다시 구하고,
    실제 상관보다 절댓값이 크거나 같은 경우의 비율을 센다.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    observed = abs(pearson(x, y))
    # 무작위 실수를 뽑아 크기순으로 줄 세운 순서(argsort)를 섞는 순서로 쓴다.
    # numpy 버전이 달라도 같은 씨앗이면 같은 결과가 나오는 방식이다.
    order = rng.random((n, len(y))).argsort(axis=1)
    shuffled = y[order]                                          # n행 각각이 y를 섞은 것
    xc = (x - x.mean()) / x.std()
    yc = (shuffled - shuffled.mean(axis=1, keepdims=True)) / shuffled.std(axis=1, keepdims=True)
    r = (yc * xc).mean(axis=1)
    return float((np.sum(np.abs(r) >= observed - 1e-12) + 1) / (n + 1))


def slope(x, y):
    """최소제곱 직선 y = a + b x 의 기울기 b."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.cov(x, y, bias=True)[0, 1] / np.var(x))


def loglog_elasticity(need, supply, n=config.N_RESAMPLE, seed=config.RANDOM_SEED):
    """탄력성 b: log(공급) = a + b log(필요). '필요가 1% 많은 구는 공급이 b% 많다'.

    b = 1 이면 필요에 비례해 배분된 것이고, b = 0 이면 필요와 무관하게 배분된 것이다.
    b < 1 이면 필요가 큰 구일수록 1인당 공급이 줄어든다(가설 2).
    비율(공급/필요)을 다시 필요와 비교하면 분모가 겹쳐 상관이 저절로 음수가 되는 문제가 있어,
    비율 대신 이 기울기로 판단한다.
    95% 신뢰구간은 25개 자치구를 복원추출로 n번 다시 뽑는 부트스트랩으로 구한다.
    """
    lx, ly = np.log(np.asarray(need, float)), np.log(np.asarray(supply, float))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(lx), size=(n, len(lx)))
    bx, by = lx[idx], ly[idx]
    bxc = bx - bx.mean(axis=1, keepdims=True)
    byc = by - by.mean(axis=1, keepdims=True)
    boots = (bxc * byc).sum(axis=1) / (bxc ** 2).sum(axis=1)
    low, high = np.percentile(boots, [2.5, 97.5])
    return {"탄력성": slope(lx, ly), "하한": float(low), "상한": float(high)}


def partial_corr(x, y, control):
    """편상관: control의 영향을 직선으로 걷어 낸 뒤 x와 y의 상관."""
    x, y, c = (np.asarray(v, float) for v in (x, y, control))
    rx = x - (x.mean() + slope(c, x) * (c - c.mean()))
    ry = y - (y.mean() + slope(c, y) * (c - c.mean()))
    return pearson(rx, ry)


def cv(x):
    """변동계수 = 표준편차 / 평균. 단위가 다른 값들의 '들쭉날쭉한 정도'를 비교할 때 쓴다."""
    x = np.asarray(x, float)
    return float(x.std() / x.mean())


def mismatch_index(supply, need):
    """불일치 지수: 공급 비중과 필요 비중의 차이 절댓값 합의 절반.

    '공급을 필요에 정확히 비례하게 만들려면 전체 공급의 몇 %를 다른 구로 옮겨야 하는가'를 뜻한다.
    """
    s = np.asarray(supply, float) / np.sum(supply)
    d = np.asarray(need, float) / np.sum(need)
    return float(np.abs(s - d).sum() / 2)


def relation_row(label, x, y):
    """두 변수의 관계를 한 줄(사전)로 요약한다."""
    return {"관계": label, "피어슨r": pearson(x, y), "순열검정p": permutation_pvalue(x, y),
            "스피어만": spearman(x, y)}


# ------------------------------------------------------------------ 가설 1
def test_h1(gu, dong):
    """가설 1: 승강기 없는 주택에 노출된 노인 규모는 지역마다 크게 다르고, 고령화율만으로 설명되지 않는다."""
    res = {}
    share = gu.set_index("자치구")["계단세대비율"]
    res["계단세대비율_최소"] = (share.idxmin(), share.min())
    res["계단세대비율_최대"] = (share.idxmax(), share.max())
    iso = gu.set_index("자치구")["추정고립노인65"]
    res["추정고립노인_최소"] = (iso.idxmin(), iso.min())
    res["추정고립노인_최대"] = (iso.idxmax(), iso.max())
    res["서울_추정고립노인65"] = iso.sum()
    res["서울_추정고립노인75"] = gu["추정고립노인75"].sum()
    res["서울_노인중비율"] = iso.sum() / gu["노인65"].sum()

    # (1) 고령화율과 계단 세대 비율은 같이 움직이는가? 같이 움직이지 않으면 고령화율로는 알 수 없다.
    rows = [relation_row("자치구(25): 고령화율 ~ 계단세대비율", gu["고령화율"], gu["계단세대비율"])]
    big = dong[(dong["동인구"] >= 1000) & ~dong["건물기록없음"]]        # 인구가 너무 적은 동은 비율이 불안정
    rows.append(relation_row(f"법정동({len(big)}): 동 고령화율 ~ 계단세대비율",
                             big["노인65"] / big["동인구"], big["계단세대비율"]))
    res["관계표"] = pd.DataFrame(rows)

    # (2) 인구 대비 고립 노인 = 고령화율 x 노인 계단 노출률. 로그를 취하면 덧셈이 되어 분산을 나눌 수 있다.
    la = np.log(gu["65세이상인구"] / gu["총인구"])
    le = np.log(gu["추정고립노인65"] / gu["65세이상인구"])
    total = np.var(la + le)
    res["분산분해"] = {"고령화율": np.var(la) / total, "주거(계단 노출률)": np.var(le) / total,
                     "겹침(공분산)": 2 * np.cov(la, le, bias=True)[0, 1] / total}
    res["고령화율만의_설명력R2"] = pearson(gu["고령화율"], gu["인구천명당고립노인"]) ** 2

    # (3) 노인 수 순위와 고립 노인 수 순위는 얼마나 다른가
    rank = gu[["자치구", "65세이상인구", "추정고립노인65", "계단세대비율"]].copy()
    rank["노인수순위"] = rank["65세이상인구"].rank(ascending=False).astype(int)
    rank["고립노인순위"] = rank["추정고립노인65"].rank(ascending=False).astype(int)
    rank["순위변화"] = rank["노인수순위"] - rank["고립노인순위"]       # +면 고립 기준으로 더 앞 순위
    res["순위표"] = rank.sort_values("고립노인순위")
    res["순위상관"] = spearman(gu["65세이상인구"], gu["추정고립노인65"])

    # (4) 동 단위로 쌓은 추정치 vs 구 평균으로 한 번에 계산한 추정치
    res["동합산_대_구직접"] = gu["추정고립노인65"].sum() / gu["구단위직접추정65"].sum()
    return res


# ------------------------------------------------------------------ 가설 2
def test_h2(gu, suffix="65"):
    """가설 2: 공공 방문 서비스는 구마다 비슷하게 배분되어, 고립 노인이 많은 구일수록 1인당 방문이 적다.

    suffix="75"로 부르면 75세 이상 기준으로 같은 분석을 반복한다.
    """
    need = gu[f"추정고립노인{suffix}"]
    elderly = gu["65세이상인구"] if suffix == "65" else gu["노인75"]
    res = {}

    # (1) 공급은 필요보다 얼마나 고르게 퍼져 있는가
    res["변동계수"] = {"방문건수": cv(gu["방문건수"]), "방문요양이용인원": cv(gu["방문요양이용인원"]),
                    "노인인구": cv(elderly), "추정고립노인": cv(need)}

    # (2) 공급은 무엇을 따라가는가: 방문건수(공공 배분) vs 방문요양(본인 신청)
    rows = []
    for supply in ["방문건수", "방문요양이용인원"]:
        rows.append(relation_row(f"{supply} ~ 노인인구", elderly, gu[supply]))
        rows.append(relation_row(f"{supply} ~ 독거노인수", gu["독거노인수"], gu[supply]))
        rows.append(relation_row(f"{supply} ~ 기초수급독거노인수", gu["기초수급독거노인수"], gu[supply]))
        rows.append(relation_row(f"{supply} ~ 추정고립노인", need, gu[supply]))
    res["관계표"] = pd.DataFrame(rows)

    # (3) 탄력성: 필요가 1% 많을 때 공급은 몇 % 많은가 (1이면 비례, 0이면 무관)
    el = []
    for supply in ["방문건수", "방문요양이용인원"]:
        for label, x in [("노인인구", elderly), ("추정고립노인", need)]:
            el.append({"공급": supply, "필요": label, **loglog_elasticity(x, gu[supply])})
    res["탄력성표"] = pd.DataFrame(el)

    # (4) 노인 수가 같은 구끼리 비교해도 고립 노인이 많으면 방문이 많은가 (편상관)
    res["편상관_방문건수_고립노인|노인인구"] = partial_corr(need, gu["방문건수"], elderly)

    # (5) 불일치 지수와 재배분 표
    res["불일치지수"] = {"방문건수 vs 추정고립노인": mismatch_index(gu["방문건수"], need),
                     "방문건수 vs 노인인구": mismatch_index(gu["방문건수"], elderly),
                     "방문요양 vs 추정고립노인": mismatch_index(gu["방문요양이용인원"], need),
                     "방문요양 vs 노인인구": mismatch_index(gu["방문요양이용인원"], elderly)}
    gap = gu[["자치구", "방문건수"]].copy()
    gap["추정고립노인"] = need
    gap["고립노인1인당방문건수"] = gu["방문건수"] / need
    gap["필요비례방문건수"] = gu["방문건수"].sum() * need / need.sum()
    gap["과부족"] = gap["방문건수"] - gap["필요비례방문건수"]          # -면 필요에 비해 부족
    res["격차표"] = gap.sort_values("고립노인1인당방문건수")
    return res


# ------------------------------------------------------------------ 민감도 분석
SCENARIOS = {
    "기준(승강기 없는 3~5층의 3층 이상)": {},
    "A. 2층 이상도 계단 세대로": {"min_floor": 2},
    "B. 4층 이상만 계단 세대로": {"min_floor": 4},
    "C. 6층 이상 '0대' 기록도 그대로 신뢰": {"trust_highrise_record": True},
    "D. 승강기 칸이 빈 건물은 판단 제외": {"missing_means_none": False},
}


def sensitivity(b_clean, pop, gu_stats, run_pipeline):
    """가정을 바꿔도 결론이 유지되는지 확인한다. 가정별로 전체 과정을 다시 돌려 핵심 수치를 비교한다."""
    base_rank = None
    rows = []
    for name, options in SCENARIOS.items():
        _, _, gu = run_pipeline(b_clean, pop, gu_stats, **options)
        gu = gu.set_index("자치구").loc[config.SEOUL_GU]
        if base_rank is None:
            base_rank = gu["추정고립노인65"]
        el = loglog_elasticity(gu["추정고립노인65"], gu["방문건수"])
        rows.append({
            "가정": name,
            "서울 추정고립노인65": gu["추정고립노인65"].sum(),
            "구별 순위 유지(스피어만)": spearman(base_rank, gu["추정고립노인65"]),
            "고령화율~계단비율 r": pearson(gu["고령화율"], gu["계단세대비율"]),
            "방문건수~고립노인 r": pearson(gu["추정고립노인65"], gu["방문건수"]),
            "방문건수 탄력성": el["탄력성"], "탄력성 상한": el["상한"],
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 주택 현황 요약
def housing_profile(b):
    """계단 세대가 어떤 집에 있는지 요약한다(주택 유형, 준공 시기)와 전처리 5의 근거 수치."""
    total = b["거주세대수"].sum()
    low = b["지상층수"].between(config.STAIR_MIN_FLOOR, config.NO_ELEV_MAX_FLOOR)
    no_elev = b["승용승강기수"].fillna(0) == 0
    high = b["지상층수"] > config.NO_ELEV_MAX_FLOOR
    res = {
        "승강기 없는 3~5층 건물 세대 비율": b.loc[low & no_elev, "거주세대수"].sum() / total,
        "계단 세대(그중 3층 이상) 비율": b["계단세대수"].sum() / total,
        "6층 이상인데 승강기 0대·빈칸인 세대 비율": b.loc[high & no_elev, "거주세대수"].sum() / total,
    }
    by_gu = (b[low & no_elev].groupby("자치구")["거주세대수"].sum() / b.groupby("자치구")["거주세대수"].sum())
    res["구별 승강기 없는 3~5층 세대 비율 범위"] = (by_gu.idxmin(), by_gu.min(), by_gu.idxmax(), by_gu.max())
    stair_total = b["계단세대수"].sum()
    res["유형별"] = (b.groupby("주택유형")["계단세대수"].sum() / stair_total).sort_values(ascending=False)
    decade = (b["사용승인연도"] // 10 * 10).dropna().astype(int)
    by_decade = b.loc[decade.index].groupby(decade)["계단세대수"].sum()
    res["준공시기별"] = (by_decade / by_decade.sum())[lambda v: v >= 0.005]
    return res


# ------------------------------------------------------------------ 우선순위 (해결 방안)
def priority(dong, gu, budgets=(0.05, 0.10, 0.20, 0.30), min_elderly=1000):
    """한정된 방문 인력을 어느 법정동에 먼저 보낼지 계산한다.

    방문 인력의 한계를 '만날 수 있는 노인 수(예산)'로 보면, 이 문제는
    '예산 안에서 고립 노인을 가장 많이 만나는 동 고르기'이고 분할 배낭 문제와 같다.
    이때는 '노인 1명을 방문했을 때 고립 노인일 확률(= 계단 세대 비율)'이 높은 동부터
    채우는 탐욕법이 최적이다. 두 가지 다른 방식과 비교해 지수의 쓸모를 확인한다.
      - 균등 배분: 모든 동의 노인을 같은 비율로 방문 (예산 10%면 고립 노인도 10%만 만난다)
      - 노인 수 순: 노인이 많은 동부터 방문
    """
    d = dong[~dong["건물기록없음"]].copy()
    total_elderly, total_iso = d["노인65"].sum(), d["추정고립노인65"].sum()

    def reached(order_col, budget):
        """order_col이 큰 동부터 예산(노인 수)만큼 방문했을 때 만나는 고립 노인의 비율."""
        left, found = budget * total_elderly, 0.0
        ordered = d.sort_values(order_col, ascending=False, kind="stable")
        for elderly, iso in ordered[["노인65", "추정고립노인65"]].to_numpy():
            if left <= 0:
                break
            take = min(elderly, left)              # 마지막 동은 예산이 남은 만큼만 방문
            found += iso * take / elderly if elderly > 0 else 0
            left -= take
        return found / total_iso

    rows = []
    for budget in budgets:
        best = reached("계단세대비율", budget)
        rows.append({"방문 예산(전체 노인 대비)": budget, "균등 배분": budget,
                     "노인 수 순": reached("노인65", budget), "고립지수 순(제안)": best,
                     "균등 대비 배수": best / budget})
    efficiency = pd.DataFrame(rows)

    # 동 목록: 규모(추정 고립 노인 수) 순으로 정렬하고, 방문이 특히 부족한 구에 속하는지 표시한다.
    gap = gu.set_index("자치구")["고립노인1인당방문건수"]
    low_gu = gu.set_index("자치구")["방문부족구"]              # 하위 3분의 1 (features에서 계산)
    table = d.sort_values("추정고립노인65", ascending=False, kind="stable").reset_index(drop=True)
    table["규모순위"] = table.index + 1
    table["누적비율"] = table["추정고립노인65"].cumsum() / total_iso
    big = table["노인65"] >= min_elderly                       # 노인이 너무 적은 동은 효율 순위에서 제외
    table["효율순위"] = table.loc[big, "계단세대비율"].rank(ascending=False, method="first")   # 제외된 동은 빈칸
    table["구_고립노인1인당방문건수"] = table["자치구"].map(gap)
    table["방문부족구"] = table["자치구"].map(low_gu)

    info = {"절반을 덮는 동 수": int((table["누적비율"] < 0.5).sum() + 1), "전체 동 수": len(table),
            "상위 20개 동 누적": float(table["누적비율"].iloc[19]),
            "방문부족구": sorted(low_gu[low_gu].index)}
    cols = ["규모순위", "효율순위", "자치구", "법정동", "노인65", "노인75", "계단세대비율",
            "추정고립노인65", "추정고립노인75", "누적비율", "구_고립노인1인당방문건수", "방문부족구"]
    return table[cols], efficiency, info
