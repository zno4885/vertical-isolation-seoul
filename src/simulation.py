"""simulation.py - 노인의 거주 층 자료가 없는 문제를 몬테카를로 시뮬레이션으로 보완하는 단계.

[왜 필요한가]
노인 개인이 몇 층에 사는지 알려 주는 공개 자료가 없다. 그래서 수직 고립 지수는
'동 안에서 노인이 주택에 고르게 산다'는 가정으로 계산했다. 이 가정이 틀리면 결론이 바뀌는지 확인해야 한다.

[방법]
서울 노인 197만 명을 가상으로 집에 배치하는 일을 1,000번 반복한다. 한 번의 배치는 다음과 같다.
  1) 서울 전체의 경향을 뽑는다: 노인이 계단 세대에 살 승산이 일반 세대의 몇 배인가 (0.5배 ~ 2배)
  2) 자치구마다, 다시 동마다 그 경향에서 벗어나게 한다 (지역마다 사정이 다르므로)
  3) 그 확률로 동별 노인을 계단 세대와 그 밖의 세대에 무작위로 배치한다
배치가 끝날 때마다 가설 검증과 우선순위 평가를 다시 해서, 결론이 몇 번이나 유지되는지 센다.
"""
import numpy as np
import pandas as pd

from . import config

N_RUNS = 1000            # 시뮬레이션 반복 횟수
ODDS_LOW, ODDS_HIGH = 0.5, 2.0   # 서울 전체 경향의 범위: 노인이 계단 세대에 살 승산의 배수
GU_SPREAD = 0.3          # 자치구마다 경향이 달라지는 정도 (로그 승산비의 표준편차)
DONG_SPREAD = 0.3        # 같은 자치구 안에서 동마다 달라지는 정도
BUDGET = 0.10            # 우선순위 평가에 쓰는 방문 예산: 전체 노인의 10%


def stair_probability(share, odds_ratio):
    """계단 세대 비율이 share인 동에서, 승산이 odds_ratio배일 때 노인이 계단 세대에 살 확률.

    odds_ratio = 1이면 share와 같다(고르게 산다는 원래 가정). 결과는 항상 0과 1 사이다.
    """
    return odds_ratio * share / (1 - share + odds_ratio * share)


def place_elderly(rng, elderly, prob):
    """동별 노인 elderly명을 확률 prob로 계단 세대에 배치하고, 계단 세대에 배치된 사람 수를 돌려준다.

    한 명씩 뽑으면 197만 x 1,000번이라 너무 오래 걸린다. 사람 수가 많을 때 이항분포는
    정규분포와 거의 같으므로, 평균 n*p, 표준편차 sqrt(n*p*(1-p))인 정규분포에서 뽑아 반올림한다.
    """
    mean = elderly * prob
    sd = np.sqrt(elderly * prob * (1 - prob))
    placed = np.rint(mean + sd * rng.standard_normal(mean.shape))
    return np.clip(placed, 0, elderly)          # 0명보다 적거나 노인 수보다 많을 수는 없다


def reached_share(order, elderly, isolated, budget):
    """order 순서대로 예산만큼 노인을 방문했을 때 만나는 고립 노인의 비율(행마다 한 번의 시뮬레이션)."""
    e, iso = elderly[order], isolated[:, order]
    cum = np.cumsum(e)
    limit = budget * e.sum()
    full = cum <= limit                                   # 통째로 방문하는 동
    found = (iso * full).sum(axis=1)
    k = int(full.sum())                                   # 예산이 중간에 끝나는 동
    if k < len(e):
        used = cum[k - 1] if k > 0 else 0.0
        found = found + iso[:, k] * (limit - used) / e[k]
    return found / iso.sum(axis=1)


def loglog_slopes(need, supply):
    """행마다(시뮬레이션마다) log(공급) ~ log(필요)의 기울기를 구한다."""
    lx = np.log(need)
    ly = np.log(np.asarray(supply, float))
    lxc = lx - lx.mean(axis=1, keepdims=True)
    return (lxc * (ly - ly.mean())).sum(axis=1) / (lxc ** 2).sum(axis=1)


def rank_corr_rows(matrix, base):
    """행마다 base와의 스피어만 순위상관을 구한다."""
    # kind="stable": 값이 같을 때의 순서를 고정해 numpy 버전이 달라도 같은 결과가 나오게 한다.
    ranks = np.argsort(np.argsort(matrix, axis=1, kind="stable"), axis=1, kind="stable").astype(float)
    b = np.argsort(np.argsort(base, kind="stable"), kind="stable").astype(float)
    rc = ranks - ranks.mean(axis=1, keepdims=True)
    bc = b - b.mean()
    return (rc * bc).sum(axis=1) / np.sqrt((rc ** 2).sum(axis=1) * (bc ** 2).sum())


def run(dong, gu, n_runs=N_RUNS, seed=config.RANDOM_SEED):
    """시뮬레이션 전체. 반환값: (요약 표, 경향별 표, 동별 안정성 표, 그림용 원자료)"""
    rng = np.random.default_rng(seed)
    d = dong[~dong["건물기록없음"] & (dong["노인65"] > 0)].reset_index(drop=True)
    share = d["계단세대비율"].to_numpy(float)
    elderly = d["노인65"].to_numpy(float)
    base_iso = d["추정고립노인65"].to_numpy(float)

    gu_names = gu["자치구"].tolist()
    member = np.stack([(d["자치구"] == name).to_numpy(float) for name in gu_names], axis=1)   # 동 x 구 (소속이면 1)

    # 1) 서울 전체 경향(run마다 하나), 2) 자치구별 편차(run x 구)와 동별 편차(run x 동)를 뽑는다.
    #    승산비는 로그 눈금에서 다룬다(0.5배와 2배가 같은 거리에 놓이도록).
    city_log_odds = rng.uniform(np.log(ODDS_LOW), np.log(ODDS_HIGH), size=n_runs)
    gu_shift = GU_SPREAD * rng.standard_normal((n_runs, len(gu_names)))
    dong_shift = DONG_SPREAD * rng.standard_normal((n_runs, len(d)))
    dong_log_odds = city_log_odds[:, None] + gu_shift @ member.T + dong_shift
    prob = stair_probability(share[None, :], np.exp(dong_log_odds))

    # 3) 가상 노인을 배치한다. isolated[r, i] = r번째 시뮬레이션에서 i번째 동의 고립 노인 수
    isolated = place_elderly(rng, elderly[None, :], prob)

    # ---- 자치구로 합산 (행 순서는 gu 표와 같게) ----
    iso_gu = isolated @ member
    base_gu = gu["추정고립노인65"].to_numpy(float)

    # ---- 시뮬레이션마다 결론을 다시 계산한다 ----
    total = isolated.sum(axis=1)
    rank_keep = rank_corr_rows(iso_gu, base_gu)                       # 자치구 순위가 유지되는 정도
    elasticity = loglog_slopes(iso_gu, gu["방문건수"])                 # 가설 2: 방문건수 탄력성
    homecare = loglog_slopes(iso_gu, gu["방문요양이용인원"])           # 비교: 방문요양 탄력성
    exposure = iso_gu / (elderly @ member)                            # 구별 노인 계단 노출률
    aging = gu["고령화율"].to_numpy(float)
    ac = aging - aging.mean()
    ec = exposure - exposure.mean(axis=1, keepdims=True)
    h1_corr = (ec * ac).sum(axis=1) / np.sqrt((ec ** 2).sum(axis=1) * (ac ** 2).sum())   # 가설 1

    # 해결 방안 평가: '우리 지수로 정한 순서'를 가상 현실에 적용했을 때 몇 배를 더 만나는가
    our_order = np.argsort(-share, kind="stable")
    elderly_order = np.argsort(-elderly, kind="stable")
    lift_index = reached_share(our_order, elderly, isolated, BUDGET) / BUDGET
    lift_elderly = reached_share(elderly_order, elderly, isolated, BUDGET) / BUDGET

    runs = pd.DataFrame({
        "서울전체경향(승산비)": np.exp(city_log_odds), "추정고립노인": total, "자치구순위유지": rank_keep,
        "고령화율~노출률 r": h1_corr, "방문건수 탄력성": elasticity, "방문요양 탄력성": homecare,
        "고립지수순 배수": lift_index, "노인수순 배수": lift_elderly,
    })

    def describe(col, digits):
        v = runs[col]
        return {"지표": col, "중앙값": round(v.median(), digits),
                "하위 2.5%": round(v.quantile(0.025), digits), "상위 97.5%": round(v.quantile(0.975), digits)}

    summary = pd.DataFrame([describe("추정고립노인", 0), describe("자치구순위유지", 3),
                            describe("고령화율~노출률 r", 3), describe("방문건수 탄력성", 3),
                            describe("방문요양 탄력성", 3), describe("고립지수순 배수", 2),
                            describe("노인수순 배수", 2)])
    counts = {
        "반복 횟수": n_runs,
        "방문건수 탄력성이 1보다 작은 횟수": int((elasticity < 1).sum()),
        "방문건수 탄력성이 0.5보다 작은 횟수": int((elasticity < 0.5).sum()),
        "고립지수 순이 균등 배분보다 많이 만난 횟수": int((lift_index > 1).sum()),
        "고립지수 순이 노인 수 순보다 많이 만난 횟수": int((lift_index > lift_elderly).sum()),
        "고령화율~노출률 상관이 0.5보다 작은 횟수": int((np.abs(h1_corr) < 0.5).sum()),
    }

    # ---- 서울 전체 경향을 세 구간으로 나눠 본다 ----
    bins = pd.cut(runs["서울전체경향(승산비)"], [ODDS_LOW, 0.8, 1.25, ODDS_HIGH], include_lowest=True,
                  labels=["노인이 계단 세대를 피해 삶 (0.5~0.8배)", "고르게 삶 (0.8~1.25배)", "노인이 계단 세대에 몰려 삶 (1.25~2배)"])
    by_odds = (runs.groupby(bins, observed=True)
                   .agg(횟수=("추정고립노인", "size"), 추정고립노인=("추정고립노인", "median"),
                        자치구순위유지=("자치구순위유지", "median"), 방문건수탄력성=("방문건수 탄력성", "median"),
                        탄력성최댓값=("방문건수 탄력성", "max"), 고립지수순배수=("고립지수순 배수", "median"))
                   .reset_index().rename(columns={"서울전체경향(승산비)": "가상 상황"}))

    # ---- 동별 안정성: 기준 추정에서 상위 20위인 동이 시뮬레이션에서도 상위 20위에 드는 비율 ----
    top_n = 20
    sim_rank = np.argsort(np.argsort(-isolated, axis=1, kind="stable"), axis=1, kind="stable") + 1
    base_top = np.argsort(-base_iso, kind="stable")[:top_n]
    stability = pd.DataFrame({
        "기준순위": np.arange(1, top_n + 1), "자치구": d["자치구"].to_numpy()[base_top],
        "법정동": d["법정동"].to_numpy()[base_top], "기준 추정고립노인": base_iso[base_top].round(),
        "시뮬레이션 중앙값": np.median(isolated[:, base_top], axis=0),
        "상위20위 유지 비율": (sim_rank[:, base_top] <= top_n).mean(axis=0),
    })
    return summary, counts, by_odds, stability, runs
