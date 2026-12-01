"""features.py - 원본에 없는 새 값을 만드는 단계 (제안서 2.4절 데이터 생성 계획).

 1) 계단 세대 수 (건물 단위)
 2) 수직 고립 지수 = 계단 세대 비율 x 노인 인구 (법정동, 자치구 단위)
 3) 방문 서비스 격차 지표 = 서비스량 / 추정 고립 노인 수 (자치구 단위)
"""
import math

import numpy as np

from . import config


def stair_households(b, min_floor=config.STAIR_MIN_FLOOR, max_floor=config.NO_ELEV_MAX_FLOOR,
                     trust_highrise_record=False, missing_means_none=True):
    """건물마다 '계단으로만 오를 수 있는 세대 수'를 추정한다.

    층마다 세대가 고르게 있다고 가정하면, F층 건물에서 min_floor층 이상에 있는 세대의 비율은
    (F - (min_floor - 1)) / F 이다. 예) 5층 건물, 3층 이상 -> (5 - 2) / 5 = 60%.

    민감도 분석을 위해 가정을 바꿀 수 있는 선택지를 인자로 열어 두었다.
      min_floor            : 몇 층부터 '계단 세대'로 볼지 (기본 3)
      max_floor            : 승강기 유무를 대장 기록으로 판단하는 최고 층수 (기본 5)
      trust_highrise_record: True면 6층 이상의 '승강기 0대' 기록도 그대로 믿는다 (전처리 5를 끈 경우)
      missing_means_none   : 승강기 칸이 빈 건물을 '승강기 없음'으로 볼지 (기본 True)
    """
    floors = b["지상층수"]
    if missing_means_none:
        no_elevator = b["승용승강기수"].fillna(0) == 0
    else:
        no_elevator = b["승용승강기수"] == 0          # 빈칸(NaN)은 False가 되어 판단에서 빠진다
    if trust_highrise_record:
        target = no_elevator & (floors >= min_floor)
    else:
        # 전처리 5: 6층 이상은 승강기 기록이 대량 누락되어 있으므로 '승강기 있음'으로 처리
        target = no_elevator & (floors >= min_floor) & (floors <= max_floor)
    upper_share = (floors - (min_floor - 1)) / floors
    return np.where(target, b["거주세대수"] * upper_share, 0.0)


def build_dong_table(b, pop):
    """건물 단위 자료를 법정동 단위로 합산하고 인구와 결합해 동별 수직 고립 지수를 만든다. (전처리 7 + 생성 2)

    b에는 '계단세대수' 열이 이미 들어 있어야 한다.
    """
    by_dong = (b.groupby(["자치구", "법정동"], as_index=False)
                 .agg(주거세대수=("거주세대수", "sum"), 계단세대수=("계단세대수", "sum")))
    by_gu = b.groupby("자치구").agg(주거세대수=("거주세대수", "sum"), 계단세대수=("계단세대수", "sum"))
    gu_share = (by_gu["계단세대수"] / by_gu["주거세대수"]).rename("구계단비율")

    # 인구가 있는 동을 기준으로 결합한다(인구가 없는 동은 고립 노인도 0명이므로 제외).
    dong = pop.merge(by_dong, on=["자치구", "법정동"], how="left").merge(gu_share, on="자치구", how="left")
    dong["계단세대비율"] = dong["계단세대수"] / dong["주거세대수"]
    # 주거용 건물 기록이 없는 동(도심의 상가 겸용 주택 지역 등)은 소속 자치구의 평균 비율로 대신한다.
    dong["건물기록없음"] = dong["계단세대비율"].isna()
    dong["계단세대비율"] = dong["계단세대비율"].fillna(dong["구계단비율"]).astype(float)
    dong[["주거세대수", "계단세대수"]] = dong[["주거세대수", "계단세대수"]].fillna(0)

    dong["추정고립노인65"] = dong["계단세대비율"] * dong["노인65"]
    dong["추정고립노인75"] = dong["계단세대비율"] * dong["노인75"]
    dong = dong.drop(columns="구계단비율")
    # 값이 같은 동끼리도 순서가 항상 같도록 자치구·법정동 이름까지 정렬 기준에 넣는다.
    return dong.sort_values(["추정고립노인65", "자치구", "법정동"],
                            ascending=[False, True, True]).reset_index(drop=True)


def build_gu_table(b, dong, gu_stats):
    """자치구 단위 표: 수직 고립 지수(동별 추정치의 합) + 돌봄 서비스 통계 + 격차 지표. (생성 2, 3)"""
    housing = (b.groupby("자치구", as_index=False)
                 .agg(주거세대수=("거주세대수", "sum"), 계단세대수=("계단세대수", "sum")))
    people = (dong.groupby("자치구", as_index=False)
                  [["노인65", "노인75", "추정고립노인65", "추정고립노인75"]].sum())
    gu = gu_stats.merge(housing, on="자치구", validate="one_to_one").merge(people, on="자치구", validate="one_to_one")

    gu["고령화율"] = gu["65세이상인구"] / gu["총인구"]
    gu["계단세대비율"] = gu["계단세대수"] / gu["주거세대수"]
    # 노인 한 명이 계단 세대에 살 확률(추정). 구 전체 비율과 다르면 노인이 계단 많은 동에 몰려 산다는 뜻.
    gu["노인계단노출률"] = gu["추정고립노인65"] / gu["노인65"]
    gu["구단위직접추정65"] = gu["계단세대비율"] * gu["65세이상인구"]      # 동을 거치지 않은 단순 추정(비교용)
    gu["인구천명당고립노인"] = gu["추정고립노인65"] / gu["총인구"] * 1000

    # 생성 3: 방문 서비스 격차 지표 (필요 1명당 서비스가 얼마나 닿는가)
    gu["고립노인1인당방문건수"] = gu["방문건수"] / gu["추정고립노인65"]
    gu["고립노인1인당방문건수75"] = gu["방문건수"] / gu["추정고립노인75"]
    gu["고립노인100명당방문요양"] = gu["방문요양이용인원"] / gu["추정고립노인65"] * 100
    gu["노인1인당방문건수"] = gu["방문건수"] / gu["65세이상인구"]
    # 방문 부족 구: 고립 노인 1인당 방문건수가 낮은 순으로 3분의 1 (25개구 중 9개구)
    n_low = math.ceil(len(gu) / 3)
    gu["방문부족구"] = gu["고립노인1인당방문건수"].rank(method="first") <= n_low
    # 행 순서를 항상 같은 순서(config.SEOUL_GU)로 고정한다.
    # 순열검정과 부트스트랩은 '몇 번째 행을 뽑는가'로 계산하므로 행 순서가 달라지면 값이 조금 달라진다.
    return gu.set_index("자치구").loc[config.SEOUL_GU].reset_index()


def run_pipeline(b_clean, pop, gu_stats, **stair_options):
    """계단 세대 계산 -> 동 표 -> 구 표를 한 번에 수행한다. 민감도 분석에서 가정만 바꿔 반복 호출한다."""
    b = b_clean.copy()
    b["계단세대수"] = stair_households(b, **stair_options)
    dong = build_dong_table(b, pop)
    gu = build_gu_table(b, dong, gu_stats)
    return b, dong, gu
