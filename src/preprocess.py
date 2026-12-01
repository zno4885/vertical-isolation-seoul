"""preprocess.py - 원자료를 분석할 수 있는 형태로 다듬는 단계 (제안서 2.3절 전처리 계획 1~7).

각 단계에서 몇 행이 걸러졌는지 log(사전)에 적어 두어 보고서에 그대로 쓸 수 있게 했다.
"""
import numpy as np
import pandas as pd

from . import config

# 전처리 4에서 쓰는 '찾을 단어 -> 주택 유형' 목록. 위에서부터 차례로 찾는다(순서가 우선순위).
HOUSING_KEYWORDS = [
    ("아파트", "아파트"),
    ("연립", "연립주택"),
    ("다세대", "다세대주택"),
    ("도시형", "다세대주택"),      # 도시형생활주택은 대부분 단지형 다세대
    ("다가구", "다가구주택"),
    ("다중", "다중주택"),
]


def normalize_gu(series):
    """'서울특별시 노원구', '서울시노원구'처럼 다르게 적힌 자치구 이름을 '노원구'로 통일한다. (전처리 6)"""
    return (series.str.replace("서울특별시", "", regex=False)
                  .str.replace("서울시", "", regex=False)
                  .str.strip())


def unify_households(df):
    """세대수·가구수·호수 세 열을 하나의 '거주세대수' 열로 합친다. (전처리 3)

    - 공동주택: 세대수 -> (없으면) 가구수 -> (없으면) 호수
    - 단독주택(다가구 포함): 가구수 -> (없으면) 세대수 -> (둘 다 없으면) 1세대
    """
    is_apt = df["주용도코드명"] == "공동주택"
    se, ga, ho = df["세대수"], df["가구수"], df["호수"]
    apt_value = np.where(se > 0, se, np.where(ga > 0, ga, ho))
    house_value = np.where(ga > 0, ga, np.where(se > 0, se, 1))
    return pd.Series(np.where(is_apt, apt_value, house_value), index=df.index)


def classify_housing_type(df):
    """사람이 직접 적어 표기가 제각각인 '기타용도내용'에서 단어를 찾아 주택 유형을 만든다. (전처리 4)"""
    text = df["기타용도내용"].fillna("").str.replace(" ", "", regex=False)
    # 단어를 못 찾은 행의 기본값: 주용도에 따라 '기타 공동주택' 또는 '단독주택'
    housing = pd.Series(np.where(df["주용도코드명"] == "공동주택", "기타 공동주택", "단독주택"), index=df.index)
    found = pd.Series(False, index=df.index)
    for keyword, label in HOUSING_KEYWORDS:
        hit = text.str.contains(keyword, regex=False) & ~found   # 앞 단어에서 이미 정해진 행은 건너뛴다
        housing[hit] = label
        found = found | hit
    return housing


def parse_approval_year(series):
    """사용승인일자에서 연도를 뽑는다. '    -  -  ' 같은 빈 날짜나 범위를 벗어난 연도는 결측(NaN)으로 둔다. (전처리 6)"""
    year = pd.to_numeric(series.str.strip().str[:4], errors="coerce")
    return year.where((year >= 1900) & (year <= 2026))


def clean_buildings(raw):
    """건축물대장 전처리 전체. 반환값: (정리된 DataFrame, 단계별 기록 log)"""
    log = {"원본 행 수": len(raw)}
    df = raw.copy()

    # --- 전처리 6: 자치구 표기 통일, 서울 25개 자치구가 아닌 행 제거 ---
    df["자치구"] = normalize_gu(df["시군구코드명"])
    log["자치구 표기 통일('서울시OO구' -> 'OO구')"] = int(raw["시군구코드명"].str.startswith("서울시").sum())
    df = df[df["자치구"].isin(config.SEOUL_GU)]
    log["서울 밖 행 제거(경기도 군포시)"] = log["원본 행 수"] - len(df)

    # --- 전처리 1: 주거용 주건축물만 남긴다 ---
    is_home = df["주용도코드명"].isin(config.RESIDENTIAL_USES) & (df["주부속구분코드명"] == "주건축물")
    df = df[is_home].copy()
    df["주용도코드명"] = df["주용도코드명"].replace("다가구주택", "단독주택")
    log["주거용 주건축물 행 수"] = len(df)

    # --- 숫자 열 변환: 숫자가 아닌 값과 빈칸은 0으로 ---
    for col in ["세대수", "가구수", "호수", "지상층수"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    # 승강기 수는 '빈칸(기록 없음)'과 '0대'를 나중에 구분할 수 있도록 결측을 남겨 둔다.
    df["승용승강기수"] = pd.to_numeric(df["승용승강기수"], errors="coerce")
    df["승강기기록없음"] = df["승용승강기수"].isna()

    # --- 전처리 3: 거주 세대 수 ---
    df["거주세대수"] = unify_households(df)

    # --- 전처리 6: 이상값 제거 ---
    floors = df["지상층수"].clip(lower=1)
    bad_house = (df["주용도코드명"] == "단독주택") & (df["거주세대수"] > config.MAX_HOUSEHOLDS_DETACHED)
    bad_apt = (df["주용도코드명"] == "공동주택") & (df["거주세대수"] / floors > config.MAX_HOUSEHOLDS_PER_FLOOR)
    no_floor = df["지상층수"] < 1          # 지상층수가 0이면 계단 세대를 계산할 수 없다
    no_home = df["거주세대수"] <= 0        # 세대·가구·호수가 모두 0인 공동주택
    bad = bad_house | bad_apt | no_floor | no_home
    log["이상값 제거: 단독주택 19세대 초과"] = int(bad_house.sum())
    log["이상값 제거: 공동주택 층당 60세대 초과"] = int(bad_apt.sum())
    log["이상값 제거: 지상층수 0"] = int(no_floor.sum())
    log["이상값 제거: 세대 정보 없음"] = int(no_home.sum())
    df = df[~bad].copy()

    # --- 전처리 4: 주택 유형, 전처리 6: 사용승인 연도 ---
    df["주택유형"] = classify_housing_type(df)
    df["사용승인연도"] = parse_approval_year(df["사용승인일자"].fillna(""))
    log["사용승인일자 결측·오류(연도 분석에서만 제외)"] = int(df["사용승인연도"].isna().sum())

    df = df.rename(columns={"법정동코드명": "법정동"})
    keep = ["자치구", "법정동", "주용도코드명", "주택유형", "거주세대수", "지상층수",
            "승용승강기수", "승강기기록없음", "사용승인연도"]
    log["최종 분석 대상 건물 수"] = len(df)
    log["최종 분석 대상 세대 수"] = int(df["거주세대수"].sum())
    return df[keep].reset_index(drop=True), log


def clean_population(raw):
    """주민등록 인구 전처리: 서울만 남기고 1세 단위 인구를 65세 이상, 75세 이상으로 합산한다. (전처리 7)"""
    df = raw[raw["시도명"] == "서울특별시"].copy()

    def sum_age_from(start_age):
        """start_age세 이상 남녀 인구 열을 모두 찾아 행별로 더한다."""
        cols = []
        for col in df.columns:
            if "세" not in col or not col[0].isdigit():
                continue
            age = int(col.split("세")[0])          # '65세남자' -> 65, '110세이상 남자' -> 110
            if age >= start_age:
                cols.append(col)
        return df[cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)

    out = pd.DataFrame({
        "자치구": df["시군구명"].str.strip(),
        "법정동": df["읍면동명"].str.strip(),
        "동인구": pd.to_numeric(df["계"], errors="coerce").fillna(0),
        "노인65": sum_age_from(config.ELDERLY_AGE),
        "노인75": sum_age_from(config.OLD_ELDERLY_AGE),
    })
    # 같은 (자치구, 법정동)이 여러 행이면 합친다.
    return out.groupby(["자치구", "법정동"], as_index=False).sum()
