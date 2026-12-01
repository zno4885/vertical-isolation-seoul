"""loader.py - CSV 파일을 읽어 DataFrame으로 돌려주는 함수 모음 (입력 단계).

파일이 없거나, 인코딩이 다르거나, 필요한 열이 빠진 경우를 여기서 먼저 잡아낸다.
"""
import pandas as pd

from . import config


def read_csv_any_encoding(path, **kwargs):
    """UTF-8로 먼저 읽어 보고, 실패하면 CP949(한글 윈도우 인코딩)로 다시 읽는다."""
    if not path.exists():
        raise FileNotFoundError(f"데이터 파일이 없습니다: {path}\n README.md의 '데이터 준비'를 확인하세요.")
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **kwargs)
    except UnicodeDecodeError:
        # 건축물대장에는 CP949로도 해석되지 않는 깨진 글자가 2개 있다.
        # encoding_errors="replace"로 그 글자만 '?' 모양으로 바꾸고 계속 읽는다.
        return pd.read_csv(path, encoding="cp949", encoding_errors="replace", **kwargs)


def check_columns(df, needed, name):
    """필요한 열이 모두 있는지 확인하고, 없으면 어떤 열이 빠졌는지 알려 준다."""
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"[{name}] 필요한 열이 없습니다: {missing}")


def load_buildings():
    """건축물대장을 읽는다. 63개 열 중 12개 열만 읽어 메모리를 아낀다. (전처리 2: 불필요한 열 삭제)

    반환값: (DataFrame, 사용한 파일 종류 설명)
    """
    if config.BUILDING_RAW.exists():
        path, source = config.BUILDING_RAW, "원본(63열)"
    elif config.BUILDING_SLIM.exists():
        path, source = config.BUILDING_SLIM, "축소본(12열)"
    else:
        raise FileNotFoundError(
            "건축물대장 파일이 없습니다. data 폴더에 아래 둘 중 하나가 있어야 합니다.\n"
            f" - {config.BUILDING_RAW.name} (서울 열린데이터광장 OA-22424 원본)\n"
            f" - {config.BUILDING_SLIM.name} (저장소에 포함된 축소본)"
        )
    # 숫자 열도 일단 문자열(str)로 읽는다. 빈칸과 잘못된 값을 전처리 단계에서 직접 다루기 위해서다.
    df = read_csv_any_encoding(path, dtype=str, usecols=lambda c: c in config.BUILDING_COLUMNS)
    check_columns(df, config.BUILDING_COLUMNS, "건축물대장")
    return df[config.BUILDING_COLUMNS], source


def save_slim_buildings(df):
    """12개 열만 남긴 건축물대장을 압축 CSV로 저장한다 (GitHub 업로드용)."""
    df.to_csv(config.BUILDING_SLIM, index=False, encoding="utf-8-sig", compression="gzip")
    return config.BUILDING_SLIM


def load_population():
    """행정안전부 법정동별 1세 단위 주민등록 인구를 읽는다."""
    df = read_csv_any_encoding(config.POPULATION, dtype=str)
    check_columns(df, ["시도명", "시군구명", "읍면동명", "계", "65세남자", "65세여자"], "주민등록 인구")
    return df


def load_gu_stats():
    """자치구 단위 통계 4개(고령자, 독거노인, 방문건강관리, 방문요양)를 읽어 하나의 표로 합친다."""
    merged = None
    for name, path in config.GU_FILES.items():
        df = read_csv_any_encoding(path)
        check_columns(df, config.GU_COLUMNS[name], path.name)
        df["자치구"] = df["자치구"].str.strip()
        # 숫자에 쉼표가 섞여 있어도 정수로 바꾼다.
        for col in df.columns.drop("자치구"):
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="raise")
        merged = df if merged is None else merged.merge(df, on="자치구", how="outer", validate="one_to_one")
    # 25개 자치구가 빠짐없이, 빈칸 없이 결합됐는지 확인한다.
    if set(merged["자치구"]) != set(config.SEOUL_GU) or merged.isna().any().any():
        raise ValueError("자치구 통계 결합 오류: 25개 자치구가 모두 맞물리지 않았습니다.")
    return merged
