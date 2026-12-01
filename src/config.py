"""config.py - 프로젝트 전체에서 함께 쓰는 설정값(경로, 열 이름, 기준값)을 모아 둔 파일.

숫자나 파일 이름을 코드 곳곳에 흩어 두지 않고 여기 한 곳에서만 바꾸면 되도록 했다.
"""
from pathlib import Path

# ----- 폴더 경로 -----
BASE_DIR = Path(__file__).resolve().parent.parent   # 프로젝트 최상위 폴더
DATA_DIR = BASE_DIR / "data"                        # 입력 데이터
OUT_DIR = BASE_DIR / "outputs"                      # 결과(표, 그림, 요약문)

# ----- 입력 파일 -----
# 건축물대장 원본(277MB)은 GitHub 용량 제한(파일당 100MB) 때문에 올릴 수 없다.
# 원본이 data 폴더에 있으면 원본을 쓰고, 없으면 12개 열만 남긴 축소본을 쓴다.
BUILDING_RAW = DATA_DIR / "서울시 건축물대장 표제부.csv"
BUILDING_SLIM = DATA_DIR / "seoul_building_ledger_12cols.csv.gz"
POPULATION = DATA_DIR / "mois_resident_population_by_legal_dong_20261031.csv"
GU_FILES = {
    "elderly": DATA_DIR / "seoul_elderly_population_by_gu.csv",          # 총인구, 65세 이상
    "alone": DATA_DIR / "seoul_elderly_living_alone_2025_by_gu.csv",     # 독거노인
    "visit": DATA_DIR / "seoul_visiting_health_2025_by_gu.csv",          # 방문건강관리
    "homecare": DATA_DIR / "seoul_home_care_users_by_gu.csv",            # 방문요양
}
# 자치구 통계 파일마다 반드시 있어야 하는 열. 하나라도 빠지면 loader가 열 이름을 알려 주고 멈춘다.
GU_COLUMNS = {
    "elderly": ["자치구", "총인구", "65세이상인구"],
    "alone": ["자치구", "독거노인수", "기초수급독거노인수"],
    "visit": ["자치구", "등록가구", "방문건수"],
    "homecare": ["자치구", "방문요양이용인원"],
}

# ----- 건축물대장 63개 열 중 분석에 쓰는 12개 열 (제안서 2.2절) -----
BUILDING_COLUMNS = [
    "시군구코드명", "법정동코드명", "대장구분코드명", "주부속구분코드명",
    "주용도코드명", "기타용도내용", "세대수", "가구수", "호수",
    "지상층수", "승용승강기수", "사용승인일자",
]

SEOUL_GU = [
    "종로구", "중구", "용산구", "성동구", "광진구", "동대문구", "중랑구", "성북구", "강북구",
    "도봉구", "노원구", "은평구", "서대문구", "마포구", "양천구", "강서구", "구로구", "금천구",
    "영등포구", "동작구", "관악구", "서초구", "강남구", "송파구", "강동구",
]

# ----- 분석 기준값 -----
RESIDENTIAL_USES = ["공동주택", "단독주택", "다가구주택"]   # 주거용으로 보는 주용도
STAIR_MIN_FLOOR = 3        # 이 층부터 '계단 때문에 외출이 어려운 층'으로 본다
NO_ELEV_MAX_FLOOR = 5      # 승강기 설치 의무가 없는 최고 층수 (6층 이상은 승강기 있다고 처리)
MAX_HOUSEHOLDS_DETACHED = 19      # 다가구주택의 법적 상한(19세대). 넘으면 입력 오류로 본다
MAX_HOUSEHOLDS_PER_FLOOR = 60     # 공동주택 한 층에 60세대 초과면 단지 전체를 한 줄에 적은 오류로 본다

ELDERLY_AGE = 65
OLD_ELDERLY_AGE = 75

RANDOM_SEED = 2026         # 순열검정/부트스트랩 결과를 매번 똑같이 재현하기 위한 난수 씨앗
N_RESAMPLE = 10000         # 순열검정, 부트스트랩 반복 횟수
