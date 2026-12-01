# 엘리베이터 없는 집에 사는 노인에게 복지는 '올라가고' 있는가?

연세대학교 CAS1100-01 컴퓨터프로그래밍 프로젝트 (2026년 2학기)
2023153016 실내건축학과 이진호

서울시 건축물대장으로 **승강기 없는 3~5층 주택의 3층 이상 세대(계단 세대)** 를 집계하고,
연령별 주민등록 인구와 결합해 **수직 고립 지수**(추정 고립 노인 수)를 만든 뒤,
보건소 방문건강관리·방문요양이 그 지수를 따라가는지 검증한다.

## 1. 실행 환경 설정

Python 3.10 이상이 필요하다.

```bash
git clone https://github.com/zno4885/vertical-isolation-seoul.git
cd vertical-isolation-seoul
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## 2. 실행 방법

```bash
python main.py
```

약 10~20초 뒤 화면에 분석 요약이 출력되고, `outputs/` 폴더에 표 12개(CSV), 그림 5개(PNG), `summary.txt`가 저장된다.
보고서와 발표 영상의 모든 수치와 그림은 이 명령 한 번으로 다시 만들어진다
(순열검정·부트스트랩은 난수 씨앗과 자치구 순서를 고정해 매번 같은 값이 나온다).

### 실행을 확인한 환경

아래 조합에서 모두 실행했고, 표 12개와 `summary.txt`가 글자 하나까지 같게 나왔다.

| Python | pandas | numpy | matplotlib | 운영체제 |
|---|---|---|---|---|
| 3.10 | 2.0.3 | 1.24.4 | 3.7.5 | Linux |
| 3.10, 3.11 | 2.2.3 | 1.26.4 | 3.8.4 | Linux |
| 3.12, 3.13, 3.14 | 3.1.2 | 2.5.5 | 3.11.2 | Linux |
| 3.14 | 3.1.2 | 2.5.5 | 3.11.2 | Windows 11 |

그림의 한글은 맑은 고딕(Windows), AppleGothic(macOS), 나눔고딕·Noto Sans CJK(Linux) 중 설치된 글꼴을 자동으로 찾아 쓴다.
한글 글꼴이 없으면 경고를 출력하고 계속 실행하며, 표와 수치에는 영향이 없다.

## 3. 데이터 준비

`data/` 폴더에 아래 파일이 들어 있어 따로 내려받지 않아도 실행된다.

| 파일 | 내용 | 출처 |
|---|---|---|
| `seoul_building_ledger_12cols.csv.gz` | 서울시 건축물대장 표제부 583,650행 중 분석에 쓰는 12개 열 | 서울 열린데이터광장 OA-22424 |
| `mois_resident_population_by_legal_dong_20261031.csv` | 법정동별 성별·1세 단위 주민등록 인구 | 공공데이터포털(행정안전부) |
| `seoul_elderly_population_by_gu.csv` | 자치구별 총인구, 65세 이상 인구 | 서울 열린데이터광장 |
| `seoul_elderly_living_alone_2025_by_gu.csv` | 자치구별 독거노인, 기초수급 독거노인 | 서울 열린데이터광장 |
| `seoul_visiting_health_2025_by_gu.csv` | 자치구별 방문건강관리 등록가구, 방문건수 | 서울 열린데이터광장 |
| `seoul_home_care_users_by_gu.csv` | 자치구별 방문요양 이용 인원 | 서울 열린데이터광장 |

건축물대장 원본(63열, 277MB)은 GitHub 파일 용량 제한(100MB)을 넘어 올리지 못했다.
그래서 행은 하나도 빼지 않고 열만 12개로 줄인 축소본을 올렸다.
원본으로 직접 확인하려면 서울 열린데이터광장에서 내려받은 `서울시 건축물대장 표제부.csv`를 `data/`에 넣고 실행하면 된다.
원본이 있으면 프로그램이 원본을 먼저 읽으며, 두 경우의 결과는 같다.
축소본을 다시 만들려면 `python main.py --make-slim`을 실행한다.

## 4. 프로그램 구조

```
main.py              시작점. 아래 모듈을 순서대로 호출한다
src/config.py        경로, 사용할 열, 기준값(층수 기준, 난수 씨앗 등)
src/loader.py        CSV 읽기 (인코딩 자동 처리, 파일·열 누락 검사)
src/preprocess.py    전처리 (제안서 2.3절의 1~7)
src/features.py      새 값 만들기 (제안서 2.4절의 3가지)
src/analysis.py      가설 검증, 민감도 분석, 우선순위 계산
src/visualize.py     그림 5개 저장
src/report.py        요약문 작성
data/                입력 데이터
outputs/             실행 결과
```

### 제안서 계획과 코드 대응

| 제안서 | 내용 | 코드 |
|---|---|---|
| 2.3-1 | 주거용 주건축물 추출 | `preprocess.clean_buildings` |
| 2.3-2 | 63열 중 12열만 사용 | `loader.load_buildings` (`usecols`) |
| 2.3-3 | 세대수·가구수·호수를 '거주세대수'로 통합 | `preprocess.unify_households` |
| 2.3-4 | 기타용도내용에서 주택 유형 분류 | `preprocess.classify_housing_type` |
| 2.3-5 | 승강기 기록 누락 처리 (6층 이상은 있음으로) | `features.stair_households` |
| 2.3-6 | 이상값 제거, 자치구 표기 통일 | `preprocess.clean_buildings`, `normalize_gu`, `parse_approval_year` |
| 2.3-7 | 법정동·자치구 집계와 결합 | `preprocess.clean_population`, `features.build_dong_table`, `build_gu_table`, `loader.load_gu_stats` |
| 2.4-1 | 계단 세대 수 | `features.stair_households` |
| 2.4-2 | 수직 고립 지수 | `features.build_dong_table`, `build_gu_table` |
| 2.4-3 | 방문 서비스 격차 지표 | `features.build_gu_table` |
| 가설 1 | 지역 차이, 고령화율로 설명 안 됨 | `analysis.test_h1` |
| 가설 2 | 방문 서비스와 필요의 불일치 (65세·75세) | `analysis.test_h2` |
| 예상 결과 | 방문 인력 우선 배치 | `analysis.priority` |

### 제안서와 달라진 처리

- **사용승인일자 오류 행**: 제안서는 걸러낸다고 했으나, 날짜가 비었다고 그 집에 사람이 살지 않는 것은 아니므로 행은 남기고
  준공 시기 집계에서만 제외했다(20,456행).
- **주거용 건물 기록이 없는 법정동 3곳**(주민 합계 6명): 소속 자치구의 평균 계단 세대 비율로 대신했다.
- **인구가 없는 법정동 11곳의 건물**(269세대): 자치구 합계에는 포함하고 동 단위 표에서는 제외했다.

## 5. 주요 결과

`outputs/summary.txt`에 전체 수치가 있다.

- 서울 주거 세대의 25.6%가 승강기 없는 3~5층 건물에 있고, 그중 3층 이상인 계단 세대는 11.9%다.
- 추정 고립 노인은 65세 이상 약 23만 4천 명이며, 자치구에 따라 6.2배 차이가 난다.
- 고령화율과 계단 세대 비율은 관계가 없다(r = 0.19, p = 0.36). 구별 차이의 74%는 주거 요인에서 나온다.
- 보건소 방문건수는 추정 고립 노인 수를 따라가지 않는다(탄력성 0.23, 95% 구간 -0.04~0.45).
  본인이 신청하는 방문요양은 따라간다(r = 0.81).
- 계단 세대 비율이 높은 동부터 방문하면, 같은 인력으로 균등 배분보다 약 2배 많은 고립 노인을 만난다.

## 6. 한계

- 노인이 동 안의 주택에 고르게 산다고 가정한 추정치다. 노인 개인의 거주 층은 알 수 없다.
- 건축물대장의 승강기 칸이 빈 건물을 '승강기 없음'으로 보았다. 이를 판단에서 빼면 추정 규모는 약 13만 명으로 줄어든다
  (구별 순위와 가설 2의 결론은 유지된다. `outputs/table_sensitivity.csv`).
- 방문건강관리 실적은 노인만이 아니라 전체 취약 가구 대상이다.
- 자료의 기준 시점이 다르다(건축물대장은 2024년 11월~2026년 11월 수집분으로 89%가 2024년 11월, 돌봄 통계 2025년, 인구 2026년 10월 말).
