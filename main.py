"""main.py - 프로그램 시작점. 아래 순서로 전체 분석을 실행한다.

    읽기(loader) -> 전처리(preprocess) -> 지표 생성(features)
      -> 가설 검증(analysis) -> 시뮬레이션(simulation) -> 표·그림·요약문 저장(visualize, report)

실행:  python main.py
옵션:  python main.py --make-slim   (원본 건축물대장에서 12열 축소본을 다시 만든다)
"""
import argparse
import sys

from src import analysis, config, features, loader, preprocess, report, simulation, visualize


def parse_args():
    parser = argparse.ArgumentParser(description="서울 승강기 없는 주택의 고령 인구와 방문형 돌봄 불일치 분석")
    parser.add_argument("--make-slim", action="store_true", help="건축물대장 12열 축소본(csv.gz)을 저장한다")
    return parser.parse_args()


def save_table(df, name):
    """표를 엑셀에서 바로 열 수 있는 CSV(UTF-8 BOM)로 저장한다."""
    # 소수 6자리로 반올림: 라이브러리 버전에 따라 16번째 자리가 달라지는 것을 막는다.
    df.round(6).to_csv(config.OUT_DIR / name, index=False, encoding="utf-8-sig")


def main():
    # 한글 윈도우의 옛 콘솔(CP949)에서 표시할 수 없는 글자가 있어도 멈추지 않게 한다.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    args = parse_args()
    config.OUT_DIR.mkdir(exist_ok=True)

    # 1. 읽기
    print("[1/5] 데이터 읽는 중...")
    raw_buildings, source = loader.load_buildings()
    raw_population = loader.load_population()
    gu_stats = loader.load_gu_stats()
    if args.make_slim:
        print("      축소본 저장:", loader.save_slim_buildings(raw_buildings))

    # 2. 전처리
    print("[2/5] 전처리 중...")
    buildings, log = preprocess.clean_buildings(raw_buildings)
    population = preprocess.clean_population(raw_population)

    # 3. 지표 생성: 계단 세대 수 -> 수직 고립 지수 -> 방문 서비스 격차 지표
    print("[3/5] 지표 생성 중...")
    buildings, dong, gu = features.run_pipeline(buildings, population, gu_stats)

    # 4. 가설 검증, 민감도 분석, 우선순위
    print("[4/5] 가설 검증 중... (순열검정·부트스트랩 각 %d회)" % config.N_RESAMPLE)
    profile = analysis.housing_profile(buildings)
    h1 = analysis.test_h1(gu, dong)
    h2 = analysis.test_h2(gu, "65")
    h2_75 = analysis.test_h2(gu, "75")
    sens = analysis.sensitivity(buildings, population, gu_stats, features.run_pipeline)
    top, efficiency, info = analysis.priority(dong, gu)

    # 4-2. 시뮬레이션: 노인의 거주 층 자료가 없는 문제를 가상 배치 1,000번으로 보완
    print("      시뮬레이션 중... (가상 배치 %d회)" % simulation.N_RUNS)
    sim_summary, sim_counts, sim_by_odds, sim_top, sim_runs = simulation.run(dong, gu)

    # 5. 저장
    print("[5/5] 결과 저장 중...")
    save_table(gu.sort_values("추정고립노인65", ascending=False, kind="stable"), "table_gu_index.csv")
    save_table(dong, "table_dong_index.csv")
    save_table(h1["관계표"], "table_h1_relations.csv")
    save_table(h1["순위표"], "table_h1_rank_change.csv")
    save_table(h2["관계표"], "table_h2_relations_65.csv")
    save_table(h2_75["관계표"], "table_h2_relations_75.csv")
    save_table(h2["탄력성표"], "table_h2_elasticity_65.csv")
    save_table(h2_75["탄력성표"], "table_h2_elasticity_75.csv")
    save_table(h2["격차표"], "table_h2_gap_by_gu.csv")
    save_table(sens, "table_sensitivity.csv")
    save_table(top, "table_priority_dong.csv")
    save_table(efficiency, "table_priority_efficiency.csv")
    save_table(sim_summary, "table_simulation_summary.csv")
    save_table(sim_by_odds, "table_simulation_by_odds.csv")
    save_table(sim_top, "table_simulation_top20.csv")
    figures = visualize.make_all(gu, h1, h2, efficiency, sim_runs)

    summary = report.build_summary(source, log, profile, h1, h2, h2_75, sens, top, efficiency, info,
                                   sim_summary, sim_counts, sim_by_odds, sim_top)
    (config.OUT_DIR / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\n저장 완료: {config.OUT_DIR} (표 15개, 그림 {len(figures)}개, summary.txt)")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        # 데이터 파일이 없거나 형식이 다를 때: 긴 오류 대신 원인만 알려 주고 끝낸다.
        print(f"\n[오류] {error}")
        sys.exit(1)
