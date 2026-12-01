"""report.py - 분석 결과를 사람이 읽을 수 있는 글(요약문)로 정리하는 단계.

판정 문구는 사람이 미리 적어 둔 것이 아니라 계산된 수치에 따라 정해진다.
"""
import pandas as pd


def fmt_table(df, percent=(), digits=3):
    """DataFrame을 보기 좋은 문자열 표로 바꾼다. percent에 적힌 열은 %로 표시한다."""
    out = df.copy()
    for col in out.columns:
        if col in percent:
            out[col] = out[col].map(lambda v: f"{v:.1%}")
        elif pd.api.types.is_float_dtype(out[col]) and (out[col].dropna() % 1 == 0).all():
            out[col] = out[col].map(lambda v: "" if pd.isna(v) else f"{v:,.0f}")      # 순위처럼 정수인 열
        elif pd.api.types.is_float_dtype(out[col]):
            big = out[col].abs().max() >= 100
            out[col] = out[col].map(lambda v, big=big: "" if pd.isna(v) else (f"{v:,.0f}" if big else f"{v:.{digits}f}"))
    return out.to_string(index=False)


def build_summary(source, log, profile, h1, h2, h2_75, sens, top, efficiency, info,
                  sim_summary, sim_counts, sim_by_odds, sim_top):
    L = []
    add = L.append
    line = "=" * 78

    add(line); add("엘리베이터 없는 집에 사는 노인에게 복지는 '올라가고' 있는가? - 분석 결과 요약"); add(line)

    add(f"\n[1] 입력 데이터 처리  (건축물대장: {source})")
    for key, value in log.items():
        add(f"  - {key}: {value:,}")
    add(f"  - 승강기 없는 3~5층 건물 세대 비율: {profile['승강기 없는 3~5층 건물 세대 비율']:.1%}"
        f"  (그중 3층 이상 = 계단 세대: {profile['계단 세대(그중 3층 이상) 비율']:.1%})")
    lo_gu, lo, hi_gu, hi = profile["구별 승강기 없는 3~5층 세대 비율 범위"]
    add(f"  - 자치구별 범위: {lo_gu} {lo:.1%} ~ {hi_gu} {hi:.1%}")
    add(f"  - 6층 이상인데 승강기 0대·빈칸인 세대: {profile['6층 이상인데 승강기 0대·빈칸인 세대 비율']:.1%}"
        "  -> 기록 누락으로 보고 6층 이상은 '승강기 있음' 처리")
    add("  - 계단 세대의 주택 유형: " + ", ".join(f"{k} {v:.1%}" for k, v in profile["유형별"].items()))
    add("  - 계단 세대의 준공 시기: " + ", ".join(f"{k}년대 {v:.1%}" for k, v in profile["준공시기별"].items()))

    add("\n[2] 가설 1: 노출 규모는 지역마다 크게 다르고, 고령화율만으로 설명되지 않는다")
    add(f"  - 서울 추정 고립 노인: 65세 이상 {h1['서울_추정고립노인65']:,.0f}명 (노인의 {h1['서울_노인중비율']:.1%}),"
        f" 75세 이상 {h1['서울_추정고립노인75']:,.0f}명")
    (g1, v1), (g2, v2) = h1["계단세대비율_최소"], h1["계단세대비율_최대"]
    add(f"  - 계단 세대 비율: {g1} {v1:.1%} ~ {g2} {v2:.1%} ({v2 / v1:.1f}배)")
    (g1, v1), (g2, v2) = h1["추정고립노인_최소"], h1["추정고립노인_최대"]
    add(f"  - 추정 고립 노인 수: {g1} {v1:,.0f}명 ~ {g2} {v2:,.0f}명 ({v2 / v1:.1f}배)")
    add(fmt_table(h1["관계표"]))
    d = h1["분산분해"]
    add("  - 인구 대비 고립 노인의 구별 차이(로그 분산) 분해: "
        + ", ".join(f"{k} {v:.0%}" for k, v in d.items()))
    add(f"  - 고령화율 하나로 설명되는 비율(R²): {h1['고령화율만의_설명력R2']:.0%}")
    add(f"  - 노인 수 순위와 고립 노인 수 순위의 상관(스피어만): {h1['순위상관']:.2f}")
    add(f"  - 동 단위 합산 추정치 / 구 평균 직접 추정치: {h1['동합산_대_구직접']:.3f}")
    rank = h1["순위표"]
    movers = pd.concat([rank.nlargest(3, "순위변화"), rank.nsmallest(3, "순위변화")])
    add("  - 순위가 가장 크게 바뀐 자치구 (노인 수 순위 -> 고립 노인 순위):")
    for _, r in movers.iterrows():
        add(f"      {r['자치구']}: {r['노인수순위']}위 -> {r['고립노인순위']}위 (계단 세대 비율 {r['계단세대비율']:.1%})")
    r_gu = h1["관계표"].iloc[0]
    housing_bigger = d["주거(계단 노출률)"] > d["고령화율"]
    h1_ok = housing_bigger and r_gu["순열검정p"] > 0.05
    add(f"  => 판정: {'지지' if h1_ok else '부분 지지'}. 고령화율과 계단 세대 비율은 "
        f"{'유의한 관계가 없고' if r_gu['순열검정p'] > 0.05 else '관계가 있으나'},"
        f" 구별 차이는 {'주거 요인이 더 크게' if housing_bigger else '고령화율이 더 크게'} 만든다.")

    for title, res in [("[3] 가설 2 (65세 이상)", h2), ("[4] 가설 2 반복 (75세 이상)", h2_75)]:
        add(f"\n{title}: 공공 방문은 비슷하게 배분되어, 고립 노인이 많은 구일수록 1인당 방문이 적다")
        add("  - 변동계수(구별로 들쭉날쭉한 정도): " + ", ".join(f"{k} {v:.2f}" for k, v in res["변동계수"].items()))
        add(fmt_table(res["관계표"]))
        add(fmt_table(res["탄력성표"]))
        add(f"  - 노인 인구가 같다고 놓았을 때 방문건수~고립 노인 편상관: {res['편상관_방문건수_고립노인|노인인구']:.2f}")
        add("  - 불일치 지수: " + ", ".join(f"{k} {v:.1%}" for k, v in res["불일치지수"].items()))
        el = res["탄력성표"].query("공급 == '방문건수' and 필요 == '추정고립노인'").iloc[0]
        ok = el["상한"] < 1
        add(f"  => 판정: {'지지' if ok else '기각'}. 방문건수 탄력성 {el['탄력성']:.2f} "
            f"(95% 구간 {el['하한']:.2f}~{el['상한']:.2f})로 "
            f"{'1(비례 배분)보다 뚜렷이 작다' if ok else '1(비례 배분)과 구분되지 않는다'}.")
    gap = h2["격차표"]
    add("\n  - 고립 노인 1인당 방문건수 하위 5개구 / 상위 5개구:")
    add(fmt_table(pd.concat([gap.head(5), gap.tail(5)])))

    add("\n[5] 민감도 분석: 가정을 바꿔도 결론이 유지되는가")
    add(fmt_table(sens))
    always = (sens["탄력성 상한"] < 1).all()
    add(f"  => 방문건수 탄력성의 95% 상한은 {'모든 가정에서 1보다 작다(가설 2의 결론 유지)' if always else '일부 가정에서 1을 넘는다(가설 2의 결론이 가정에 좌우됨)'}."
        f" 다만 추정 고립 노인의 '규모'는 가정에 따라 {sens['서울 추정고립노인65'].min():,.0f}~{sens['서울 추정고립노인65'].max():,.0f}명으로 달라진다.")

    add("\n[6] 해결 방안: 방문 인력 우선 배치")
    add(fmt_table(efficiency, percent=["방문 예산(전체 노인 대비)", "균등 배분", "노인 수 순", "고립지수 순(제안)"], digits=2))
    add(f"  - 추정 고립 노인의 절반이 {info['전체 동 수']}개 법정동 중 {info['절반을 덮는 동 수']}개 동에 있다"
        f" (상위 20개 동 누적 {info['상위 20개 동 누적']:.1%}).")
    add(f"  - 방문 부족 구(고립 노인 1인당 방문건수 하위 3분의 1): {', '.join(info['방문부족구'])}")
    add("  - 규모 기준 상위 15개 동:")
    add(fmt_table(top.head(15), percent=["계단세대비율", "누적비율"], digits=2))
    add("  - 효율 기준(노인 1,000명 이상 동 중 계단 세대 비율) 상위 10개 동:")
    add(fmt_table(top.sort_values("효율순위").head(10), percent=["계단세대비율", "누적비율"], digits=2))

    add("\n[7] 시뮬레이션: 노인의 실제 거주 층이 가정과 달라도 결론이 유지되는가")
    add("  - 방법: 노인이 계단 세대에 살 승산을 서울 전체 0.5~2배로 바꾸고 자치구·동마다 편차를 준 뒤,")
    add("          동별 노인을 계단 세대와 그 밖의 세대에 무작위로 배치하는 일을 반복한다.")
    shown = sim_summary.copy()                      # 지표마다 크기가 달라 행별로 자릿수를 정한다
    for col in ["중앙값", "하위 2.5%", "상위 97.5%"]:
        shown[col] = sim_summary[col].map(lambda v: f"{v:,.0f}" if abs(v) >= 100 else f"{v:.2f}")
    add(fmt_table(shown))
    for key, value in sim_counts.items():
        add(f"  - {key}: {value:,}")
    add(fmt_table(sim_by_odds, digits=2))
    add("  - 기준 추정 상위 20개 동이 시뮬레이션에서도 상위 20위에 든 비율:")
    add(fmt_table(sim_top.head(10), percent=["상위20위 유지 비율"]))
    n = sim_counts["반복 횟수"]
    ok = sim_counts["방문건수 탄력성이 1보다 작은 횟수"] == n
    add(f"  => 가설 2는 {n:,}번 중 {sim_counts['방문건수 탄력성이 1보다 작은 횟수']:,}번 유지된다"
        f"{'(거주 층 가정에 좌우되지 않음)' if ok else '(거주 층 가정에 따라 달라짐)'}."
        f" 고립지수 순 방문은 {sim_counts['고립지수 순이 균등 배분보다 많이 만난 횟수']:,}번에서 균등 배분보다 많이 만난다.")
    return "\n".join(L)
