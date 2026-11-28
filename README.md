"""
프로젝트명: UFC 페더급(Featherweight) 메타 분석 및 차기 타이틀 도전자 예측
작성자: 황동규, 이민재, 오상윤
설명:
    1. 원본 UFC 경기 데이터(ufc-master.csv) 로드 및 데이터 누수(Data Leakage) 변수 분리
    2. 5단계 데이터 정제 깔때기(Filtering Funnel) 적용 (최종 514경기 도출)
    3. 단위 통일(lbs -> kg) 및 시계열 타격 지표 표준화(SLpM_norm) 보정
    4. 파생 변수(Ape Index, Strike Pressure, Grappling Ratio, Fatigue Index 등) 생성
    5. 5대 도메인 변수 분류 체계 시각화 이미지(ufc_domain_table_dark.png) 저장
"""

import os
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


def setup_korean_font():
    """시스템 환경에 맞는 한글 폰트를 설정합니다."""
    candidate_fonts = ["NanumGothic", "Malgun Gothic", "AppleGothic"]
    available_fonts = {f.name for f in fm.fontManager.ttflist}
    for font in candidate_fonts:
        if font in available_fonts:
            plt.rc("font", family=font)
            break
    plt.rcParams["axes.unicode_minus"] = False


def run_preprocessing_pipeline(input_path: str, output_csv_path: str) -> pd.DataFrame:
    """데이터 정제 깔때기 및 단위/시계열 보정 파이프라인을 실행합니다."""
    # 0. 원본 데이터 로드
    df_raw = pd.read_csv(input_path)
    total_raw = len(df_raw)
    funnel_logs = [("0. 원본 전체 데이터 (ufc-master.csv)", total_raw, 0)]

    # 1. 남성 페더급(Featherweight) 추출
    df = df_raw[df_raw["weight_class"] == "Featherweight"].copy()
    funnel_logs.append(("1. 남성 페더급(Featherweight) 추출", len(df), len(df) - total_raw))

    # 2. 현대 MMA 시계열 필터링 (2016-01-01 이후)
    prev_len = len(df)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] >= "2016-01-01"].copy()
    funnel_logs.append(("2. 현대 MMA 시계열 필터링 (2016-01-01 이후)", len(df), len(df) - prev_len))

    # 3. 유효 승패 필터링 (Red / Blue 승패 확정 경기만 유지)
    prev_len = len(df)
    df = df[df["Winner"].isin(["Red", "Blue"])].copy()
    funnel_logs.append(("3. 유효 승패 필터링 (무승부/무효/결측 제외)", len(df), len(df) - prev_len))

    # 4. 신체 스펙 이상치(0cm) 행 제거
    prev_len = len(df)
    spec_cols = ["R_Height_cms", "B_Height_cms", "R_Reach_cms", "B_Reach_cms"]
    df = df[(df[spec_cols] > 0).all(axis=1)].copy()
    funnel_logs.append(("4. 신체 스펙 이상치(0cm) 행 제거", len(df), len(df) - prev_len))

    # 5. UFC 데뷔전 누적 스탯 결측(NaN) 제거
    prev_len = len(df)
    pre_fight_cols = [
        "R_avg_SIG_STR_landed", "B_avg_SIG_STR_landed",
        "R_avg_SIG_STR_pct", "B_avg_SIG_STR_pct",
        "R_avg_TD_landed", "B_avg_TD_landed",
        "R_avg_SUB_ATT", "B_avg_SUB_ATT",
        "R_total_rounds_fought", "B_total_rounds_fought",
    ]
    df = df.dropna(subset=pre_fight_cols).copy()
    funnel_logs.append(("5. UFC 데뷔전 누적 스탯 결측(NaN) 제거 [최종]", len(df), len(df) - prev_len))

    # 정제 로그 출력
    print("=== [데이터 정제 깔때기(Filtering Funnel) 요약] ===")
    for step, remain, diff in funnel_logs:
        pct = (remain / total_raw) * 100
        print(f"{step:<42} | 잔여: {remain:>4}건 | 증감: {diff:>6}건 | 보존율: {pct:>6.2f}%")

    # 6. 단위 통일 (lbs -> kg) 및 신체 파생 변수 생성
    lbs_to_kg = 0.453592
    for corner in ["R", "B"]:
        df[f"{corner}_Weight_kg"] = df[f"{corner}_Weight_lbs"] * lbs_to_kg
        df[f"{corner}_Ape_Index"] = df[f"{corner}_Reach_cms"] - df[f"{corner}_Height_cms"]

    df["R_Reach_Dif"] = df["R_Reach_cms"] - df["B_Reach_cms"]
    df["R_Height_Dif"] = df["R_Height_cms"] - df["B_Height_cms"]
    df["R_Ape_Dif"] = df["R_Ape_Index"] - df["B_Ape_Index"]
    df["Age_Dif"] = df["R_age"] - df["B_age"]

    # 7. 시계열 타격 지표 보정(SLpM_norm) 및 스타일 파생 변수 생성
    cutoff_date = pd.to_datetime("2019-06-15")
    for corner in ["R", "B"]:
        df[f"{corner}_total_bouts"] = (
            df[f"{corner}_wins"] + df[f"{corner}_losses"] + df[f"{corner}_draw"]
        )
        # 라운드당 평균 4분(보수적 추정치) 적용하여 누적 옥타곤 활동 시간 추정
        df[f"{corner}_est_mins"] = np.maximum(df[f"{corner}_total_rounds_fought"] * 4.0, 1.0)
        avg_mins_per_bout = df[f"{corner}_est_mins"] / np.maximum(df[f"{corner}_total_bouts"], 1)

        # 2019-06-15 이전 '경기당 유효타' 데이터를 '분당 유효타(SLpM)'로 정규화
        df[f"{corner}_SLpM_norm"] = np.where(
            df["date"] < cutoff_date,
            df[f"{corner}_avg_SIG_STR_landed"] / np.maximum(avg_mins_per_bout, 1.0),
            df[f"{corner}_avg_SIG_STR_landed"],
        )

        # 타격 압박 지수 (분당 유효타 * 타격 정확도)
        df[f"{corner}_Strike_Pressure"] = (
            df[f"{corner}_SLpM_norm"] * df[f"{corner}_avg_SIG_STR_pct"]
        )
        # 그래플링 성향 지수
        df[f"{corner}_Grappling_Ratio"] = df[f"{corner}_avg_TD_landed"] + (
            df[f"{corner}_avg_SUB_ATT"] * 0.5
        )
        # 경험 대비 체력/타격 효율 지수
        df[f"{corner}_Fatigue_Index"] = df[f"{corner}_SLpM_norm"] / np.log1p(
            df[f"{corner}_est_mins"]
        )

    df["Strike_Pressure_Dif"] = df["R_Strike_Pressure"] - df["B_Strike_Pressure"]

    # 8. 타겟(종속) 변수 정의 (분석 시 X 변수와 엄격히 분리하여 사용)
    df["Red_Win"] = (df["Winner"] == "Red").astype(int)
    df["Is_Finish"] = df["finish"].isin(["KO/TKO", "SUB"]).astype(int)

    # 결과 CSV 저장
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    df.to_csv(output_csv_path, index=False, encoding="utf-8-sig")
    print(f"\n[완료] 정제된 데이터셋 저장 완료: {output_csv_path} (총 {len(df)}행, {df.shape[1]}열)")
    return df


def generate_domain_table_image(output_img_path: str):
    """5대 도메인 변수 분류 체계 시각화 테이블(Dark Theme)을 생성합니다."""
    setup_korean_font()

    columns = [
        "도메인 그룹\n(Domain Group)",
        "도메인 정의\n(Definition)",
        "포함 원본 변수\n(Raw Variables)",
        "포함 파생·격차 변수\n(Engineered Features)",
        "분석 시 활용 포인트\n(Analytical Usage)",
    ]

    raw_rows = [
        [
            "① 신체·생체 조건\n(Physical & Age)",
            "선수의 타고난 체격 프레임 및 신체적 전성기 지표",
            "R/B_Height_cms, R/B_Reach_cms, R/B_Weight_lbs, R/B_age",
            "R/B_Weight_kg, R/B_Ape_Index, R_Reach_Dif, R_Height_Dif, R_Ape_Dif, Age_Dif",
            "다중공선성이 높으므로 회귀·분류 시 R_Reach_Dif와 Age_Dif를 대표 변수로 사용",
        ],
        [
            "② 타격 볼륨·압박\n(Striking Output)",
            "스탠딩 타격의 빈도, 정확도 및 상대를 압박하는 화력",
            "R/B_avg_SIG_STR_landed, R/B_avg_SIG_STR_pct",
            "R/B_SLpM_norm, R/B_Strike_Pressure, Strike_Pressure_Dif",
            "시대별 경기 시간 차이를 보정한 Strike_Pressure_Dif를 핵심 지표로 활용",
        ],
        [
            "③ 그래플링·그라운드\n(Grappling Style)",
            "테이크다운 및 서브미션 시도를 통한 그라운드 점유 성향",
            "R/B_avg_TD_landed, R/B_avg_SUB_ATT",
            "R/B_Grappling_Ratio",
            "타격가(Striker)와 그래플러(Grappler) 스타일 구분 및 클러스터링 핵심 축",
        ],
        [
            "④ 경험·체력 유지\n(Experience & Stamina)",
            "옥타곤 누적 경험치 및 라운드 후반 타격 효율 유지력",
            "R/B_wins, losses, draw, R/B_total_rounds_fought",
            "total_bouts, est_mins, R/B_Fatigue_Index",
            "베테랑 여부 판단 및 판정 승부/후반 라운드 지구력 분석에 활용",
        ],
        [
            "⑤ 경기 메타·타겟\n(Match Outcome)",
            "시계열 필터링 기준 및 예측 모델의 종속변수(정답지)",
            "date, weight_class, Winner, finish",
            "Red_Win, Outcome, Is_Finish",
            "입력 변수(X)에서 반드시 제외하고 그룹별 비교 기준(Hue/Target)으로만 사용",
        ],
    ]

    wrap_widths = [18, 24, 24, 26, 28]
    wrapped_rows = [
        [textwrap.fill(cell, width=wrap_widths[i]) for i, cell in enumerate(row)]
        for row in raw_rows
    ]

    fig, ax = plt.subplots(figsize=(16, 8.5), dpi=300)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")
    ax.axis("off")

    plt.title(
        "UFC 페더급 데이터 도메인 그룹화 및 변수 분류 체계 (5대 도메인)",
        fontsize=17,
        fontweight="bold",
        color="#F8FAFC",
        pad=22,
    )

    table = ax.table(
        cellText=wrapped_rows,
        colLabels=columns,
        cellLoc="left",
        loc="center",
        colWidths=[0.16, 0.20, 0.20, 0.22, 0.22],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 3.1)

    for (row_idx, col_idx), cell in table.get_celld().items():
        cell.set_edgecolor("#334155")
        cell.set_linewidth(1.0)
        if row_idx == 0:
            cell.set_facecolor("#1E293B")
            cell.get_text().set_color("#38BDF8")
            cell.get_text().set_weight("bold")
            cell.get_text().set_fontsize(10.5)
        else:
            bg_color = "#0F172A" if row_idx % 2 == 1 else "#162032"
            cell.set_facecolor(bg_color)
            if col_idx == 0:
                cell.get_text().set_color("#FBBF24")
                cell.get_text().set_weight("bold")
            else:
                cell.get_text().set_color("#E2E8F0")

    os.makedirs(os.path.dirname(output_img_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_img_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[완료] 도메인 분류 체계 테이블 이미지 저장 완료: {output_img_path}")


if __name__ == "__main__":
    RAW_DATA_PATH = "data/raw/ufc-master.csv"
    CLEAN_DATA_PATH = "data/processed/ufc_featherweight_clean.csv"
    DOMAIN_IMG_PATH = "outputs/ufc_domain_table_dark.png"

    if os.path.exists(RAW_DATA_PATH):
        run_preprocessing_pipeline(RAW_DATA_PATH, CLEAN_DATA_PATH)
    else:
        print(f"[안내] '{RAW_DATA_PATH}' 파일이 없어 전처리 실행을 건너뜁니다.")

    generate_domain_table_image(DOMAIN_IMG_PATH)
