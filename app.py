# =============================================================
# 병원 종류별 1인당 진료비 비교 대시보드 (Streamlit)
#  - 실행: streamlit run app.py
#  - 필요 파일: app.py, merged.csv, requirements.txt (같은 폴더)
# =============================================================

# ============ [구역 0] 라이브러리 ============
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============ [구역 1] 페이지 설정 (st 명령 중 맨 처음이어야 함) ============
st.set_page_config(page_title="병원 종류별 1인당 진료비 비교", page_icon="🏥", layout="wide")

# 질문 문장은 여기만 바꾸면 제목에 반영됨
QUESTION = "같은 진료과목이라도 병원 종류(상급종합·종합·병원·의원)에 따라 환자 1명당 진료비와 환자 본인 부담 비율은 얼마나 다를까?"
# app.py와 같은 폴더의 merged.csv (배포 서버에서 실행 위치가 달라도 찾을 수 있게 절대 경로로)
DATA_PATH = Path(__file__).parent / "merged.csv"


# ============ [구역 2] 대시보드 함수 (dashboard_functions.py와 같은 내용) ============
# 배포할 때 파일 하나로 끝나도록 함수를 app.py 안에 함께 넣음
# ---------------- 공통 설정 ----------------
TIER_COL = "의료기관종별"
SUBJECT_COL = "진료과목(표시과목)"
PATIENT_COL = "환자수"
COST_COL = "요양급여비용총액(선별포함)"
INSURER_COL = "보험자부담금(선별포함)"

# 대시보드에서 비교하는 4개 종별 (작은 병원 → 큰 병원 순서)
TIER_ORDER = ["의원", "병원", "종합병원", "상급종합병원"]
TOP_TIER, BOTTOM_TIER = "상급종합병원", "의원"
# 종별 색: 큰 병원일수록 진하게 (스케치의 파란 계열)
TIER_COLORS = {"상급종합병원": "#1f4e9c", "종합병원": "#4a80d4",
               "병원": "#8fb2ea", "의원": "#cddcf5"}


def _empty_fig(title, msg="선택한 조건에 맞는 데이터가 없습니다"):
    """빈 데이터일 때 돌려줄 안내용 그래프 (오류 대신 빈 화면 + 문구)"""
    fig = go.Figure()
    fig.add_annotation(text=msg, x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font=dict(size=16, color="gray"))
    fig.update_layout(title=title, xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


# ------------------------------------------------------------
# ① 사이드바 필터
# ------------------------------------------------------------
def filter_data(df, subjects=None, tiers=None, min_patients=100, exclude_outliers=True):
    """
    사이드바에서 고른 조건대로 행을 고름
      subjects        : 진료과목 리스트 (None 또는 빈 리스트 = 전체)
      tiers           : 의료기관종별 리스트 (None 또는 빈 리스트 = 대시보드 4개 종별 전체)
      min_patients    : 최소 환자수 (슬라이더, 기본 100명 → 전처리의 '소표본' 기준과 같음)
      exclude_outliers: True면 전처리에서 표시한 1인당진료비 이상치 행 제외
    반환: 조건에 맞는 행만 담은 DataFrame (원본은 바꾸지 않음, 없으면 빈 DataFrame)
    """
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=[] if df is None else df.columns)

    # 아무것도 안 고르면 '전체'로 봄 (multiselect를 비워 두는 경우 대비)
    tiers = list(tiers) if tiers else TIER_ORDER
    mask = df[TIER_COL].isin(tiers) & (df[PATIENT_COL] >= (min_patients or 0))
    if subjects:
        mask &= df[SUBJECT_COL].isin(list(subjects))
    if exclude_outliers and "1인당진료비_이상치" in df.columns:
        mask &= df["1인당진료비_이상치"] == 0
    return df.loc[mask].copy()


# ------------------------------------------------------------
# (보조) 과목별 상급종합 ÷ 의원 배율 표
# ------------------------------------------------------------
def gap_table(df):
    """
    같은 과목 안에서 상급종합병원 1인당 진료비 ÷ 의원 1인당 진료비
    반환: [진료과목, 상급종합병원, 의원, 배율] 표 (배율 큰 순서), 계산 불가면 빈 표
    """
    cols = [SUBJECT_COL, TOP_TIER, BOTTOM_TIER, "배율"]
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=cols)
    d = df[df[TIER_COL].isin([TOP_TIER, BOTTOM_TIER])]
    # 과목×종별로 진료비 합 ÷ 환자수 합 → 행이 여러 개여도 올바른 1인당 값
    s = d.groupby([SUBJECT_COL, TIER_COL])[[COST_COL, PATIENT_COL]].sum()
    if s.empty:
        return pd.DataFrame(columns=cols)
    per = (s[COST_COL] / s[PATIENT_COL]).unstack(TIER_COL)
    if TOP_TIER not in per.columns or BOTTOM_TIER not in per.columns:
        return pd.DataFrame(columns=cols)   # 두 종별 중 하나라도 없으면 배율을 못 구함
    per = per[[TOP_TIER, BOTTOM_TIER]].dropna()   # 두 종별 모두 있는 과목만
    per["배율"] = per[TOP_TIER] / per[BOTTOM_TIER]
    return per.sort_values("배율", ascending=False).reset_index().rename_axis(None, axis=1)[cols]


# ------------------------------------------------------------
# ② KPI 3개
# ------------------------------------------------------------
def kpi(df):
    """
    핵심 숫자 3개
      1인당진료비_원 : 진료비 합 ÷ 환자수 합 (환자 많은 과목에 무게가 실린 평균)
      상급종합_의원_배율 : 상급종합병원 1인당 진료비 ÷ 의원 1인당 진료비
      본인부담비율 : (진료비 총액 − 보험자부담금) ÷ 진료비 총액
    반환: dict. 계산할 수 없으면 값은 None, 표시용 글자는 "-"
    """
    out = {"1인당진료비_원": None, "상급종합_의원_배율": None, "본인부담비율": None}
    if df is None or len(df) == 0:
        return {**out, "표시": {k: "-" for k in out}}

    pts, cost = df[PATIENT_COL].sum(), df[COST_COL].sum()
    if pts > 0:
        out["1인당진료비_원"] = float(cost / pts)
    if cost > 0:
        out["본인부담비율"] = float((cost - df[INSURER_COL].sum()) / cost)

    # 종별 1인당 진료비 (두 종별이 모두 필터에 남아 있을 때만)
    by = df.groupby(TIER_COL)[[COST_COL, PATIENT_COL]].sum()
    if {TOP_TIER, BOTTOM_TIER} <= set(by.index) and (by[PATIENT_COL] > 0).all():
        per = by[COST_COL] / by[PATIENT_COL]
        out["상급종합_의원_배율"] = float(per[TOP_TIER] / per[BOTTOM_TIER])

    # 카드에 바로 쓸 글자 (만 원·배·% 단위)
    out["표시"] = {
        "1인당진료비_원": f"{out['1인당진료비_원'] / 1e4:,.0f}만 원" if out["1인당진료비_원"] is not None else "-",
        "상급종합_의원_배율": f"{out['상급종합_의원_배율']:.1f}배" if out["상급종합_의원_배율"] is not None else "-",
        "본인부담비율": f"{out['본인부담비율'] * 100:.1f}%" if out["본인부담비율"] is not None else "-",
    }
    return out


# ------------------------------------------------------------
# ③ 차트1: 과목별 종별 1인당 진료비 (묶음 막대) ← 근거1
# ------------------------------------------------------------
def chart_tier_by_subject(df, top_n=5):
    """
    과목마다 종별 1인당 진료비를 나란히 비교
      top_n: 과목이 많으면 환자수 합이 큰 과목 top_n개만 그림 (막대가 너무 많아 읽히지 않는 것 방지)
    반환: plotly Figure (빈 데이터면 안내 문구 그래프)
    """
    title = "차트1. 과목별 종별 1인당 진료비"
    if df is None or len(df) == 0:
        return _empty_fig(title)

    # 환자수 많은 과목 top_n개 고르기
    top_subj = df.groupby(SUBJECT_COL)[PATIENT_COL].sum().nlargest(top_n).index
    d = df[df[SUBJECT_COL].isin(top_subj)]
    s = d.groupby([SUBJECT_COL, TIER_COL])[[COST_COL, PATIENT_COL]].sum().reset_index()
    s["1인당진료비_만원"] = s[COST_COL] / s[PATIENT_COL] / 1e4

    # 과목 순서: 상급종합 1인당 진료비가 큰 과목부터 (없으면 전체 평균 기준)
    key = s[s[TIER_COL] == TOP_TIER] if (s[TIER_COL] == TOP_TIER).any() else s
    order = key.groupby(SUBJECT_COL)["1인당진료비_만원"].max().sort_values(ascending=False).index.tolist()
    tiers = [t for t in reversed(TIER_ORDER) if t in s[TIER_COL].unique()]   # 큰 병원부터 왼쪽

    fig = px.bar(s, x=SUBJECT_COL, y="1인당진료비_만원", color=TIER_COL, barmode="group",
                 category_orders={SUBJECT_COL: order, TIER_COL: tiers},
                 color_discrete_map=TIER_COLORS, title=title,
                 labels={"1인당진료비_만원": "1인당 진료비 (만 원)", SUBJECT_COL: "", TIER_COL: "종별"},
                 hover_data={PATIENT_COL: ":,"})
    return fig


# ------------------------------------------------------------
# ④ 차트3: 격차 큰 과목 순위 (정렬 막대) ← 근거3
# ------------------------------------------------------------
def chart_gap_rank(df, top_n=10, highlight=2):
    """
    과목별 상급종합÷의원 배율을 큰 순서로 정렬
      top_n    : 위에서부터 몇 개 과목을 그릴지
      highlight: 상위 몇 개를 주황색으로 강조할지 (나머지는 회색, 스케치와 같음)
    반환: plotly Figure (배율을 구할 수 없으면 안내 문구 그래프)
    """
    title = f"차트3. 격차 큰 과목 순위 ({TOP_TIER} ÷ {BOTTOM_TIER} 1인당 진료비)"
    g = gap_table(df)
    if g.empty:
        return _empty_fig(title, f"{TOP_TIER}와 {BOTTOM_TIER}가 함께 있는 과목이 없습니다")

    g = g.head(top_n).copy()
    g["강조"] = ["상위" if i < highlight else "기타" for i in range(len(g))]
    fig = px.bar(g, x="배율", y=SUBJECT_COL, orientation="h", color="강조",
                 color_discrete_map={"상위": "#d9730d", "기타": "#b5b5b5"},
                 text=g["배율"].map(lambda v: f"{v:.1f}배"), title=title,
                 labels={"배율": "배율 (배)", SUBJECT_COL: ""})
    # 큰 배율이 맨 위에 오도록 y축 순서 지정
    fig.update_yaxes(categoryorder="array", categoryarray=g[SUBJECT_COL].tolist()[::-1])
    fig.add_vline(x=1, line_dash="dash", line_color="black")   # 1배 = 두 종별이 같음
    fig.update_layout(showlegend=False)
    return fig


# ============ [구역 3] 데이터 읽기 (st.cache_data로 한 번만 읽음) ============
@st.cache_data
def load_data(path):
    """merged.csv 읽기: 필터를 바꿀 때마다 다시 읽지 않도록 캐시에 저장"""
    return pd.read_csv(path)


df = load_data(DATA_PATH)


# ============ [구역 4] 제목 ============
st.title(f"우리팀 질문: {QUESTION}")
st.caption("자료: 건강보험심사평가원 의료기관종별 진료과목별 진료비 통계 (2025년) · "
           "1인당 진료비 = 요양급여비용 총액 ÷ 환자수")


# ============ [구역 5] 사이드바 필터 ============
st.sidebar.header("필터")
all_subjects = sorted(df.loc[df[TIER_COL].isin(TIER_ORDER), SUBJECT_COL].unique())
sel_subjects = st.sidebar.multiselect("진료과목 선택 (비우면 전체)", all_subjects)
sel_tiers = st.sidebar.multiselect("의료기관종별 선택", TIER_ORDER, default=TIER_ORDER)
min_pt = st.sidebar.slider("최소 환자수", min_value=0, max_value=10000, value=100, step=50,
                           help="환자가 적은 칸은 1인당 진료비가 크게 흔들려서 기본 100명 미만은 제외")
excl = st.sidebar.checkbox("1인당 진료비 이상치 제외", value=True)

fdf = filter_data(df, subjects=sel_subjects, tiers=sel_tiers, min_patients=min_pt, exclude_outliers=excl)

# 필터 결과가 0행이면 경고를 띄우고 아래 화면은 그리지 않음
if fdf.empty:
    st.warning("선택한 조건에 맞는 데이터가 없습니다. 사이드바 필터를 바꿔 주세요.")
    st.stop()


# ============ [구역 6] KPI 3개 ============
k = kpi(fdf)["표시"]
c1, c2, c3 = st.columns(3)
c1.metric("① 1인당 진료비", k["1인당진료비_원"])
c2.metric("② 상급종합 ÷ 의원", k["상급종합_의원_배율"],
          help="두 종별이 모두 선택되어야 계산됨")
c3.metric("③ 환자 본인부담 비율", k["본인부담비율"])


# ============ [구역 7] 차트 2개 ============
left, right = st.columns(2)
with left:
    top_n1 = st.slider("차트1 과목 수", 3, 10, 5, key="n1")
    st.plotly_chart(chart_tier_by_subject(fdf, top_n=top_n1), width="stretch")
with right:
    top_n3 = st.slider("차트3 과목 수", 3, 20, 10, key="n3")
    st.plotly_chart(chart_gap_rank(fdf, top_n=top_n3), width="stretch")


# ============ [구역 8] 데이터 보기 (접기) ============
with st.expander(f"데이터 보기 (필터 결과 {len(fdf):,}행)"):
    show_cols = ["진료년도", TIER_COL, SUBJECT_COL, PATIENT_COL, "1인당진료비", "1일당진료비", "본인부담비율"]
    st.dataframe(fdf[show_cols], width="stretch", hide_index=True)
    st.download_button("CSV 내려받기", fdf[show_cols].to_csv(index=False).encode("utf-8-sig"),
                       file_name="filtered.csv", mime="text/csv")
