"""교재 실전형 B-2 — 콘텐츠 서비스 고객 총 소비 금액 예측 (회귀). 이패스 교재 실전 모의고사 2회의 출제 구조를 따라 자체 데이터로 재구성."""
import itertools

import numpy as np
import pandas as pd

from .base import (C, inject_missing, process_bullets, ml_bullets, dl_bullets, pyops, best, bin_label,  # noqa: F401
                   q_num, q_choice, q_text, q_task, top_ratio, st_basic, st_box, st_dist, st_heat, st_proc, st_ml, st_dl, st_use)

INFO = {"label": "교재 B · 2회", "group": "교재 실전형 B",
        "source": "이패스 AICE BASIC 교재 실전 모의고사 2회의 문항을 1:1로 옮김(묻는 내용·조건 동일) · 데이터와 문장은 자체 제작"}
FILE = "customer_spend.csv"
OUT = "total_spend_10k"
TYPES = ["개인", "기업", "공공기관", "교육기관"]
OH = [f"customer_type_{t}" for t in TYPES]
REGIONS = ["서울", "경기", "경상", "부산", "전라", "인천", "대구", "대전", "광주", "충청", "강원", "제주"]
META = {
    "title": "고객 총 소비 금액 예측 (회귀)", "task": "regression", "target": OUT, "file": FILE,
    "scenario": "영상 콘텐츠 서비스 회사는 고객별 예상 소비 금액에 맞춰 마케팅 예산을 나눠 쓰려 한다. 고객 유형·나이·월 소득·가입 기간·누적 구매 건수·장르별(드라마·코미디) 구매 금액·주 이용 기기·거주 지역을 모았다. 데이터 1행은 고객 1명이다.",
    "mission": "고객의 특성과 이용 기록으로 고객 1명의 총 소비 금액(total_spend_10k, 만원)을 예측하는 AI 모델을 만든다.",
    "columns": [
        ["customer_type", "고객 유형(개인/기업/공공기관/교육기관)"], ["age", "나이"], ["monthly_income_10k", "월 소득(만원)"],
        ["membership_months", "가입 기간(개월)"], ["total_purchase_cnt", "누적 콘텐츠 구매 건수"],
        ["drama_amount_won", "드라마 구매 금액(원)"], ["comedy_amount_won", "코미디 구매 금액(원)"],
        ["device_type", "주 이용 기기(Mobile/PC/Tablet)"], ["region", "거주 지역(12개 권역)"],
        ["total_spend_10k", "총 소비 금액(만원) — 타깃"],
    ],
}
OPS = [{"type": "impute", "col": "monthly_income_10k", "strategy": "median"},
       {"type": "impute", "col": "device_type", "strategy": "most_frequent"},
       {"type": "filter", "col": "comedy_amount_won", "method": "iqr", "mult": 3},
       {"type": "encode", "col": "customer_type", "method": "onehot"},
       {"type": "drop", "col": "customer_type"}]
INPUTS = ["age", "monthly_income_10k_IM", "membership_months", "total_purchase_cnt", "drama_amount_won",
          "comedy_amount_won", "device_type_IM"] + OH
CATS = ["device_type_IM"]
SIM = {"age": 58, "monthly_income_10k_IM": 560.2, "membership_months": 9, "total_purchase_cnt": 3,
       "drama_amount_won": 76000, "comedy_amount_won": 54000, "device_type_IM": "Tablet",
       "customer_type_개인": 0, "customer_type_기업": 1, "customer_type_공공기관": 0, "customer_type_교육기관": 0}
TRAIN = {
    "process_ops": OPS,
    "ml": {"out": OUT, "dtype": "Numeric", "inputs": INPUTS, "ratio": 0.8, "cv": "kfold", "folds": 10,
           "imbalance": "없음", "outlier": "제외", "models": ["lr", "knn", "dt"], "outlierPct": 0.15},
    "dl": {"out": OUT, "outType": "Numerical", "inputs": INPUTS,
           "outCfg": {"activation": "linear", "fcLayers": 3, "fcSize": 64, "dropout": 0},
           "encoders": {c: ("sparse" if c in CATS else "passthrough") for c in INPUTS},
           "epochs": 15, "batch": 128, "earlyStop": 5, "optimizer": "adam", "lr": 0.005},
}


def gen(seed: int = 4202) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 7000
    ctype = rng.choice(TYPES, n, p=[0.41, 0.36, 0.165, 0.065])
    age = np.clip(np.round(rng.normal(42, 11, n) + (ctype == "기업") * 3), 19, 75).astype(int)
    inc_b = pd.Series(ctype).map({"개인": 330, "기업": 430, "공공기관": 400, "교육기관": 360}).to_numpy()
    device = rng.choice(["Mobile", "PC", "Tablet"], n, p=[0.49, 0.44, 0.07])
    income = np.round(np.clip(rng.normal(inc_b + (age - 42) * 2.0, 125, n), 80, 1200), 1)
    member = np.clip(np.round(rng.gamma(2.2, 8, n)), 1, 41).astype(int)
    cnt = rng.poisson(0.8 + member * 0.15 + (ctype == "기업") * 1.0)
    drama = np.round(rng.lognormal(np.log(110000), 0.7, n) * (1 + cnt * 0.05), -1).astype(int)
    comedy = np.round(rng.lognormal(np.log(70000), 0.5, n) * (1 + cnt * 0.03), -1).astype(int)
    type_b = pd.Series(ctype).map({"개인": 0.0, "기업": 3.0, "공공기관": 1.5, "교육기관": 0.5}).to_numpy()
    spend = (2.0 + (drama + comedy) / 10000 + cnt * 0.8 + member * 0.04 + income * 0.006 + type_b
             + (device == "Tablet") * 1.0 + rng.normal(0, 1.6, n))
    region = rng.choice(REGIONS, n, p=[0.23, 0.19, 0.12, 0.09, 0.08, 0.07, 0.05, 0.04, 0.04, 0.04, 0.03, 0.02])
    df = pd.DataFrame({"customer_type": ctype, "age": age, "monthly_income_10k": income, "membership_months": member,
                       "total_purchase_cnt": cnt, "drama_amount_won": drama, "comedy_amount_won": comedy,
                       "device_type": device, "region": region, OUT: np.round(spend, 2)})
    return inject_missing(rng, df, {"monthly_income_10k": 0.0285, "device_type": 0.0175, "region": 0.013})


def lr_predict(row, vals):
    """시뮬레이터 predictLinear와 같은 계산(Linear Regression 계수 사용)."""
    z = row["intercept"]
    for k, v in vals.items():
        if k in row.get("cat", {}):
            z += row["coef"].get(f"{k}_{v}", 0.0)
        else:
            z += row["coef"].get(k, 0.0) * float(v)
    return z


def questions(c):
    df, meta, t, proc, ml, dl = c
    fp = FILE.replace(".csv", "_processed.csv")
    p1, p2 = (pyops.apply_ops(df, OPS[:k]) for k in (1, 2))
    q = []
    q.append(q_task("regression", OUT))
    miss = [x for x in df.columns if df[x].isna().any()]
    q.append(q_text(5, "기초정보분석에서 <b>결측치가 존재하는 컬럼</b>의 이름을 모두 쓰시오. (여러 개면 쉼표로 구분, 예: col_a, col_b)", ", ".join(miss), "기초정보분석",
                    accept=[", ".join(p) for p in itertools.permutations(miss)][1:],
                    explain="missing이 0보다 큰 컬럼: " + ", ".join(f"{x}({int(df[x].isna().sum())}개)" for x in miss) + ". 범주형 컬럼의 결측도 포함한다.",
                    steps=["데이터 분석 › 기초정보분석 → 데이터 범위 전체, 컬럼 전체 선택 → [분석하기]", "변수별 카드의 <b>missing</b>이 0보다 큰 컬럼 이름을 모두 적는다"]))
    m = pyops.col_stats(df[OUT])["mean"]
    q.append(q_num(5, f"타깃 {C(OUT)}의 <b>평균(mean)</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.", m, 2, "기초정보분석",
                   explain=f"mean ≈ {m:.4f}.", steps=st_basic(FILE, OUT, "mean")))
    tv, tn, tpct = top_ratio(df["customer_type"])
    q.append(q_text(5, f"{C('customer_type')}에서 <b>가장 많은 고객 유형</b>을 값 그대로 쓰시오.", tv, "기초정보분석",
                    explain=f"최빈값 표 1위 {tv}: {tn}명({tpct:.2f}%).", steps=st_basic(FILE, "customer_type", "최빈값 1위")))
    num = [x for x in df.columns if pyops.is_numeric(df[x])]
    corr = df[num].corr()[OUT].drop(OUT)
    top = corr.idxmax()
    assert top == "drama_amount_won" and corr.drop(top).max() < corr[top] - 0.1, corr
    opts = ["comedy_amount_won", "drama_amount_won", "total_purchase_cnt", "region"]
    q.append(q_choice(10, f"히트맵(전체 데이터, 수치형 컬럼 전체)을 그렸을 때, <b>아래 보기 중에서</b> 타깃 {C(OUT)}와 <b>양(+)의 상관계수가 가장 큰</b> 변수는?",
                      [C(o) for o in opts], C(top), "데이터 시각화",
                      explain="상관계수: " + ", ".join(f"{k} {corr[k]:+.3f}" for k in corr.index) + f". {C('region')}은 문자형이라 히트맵에 없다.",
                      steps=st_heat(FILE)))
    b = pyops.box_stats(df.loc[df["customer_type"] == "개인", "monthly_income_10k"])
    allmed = pyops.col_stats(df["monthly_income_10k"])["median"]
    q.append(q_num(5, f"박스차트(X={C('customer_type')}, Y={C('monthly_income_10k')})에서 <b>개인</b> 고객의 월 소득 중앙값을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   b["median"], 2, "데이터 시각화",
                   explain=f"개인 상자의 median ≈ {b['median']:.4f}. X 없이 그린 전체 median({allmed:.2f})을 답하면 오답이다.",
                   steps=st_box(FILE, "monthly_income_10k", "customer_type", item="median")))
    b = pyops.box_stats(df.loc[df["device_type"] == "Mobile", "comedy_amount_won"])
    q.append(q_num(5, f"박스차트(X={C('device_type')}, Y={C('comedy_amount_won')})로 기기별 코미디 구매 금액을 확인하고, <b>Mobile</b> 기기를 사용하는 고객 집단의 1사분위수(Q1)를 쓰시오. (소수점이 있으면 셋째 자리에서 반올림하여 둘째 자리까지)",
                   b["q1"], 2, "데이터 시각화", explain=f"Mobile 상자의 q1 = {b['q1']:,.2f}. 결측(device_type 빈 값) 행은 상자에 들어가지 않는다.",
                   steps=st_box(FILE, "comedy_amount_won", "device_type", item="q1")))
    b = pyops.box_stats(df.loc[df["customer_type"] == "기업", "drama_amount_won"])
    iqr = b["q3"] - b["q1"]
    q.append(q_num(5, f"박스차트(X={C('customer_type')}, Y={C('drama_amount_won')})로 고객 유형이 <b>기업</b>인 고객들의 드라마 구매 금액 분포를 확인하고, 해당 집단의 IQR(Q3 − Q1)을 쓰시오. (소수점이 있으면 셋째 자리에서 반올림하여 둘째 자리까지)",
                   iqr, 2, "데이터 시각화",
                   explain=f"기업 상자: q3 {b['q3']:,.2f} − q1 {b['q1']:,.2f} = {iqr:,.2f}. 차트에 IQR이 직접 나오지 않으므로 직접 뺀다.",
                   steps=st_box(FILE, "drama_amount_won", "customer_type", item="q1, q3") + ["Q3 − Q1 계산"]))
    hb = pyops.histogram(df["membership_months"])
    lo_v = 22
    assert hb["width"] == 1, hb["width"]
    i = int(round((lo_v - hb["start"]) / hb["width"]))
    assert abs(hb["start"] + i * hb["width"] - lo_v) < 1e-9
    lab = bin_label(hb["start"], hb["width"], i)
    cnt_bin = int(hb["counts"][i])
    q.append(q_num(5, f"분포차트로 {C('membership_months')}를 그렸을 때, 가입 기간이 <b>{lab}</b>인 구간 막대의 고객 수(count)를 쓰시오.",
                   cnt_bin, 0, "데이터 시각화",
                   explain=f"분포차트 구간 폭은 {hb['width']:g}개월이고 구간은 '이상~미만'이다. {lab} 막대의 count = {cnt_bin}. 경계값({lo_v + hb['width']:g}개월)은 다음 구간에 들어간다.",
                   steps=st_dist(FILE, "membership_months") + [f"{lab} 막대의 count 확인"]))
    q3o = pyops.col_stats(df["monthly_income_10k"])["q3"]
    q3n = pyops.col_stats(p1["monthly_income_10k_IM"])["q3"]
    q.append(q_num(5, f"아래처럼 {C('monthly_income_10k')}의 결측치를 대체하고 가공 데이터를 저장했다. {C('monthly_income_10k_IM')}의 <b>Q3</b>를 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   q3n, 2, "데이터 가공", bullets=process_bullets(OPS[:1], FILE),
                   explain=f"중앙값 {allmed:g}로 결측 {int(df['monthly_income_10k'].isna().sum())}개를 채우면 Q3가 {q3o:.2f}(원본) → {q3n:.4f}로 바뀐다.",
                   steps=st_proc(FILE, OPS[:1]) + [f"기초정보분석 → {C(fp)} · {C('monthly_income_10k_IM')} → <b>q3</b>"]))
    tv, tn, tpct = top_ratio(p2["device_type_IM"])
    _, on, opct = top_ratio(df["device_type"])
    q.append(q_num(10, f"이어서 {C('device_type')}의 결측치를 아래처럼 대체하고 저장했다. {C('device_type_IM')}의 <b>최빈값 비율(%)</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   tpct, 2, "데이터 가공", bullets=process_bullets(OPS[1:2], fp),
                   explain=f"({on}+{tn - on})/{len(p2)}×100 ≈ {tpct:.4f}%. 원본 비율 {opct:.2f}%와 다르다. {C('region')}의 결측은 대체하지 않고 이후 학습에서 제외한다.",
                   steps=st_proc(fp, OPS[1:2]) + [f"기초정보분석 → {C('device_type_IM')} → 최빈값 표의 <b>비율</b>"]))
    nr, nc = len(proc), len(proc.columns)
    lo, hi = pyops.iqr_bounds(p2["comedy_amount_won"], 3)
    q.append(q_text(10, f"이어서 아래 가공을 차례로 수행하고 저장했다. 지금까지의 가공이 모두 반영된 데이터의 <b>행 수와 컬럼 수</b>를 '행, 열' 형식으로 쓰시오. (예: 1234, 9)",
                    f"{nr}, {nc}", "데이터 가공", bullets=process_bullets(OPS[2:], fp),
                    explain=f"iqr_filter(multiplier 3)는 {lo:,.1f} 미만·{hi:,.1f} 초과 행을 지워 {len(p2)} → {nr}행. 컬럼: 원본 {len(df.columns)} + _IM 2 + 원-핫 {len(OH)} − 삭제 1 = {nc}개.",
                    steps=st_proc(fp, OPS[2:]) + ["기초정보분석 → 데이터 정보의 <b>num_of_obs</b>, <b>num_of_var</b>"]))
    picks = ["lr", "knn", "dt"]
    rows = [r for r in ml["rows"] if r["index"] in picks]
    bst = best(rows, "RMSE", lower=True)
    q.append(q_choice(10, "최종 가공 데이터로 아래와 같이 머신러닝 학습을 했다. 다음 세 모델 중 <b>RMSE 기준으로 성능이 가장 좋은</b> 모델은?",
                      [r["model"] for r in rows], bst["model"], "머신러닝", bullets=ml_bullets(t, fp),
                      explain="RMSE: " + ", ".join(f"{r['model']} {r['metrics']['RMSE']:.4f}" for r in rows)
                              + f". RMSE는 오차라 <b>작을수록</b> 좋다. {C('region')}·{C('device_type')}·{C('monthly_income_10k')}는 제외하고, 이상치 제외 여부를 '제외'로 바꾸고 이상치 제외 범위를 0.15(15%)로 맞춘다.",
                      steps=st_ml(fp, OUT, "RMSE") + ["이상치 제외 여부 <b>제외</b> → 이상치 제외 범위 <b>0.15</b>, 학습 데이터 비율 <b>0.8</b>"]))
    mse = dl["metrics"]["loss"]
    q.append(q_num(10, f"아래 조건으로 딥러닝 학습을 하고 <b>[모델 저장]</b>했다. 결과의 {C('mean_squared_error')}(=loss)를 소수점 다섯째 자리에서 반올림하여 넷째 자리까지 쓰시오.",
                   mse, 4, "딥러닝", bullets=dl_bullets(t, fp),
                   explain=f"mean_squared_error ≈ {mse:.4f} (mean_absolute_error {dl['metrics']['mean_absolute_error']:.4f}, r2 {dl['metrics']['r2']:.4f}). "
                           "Output 컬럼 설정의 활성함수 칸을 <b>linear</b>로, FC 레이어 수 3·크기 64, 학습률 0.005로 바꾼다.",
                   steps=st_dl(fp, OUT, ["Output 컬럼: 데이터 유형 <b>Numerical</b>, 활성함수 <b>linear</b>, FC 레이어 수 <b>3</b>, 크기 <b>64</b>, 드롭아웃 0",
                                         f"{C('device_type_IM')} 인코더 <b>sparse</b>", "Epochs 15, Batch Size 128, Learning Rate <b>0.005</b>"])))
    lr = next(r for r in ml["rows"] if r["index"] == "lr")
    pv = lr_predict(lr, SIM)
    vals = ", ".join(f"{C(k)}={v}" for k, v in sorted(SIM.items()))  # 시뮬레이션 입력 칸과 같은 순서(알파벳순)
    q.append(q_num(5, "13번과 같은 조건에서 ML 모델을 <b>Linear Regression 하나만</b> 선택해 학습하고 [모델 저장]한 뒤, AI 모델 활용의 시뮬레이션으로 아래 고객의 총 소비 금액을 예측했다. 예측값을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   pv, 2, "AI 모델 활용", bullets=[vals],
                   explain=f"Linear Regression 예측값 ≈ {pv:.4f}(만원). 원-핫 컬럼은 기업만 1, 결측 대체 컬럼은 _IM 칸에 입력한다.",
                   steps=["13번 조건 그대로 ML 모델 선택에서 <b>Linear Regression만</b> 남기고 [학습 시작] → <b>[모델 저장]</b>", "AI 모델 활용 → 저장한 머신러닝 모델 선택 → 활용 선택 <b>시뮬레이션</b>",
                          "제시된 값을 모두 입력 → [시뮬레이션] → 예측값 확인"]))
    return q
