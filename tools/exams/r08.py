"""교재 실전형 B-1 — 콘텐츠 서비스 우수 고객 예측 (분류). 이패스 교재 실전 모의고사 1회의 출제 구조를 따라 자체 데이터로 재구성."""
import numpy as np
import pandas as pd

from .base import (C, inject_missing, process_bullets, ml_bullets, dl_bullets, pyops, best,  # noqa: F401
                   q_num, q_choice, q_text, q_task, top_ratio, st_basic, st_box, st_heat, st_proc, st_ml, st_dl, st_use)

INFO = {"label": "교재 B · 1회", "group": "교재 실전형 B",
        "source": "이패스 AICE BASIC 교재 실전 모의고사 1회의 문항을 1:1로 옮김(묻는 내용·조건 동일) · 데이터와 문장은 자체 제작"}
FILE = "customer_usage.csv"
OUT = "high_value"
TYPES = ["개인", "기업", "공공기관", "교육기관"]
OH = [f"customer_type_{t}" for t in TYPES]
META = {
    "title": "콘텐츠 서비스 우수 고객 예측 (분류)", "task": "classification", "target": OUT, "file": FILE,
    "scenario": "영상 콘텐츠 서비스 회사는 매출 기여도가 큰 우수 고객을 미리 찾아 맞춤 혜택을 주려 한다. 고객 유형·나이·월 소득·가입 기간·누적 구매 건수·장르별(드라마·코미디) 구매 금액·주 이용 기기를 모았다. 데이터 1행은 고객 1명이다.",
    "mission": "고객의 특성과 이용·구매 기록으로 우수 고객 여부(high_value: 1=우수, 0=일반)를 예측하는 AI 모델을 만든다.",
    "columns": [
        ["customer_type", "고객 유형(개인/기업/공공기관/교육기관)"], ["age", "나이"], ["monthly_income_10k", "월 소득(만원)"],
        ["membership_months", "가입 기간(개월)"], ["total_purchase_cnt", "누적 콘텐츠 구매 건수"],
        ["drama_amount_won", "드라마 구매 금액(원)"], ["comedy_amount_won", "코미디 구매 금액(원)"],
        ["device_type", "주 이용 기기(Mobile/PC/Tablet)"], ["high_value", "우수 고객 여부(1=우수, 0=일반) — 타깃"],
    ],
}
OPS = [{"type": "impute", "col": "monthly_income_10k", "strategy": "median"},
       {"type": "impute", "col": "device_type", "strategy": "most_frequent"},
       {"type": "filter", "col": "comedy_amount_won", "method": "iqr"},
       {"type": "encode", "col": "customer_type", "method": "onehot"},
       {"type": "drop", "col": "customer_type"}]
INPUTS = ["age", "monthly_income_10k_IM", "membership_months", "total_purchase_cnt", "drama_amount_won",
          "comedy_amount_won", "device_type_IM"] + OH
CATS = ["device_type_IM"]
SIM = {"age": 29, "monthly_income_10k_IM": 288.5, "membership_months": 6, "total_purchase_cnt": 2,
       "drama_amount_won": 64000, "comedy_amount_won": 41000, "device_type_IM": "Mobile",
       "customer_type_개인": 1, "customer_type_기업": 0, "customer_type_공공기관": 0, "customer_type_교육기관": 0}
TRAIN = {
    "process_ops": OPS,
    "ml": {"out": OUT, "dtype": "Categorical", "inputs": INPUTS, "ratio": 0.8, "cv": "stratifiedkfold", "folds": 10,
           "imbalance": "없음", "outlier": "포함", "models": ["lr", "dt", "rf"]},
    "dl": {"out": OUT, "outType": "Category", "inputs": INPUTS,
           "outCfg": {"activation": "sigmoid", "fcLayers": 1, "fcSize": 128, "dropout": 0},
           "encoders": {c: ("sparse" if c in CATS else "passthrough") for c in INPUTS},
           "epochs": 20, "batch": 64, "earlyStop": 5, "optimizer": "adam", "lr": 0.001},
    "sims": [SIM],
}


def gen(seed: int = 4101) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 8000
    ctype = rng.choice(TYPES, n, p=[0.40, 0.33, 0.18, 0.09])
    age = np.clip(np.round(rng.normal(41, 11, n) + (ctype == "기업") * 3 - (ctype == "교육기관") * 2), 19, 72).astype(int)
    inc_b = pd.Series(ctype).map({"개인": 320, "기업": 410, "공공기관": 380, "교육기관": 350}).to_numpy()
    device = rng.choice(["Mobile", "PC", "Tablet"], n, p=[0.48, 0.44, 0.08])
    income = np.round(np.clip(rng.normal(inc_b + (device == "Tablet") * 35 + (age - 41) * 2.2, 120, n), 80, 1100), 1)
    member = np.clip(np.round(rng.gamma(2.0, 14, n)), 1, 150).astype(int)
    cnt_b = pd.Series(ctype).map({"개인": 0.0, "기업": 1.2, "공공기관": 0.6, "교육기관": 0.3}).to_numpy()
    cnt = rng.poisson(0.6 + member * 0.17 + cnt_b)
    drama = np.round(rng.lognormal(np.log(90000), 0.75, n) * (1 + cnt * 0.07), -1).astype(int)
    comedy = np.round(rng.lognormal(np.log(80000), 0.55, n) * (1 + cnt * 0.04), -1).astype(int)
    spend = drama + comedy
    org = np.isin(ctype, ["기업", "공공기관"])
    rule = ((cnt >= 7) & (spend >= 260000)) | (org & (member >= 45) & (spend >= 200000)) | ((income >= 520) & (cnt >= 5))
    hv = np.where(rng.random(n) < 0.03, 1 - rule, rule).astype(int)  # 규칙 + 3% 잡음
    df = pd.DataFrame({"customer_type": ctype, "age": age, "monthly_income_10k": income, "membership_months": member,
                       "total_purchase_cnt": cnt, "drama_amount_won": drama, "comedy_amount_won": comedy,
                       "device_type": device, OUT: hv})
    return inject_missing(rng, df, {"monthly_income_10k": 0.029, "device_type": 0.02})


def questions(c):
    df, meta, t, proc, ml, dl = c
    fp = FILE.replace(".csv", "_processed.csv")
    p1, p2, p3 = (pyops.apply_ops(df, OPS[:k]) for k in (1, 2, 3))
    q = []
    q.append(q_task("classification", OUT))
    miss = [x for x in df.columns if df[x].isna().any()]
    ans = ", ".join(miss)
    q.append(q_text(5, "기초정보분석에서 <b>결측치가 하나라도 있는 컬럼</b>의 이름을 모두 쓰시오. (여러 개면 쉼표로 구분, 예: col_a, col_b)", ans, "기초정보분석",
                    accept=[", ".join(reversed(miss))],
                    explain="컬럼별 missing: " + ", ".join(f"{x} {int(df[x].isna().sum())}개" for x in miss) + ". 나머지 컬럼은 missing 0. 데이터 범위를 전체로 두고 확인한다.",
                    steps=["데이터 분석 › 기초정보분석 → 데이터 범위 전체, 컬럼 전체 선택 → [분석하기]", "변수별 카드의 <b>missing</b>이 0보다 큰 컬럼을 모두 찾는다"]))
    sd = {x: pyops.col_stats(df[x])["sd"] for x in ("drama_amount_won", "comedy_amount_won")}
    big = max(sd, key=sd.get)
    q.append(q_choice(5, f"{C('drama_amount_won')}와 {C('comedy_amount_won')} 중 <b>표준편차가 더 큰</b> 컬럼은?",
                      [C("drama_amount_won"), C("comedy_amount_won")], C(big), "기초정보분석", keep_order=True,
                      explain="sd: " + ", ".join(f"{k} {v:,.2f}" for k, v in sd.items()) + ". 평균이 아니라 sd 항목을 비교한다.",
                      steps=st_basic(FILE, "drama_amount_won, comedy_amount_won", "sd")))
    tv, tn, tpct = top_ratio(df["customer_type"])
    q.append(q_text(5, f"{C('customer_type')}에서 <b>최빈값에 해당하는 고객 유형의 이름</b>과 그 <b>고객 수</b>를 쓰시오. (예: 학생, 120)", f"{tv}, {tn}", "기초정보분석",
                    explain=f"최빈값 표 1위 {tv}: 빈도 {tn}명 (비율 {tpct:.2f}%). 비율(%)이 아니라 개수를 쓴다.",
                    steps=st_basic(FILE, "customer_type", "최빈값 표의 값·빈도")))
    num = [x for x in df.columns if pyops.is_numeric(df[x])]
    corr = df[num].corr()["total_purchase_cnt"].drop("total_purchase_cnt")
    opts = ["membership_months", "drama_amount_won", "age", "customer_type"]
    top = corr.idxmax()
    assert top == "membership_months" and corr.drop(top).max() < corr[top] - 0.1, corr
    q.append(q_choice(10, f"히트맵(전체 데이터, 수치형 컬럼 전체)을 그렸을 때, <b>아래 보기 중에서</b> {C('total_purchase_cnt')}와 <b>양(+)의 상관계수가 가장 큰</b> 변수는?",
                      [C(o) for o in opts], C(top), "데이터 시각화",
                      explain="상관계수: " + ", ".join(f"{k} {corr[k]:+.3f}" for k in corr.index) + ". 자기 자신(1.0)은 제외한다. "
                              f"{C('customer_type')}은 문자형(범주형)이라 히트맵에 나오지 않는다.",
                      steps=st_heat(FILE)))
    b = pyops.box_stats(df.loc[df["customer_type"] == "개인", "total_purchase_cnt"])
    q.append(q_num(5, f"박스차트(X={C('customer_type')}, Y={C('total_purchase_cnt')})에서 <b>개인</b> 고객의 중앙값(median)을 쓰시오. (소수점이 있으면 셋째 자리에서 반올림하여 둘째 자리까지)",
                   b["median"], 2, "데이터 시각화", explain=f"개인 상자의 가운데 선 median = {b['median']:g}.",
                   steps=st_box(FILE, "total_purchase_cnt", "customer_type", item="median")))
    b = pyops.box_stats(df.loc[df["device_type"] == "Tablet", "monthly_income_10k"])
    q.append(q_num(5, f"박스차트(X={C('device_type')}, Y={C('monthly_income_10k')})에서 <b>Tablet</b> 그룹의 1사분위수(Q1)를 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   b["q1"], 2, "데이터 시각화",
                   explain=f"Tablet 상자의 아래쪽 경계 q1 ≈ {b['q1']:.4f}. 수염 끝 lower fence({b['lowerfence']:.2f})와 헷갈리지 않는다.",
                   steps=st_box(FILE, "monthly_income_10k", "device_type", item="q1")))
    b = pyops.box_stats(df.loc[df[OUT] == 1, "drama_amount_won"])
    iqr = b["q3"] - b["q1"]
    q.append(q_num(5, f"박스차트(X={C(OUT)}, Y={C('drama_amount_won')})에서 우수 고객 여부가 <b>1</b>인 고객들의 드라마 구매 금액 <b>IQR(Q3 − Q1)</b>을 구하시오. (소수점이 있으면 셋째 자리에서 반올림하여 둘째 자리까지)",
                   iqr, 2, "데이터 시각화", explain=f"1 상자의 q3 {b['q3']:,.2f} − q1 {b['q1']:,.2f} = {iqr:,.2f}. 차트에 IQR이 직접 나오지 않으므로 직접 뺀다.",
                   steps=st_box(FILE, "drama_amount_won", OUT, item="q1, q3") + ["Q3 − Q1 계산"]))
    q3o = pyops.col_stats(df["monthly_income_10k"])["q3"]
    q3n = pyops.col_stats(p1["monthly_income_10k_IM"])["q3"]
    med = pyops.col_stats(df["monthly_income_10k"])["median"]
    q.append(q_num(5, f"아래처럼 {C('monthly_income_10k')}의 결측치를 대체하고 가공 데이터를 저장했다. 새로 생긴 {C('monthly_income_10k_IM')}의 <b>Q3</b>를 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   q3n, 2, "데이터 가공", bullets=process_bullets(OPS[:1], FILE),
                   explain=f"결측 {int(df['monthly_income_10k'].isna().sum())}개가 중앙값 {med:g}로 채워져 분포 가운데가 두꺼워진다 → Q3 {q3o:.2f}(원본) → {q3n:.4f}(대체 후).",
                   steps=st_proc(FILE, OPS[:1]) + [f"기초정보분석 → {C(fp)} · {C('monthly_income_10k_IM')} → <b>q3</b>"]))
    tv, tn, tpct = top_ratio(p2["device_type_IM"])
    _, on, opct = top_ratio(df["device_type"])
    q.append(q_num(10, f"이어서 {C('device_type')}의 결측치를 아래처럼 대체하고 저장했다. {C('device_type_IM')}의 <b>최빈값 비율(%)</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   tpct, 2, "데이터 가공", bullets=process_bullets(OPS[1:2], fp),
                   explain=f"최빈값 {tv}가 결측 {int(df['device_type'].isna().sum())}개만큼 늘어난다: ({on}+{tn - on})/{len(p2)}×100 ≈ {tpct:.4f}%. 원본 {C('device_type')}의 비율 {opct:.2f}%를 답하면 오답이다.",
                   steps=st_proc(fp, OPS[1:2]) + [f"기초정보분석 → {C('device_type_IM')} → 최빈값 표의 <b>비율</b>"]))
    lo, hi = pyops.iqr_bounds(p2["comedy_amount_won"])
    q.append(q_num(5, f"이어서 {C('comedy_amount_won')}의 이상치를 아래처럼 제거하고 저장했다. 남은 데이터의 <b>전체 행 수</b>를 쓰시오.",
                   len(p3), 0, "데이터 가공", bullets=process_bullets(OPS[2:3], fp),
                   explain=f"iqr_filter(1.5×IQR)는 Q1−1.5·IQR ≈ {lo:,.1f} 미만, Q3+1.5·IQR ≈ {hi:,.1f} 초과 행을 지운다: {len(p2)} − {len(p2) - len(p3)} = {len(p3)}행.",
                   steps=st_proc(fp, OPS[2:3]) + ["기초정보분석 → 데이터 정보의 <b>num_of_obs</b>"]))
    ncol = len(proc.columns)
    q.append(q_num(10, f"이어서 {C('customer_type')}을 원-핫 인코딩하고 원본 {C('customer_type')} 컬럼은 삭제한 뒤 저장했다. 지금까지의 가공이 모두 반영된 데이터의 <b>전체 컬럼 수</b>를 쓰시오.",
                   ncol, 0, "데이터 가공", bullets=process_bullets(OPS[3:], fp),
                   explain=f"원본 {len(df.columns)}개 + _IM 2개 + 원-핫 {len(OH)}개(" + ", ".join(OH) + f") − 삭제 1개 = {ncol}개. 앞 문항에서 만든 _IM 컬럼까지 누적해서 센다.",
                   steps=st_proc(fp, OPS[3:]) + ["기초정보분석 → 데이터 정보의 <b>num_of_var</b>"]))
    picks = ["lr", "dt", "rf"]
    rows = [r for r in ml["rows"] if r["index"] in picks]
    bst = best(rows, "Accuracy")
    q.append(q_choice(10, "최종 가공 데이터로 아래와 같이 머신러닝 학습을 했다. 다음 세 모델 중 <b>Accuracy 평균</b>이 가장 높은 모델은?",
                      [r["model"] for r in rows], bst["model"], "머신러닝", bullets=ml_bullets(t, fp),
                      explain=f"{C(OUT)}는 0/1 정수라 Numeric으로 자동 지정된다 → <b>Categorical</b>로 바꿔야 분류로 학습된다. 결측 원본({C('monthly_income_10k')}, {C('device_type')})은 제외. Accuracy: "
                              + ", ".join(f"{r['model']} {r['metrics']['Accuracy']:.4f}" for r in rows) + ".",
                      steps=st_ml(fp, OUT, "Accuracy")))
    acc = dl["metrics"]["accuracy"]
    q.append(q_num(10, f"아래 조건으로 딥러닝 학습을 하고 <b>[모델 저장]</b>했다. 결과의 {C('accuracy')}를 소수점 다섯째 자리에서 반올림하여 넷째 자리까지 쓰시오.",
                   acc, 4, "딥러닝", bullets=dl_bullets(t, fp),
                   explain=f"accuracy ≈ {acc:.4f}. Output 데이터 유형을 Numerical에서 <b>Category</b>로 바꾸고, 활성함수는 <b>Output 컬럼 설정의 활성함수</b> 칸을 sigmoid로 바꾼다(Category 선택 시 기본값은 softmax). Batch Size 64를 놓치지 않는다.",
                   steps=st_dl(fp, OUT, ["Output 컬럼: 데이터 유형 <b>Category</b>, 활성함수 <b>sigmoid</b>, FC 레이어 수 1, 크기 128, 드롭아웃 0",
                                         f"{C('device_type_IM')} 인코더 <b>sparse</b>", "Epochs 20, Batch Size <b>64</b>"])))
    pred = dl["sims"][0]["pred"]
    vals = ", ".join(f"{C(k)}={v}" for k, v in sorted(SIM.items()))  # 시뮬레이션 입력 칸과 같은 순서(알파벳순)
    q.append(q_choice(5, "저장한 딥러닝 모델로 아래 고객을 시뮬레이션했을 때 예측 결과는?",
                      ["1 (우수 고객)", "0 (일반 고객)"], "1 (우수 고객)" if str(pred) == "1" else "0 (일반 고객)", "AI 모델 활용",
                      bullets=[vals], keep_order=True,
                      explain=f"시뮬레이션 결과 {C(OUT + '_predictions')} = {pred} (probability {dl['sims'][0]['proba']:.4f}). 가입 기간이 짧고 구매가 적은 고객이다. "
                              "원-핫 컬럼은 해당 유형만 1, 나머지는 0으로 넣고, 결측을 채운 컬럼은 _IM 칸에 입력한다.",
                      steps=st_use("시뮬레이션") + ["제시된 값을 모두 입력 → [시뮬레이션]"]))
    return q
