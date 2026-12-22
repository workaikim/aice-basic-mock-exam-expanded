"""교재 실전형 B-5 — 금융 대출 장기 연체 (분류·불균형). 이패스 교재 실전 모의고사 5회의 출제 구조를 따라 자체 데이터로 재구성."""
import numpy as np
import pandas as pd

from .base import (C, inject_missing, process_bullets, ml_bullets, dl_bullets, pyops, best, op_line,  # noqa: F401
                   q_num, q_choice, q_text, q_task, hist_q, st_basic, st_box, st_dist, st_heat, st_proc, st_ml, st_dl, st_use)

INFO = {"label": "교재 B · 5회", "group": "교재 실전형 B",
        "source": "이패스 AICE BASIC 교재 실전 모의고사 5회의 문항을 1:1로 옮김(묻는 내용·조건 동일) · 데이터와 문장은 자체 제작"}
FILE = "loan_delinquency.csv"
OUT = "delinquent_90d"
META = {
    "title": "금융 대출 장기 연체 예측 (분류)", "task": "classification", "target": OUT, "file": FILE,
    "scenario": "저축은행 여신심사팀은 대출 뒤 장기 연체로 이어질 고객을 미리 가려내 심사 기준을 보완하려 한다. 대출 고객의 인적 사항(나이·성별·지역·직업·주거 형태), 소득·근속 연수·신용점수, 보유 대출·DTI·카드 한도 사용률, 대출 목적·금액·금리·기간, 최근 연체 횟수를 모았다. 연체 고객은 전체의 일부인 불균형 데이터다. 데이터 1행은 대출 1건이다.",
    "mission": "대출 고객 정보로 90일 이상 장기 연체 여부(delinquent_90d: 1=연체, 0=정상)를 예측하는 AI 모델을 만든다.",
    "columns": [
        ["age", "나이"], ["gender", "성별(남/여)"], ["region", "거주 지역"],
        ["job_type", "직업 형태(사무직/전문직/자영업/생산직/무직)"], ["housing_type", "주거 형태(자가/전세/월세)"],
        ["monthly_income_10k", "월소득(만원)"], ["employment_years", "근속 연수(년)"], ["credit_score", "신용점수"],
        ["existing_loan_cnt", "보유 대출 건수"], ["dti_pct", "총부채상환비율 DTI(%)"],
        ["avg_utilization_pct", "카드 평균 한도 사용률(%)"],
        ["loan_purpose", "대출 목적(주택/생활비/사업/기타/학자금/자동차)"], ["loan_amount_10k", "대출 금액(만원)"],
        ["interest_rate_pct", "대출 금리(%)"], ["term_months", "대출 기간(개월)"],
        ["late_payments_12m", "최근 12개월 연체 횟수"], ["delinquent_90d", "90일 이상 연체 여부(1=연체, 0=정상) — 타깃"],
    ],
}
OPS = [{"type": "impute", "col": "monthly_income_10k", "strategy": "median"},
       {"type": "impute", "col": "credit_score", "strategy": "constant", "fill": 600},
       {"type": "impute", "col": "employment_years", "strategy": "mean"},
       {"type": "drop", "col": "region"},
       {"type": "drop", "col": "gender"},
       {"type": "filter", "col": "employment_years_IM", "method": "percentile", "lower": 0.05, "upper": 0.99},
       {"type": "kbins", "col": "credit_score_IM", "strategy": "uniform", "n_bins": 10}]
INPUTS = ["age", "job_type", "housing_type", "monthly_income_10k_IM", "employment_years_IM", "credit_score_IM_KD2",
          "existing_loan_cnt", "dti_pct", "avg_utilization_pct", "loan_purpose", "loan_amount_10k", "interest_rate_pct",
          "term_months", "late_payments_12m"]
CATS = ["job_type", "housing_type", "loan_purpose"]
SIM = {"age": 32, "job_type": "전문직", "housing_type": "전세", "monthly_income_10k_IM": 312, "employment_years_IM": 3.2,
       "credit_score_IM_KD2": 4, "existing_loan_cnt": 2, "dti_pct": 42.65, "avg_utilization_pct": 55.76,
       "loan_purpose": "주택", "loan_amount_10k": 781, "interest_rate_pct": 11.83, "term_months": 36, "late_payments_12m": 1}
TRAIN = {
    "process_ops": OPS,
    "ml": {"out": OUT, "dtype": "Categorical", "inputs": INPUTS, "ratio": 0.7, "cv": "stratifiedkfold", "folds": 10,
           "imbalance": "없음", "outlier": "포함", "models": ["knn", "rf", "lightgbm"]},
    "dl": {"out": OUT, "outType": "Category", "inputs": INPUTS,
           "outCfg": {"activation": "sigmoid", "fcLayers": 3, "fcSize": 128, "dropout": 0.2},
           "encoders": {c: ("sparse" if c in CATS else "passthrough") for c in INPUTS},
           "epochs": 15, "batch": 128, "earlyStop": 5, "optimizer": "adam", "lr": 0.005},
    "sims": [SIM],
}


def gen(seed: int = 3501) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 7000
    age = rng.integers(21, 70, n)
    gender = rng.choice(["남", "여"], n, p=[0.55, 0.45])
    region = rng.choice(["서울", "경기", "부산", "대구", "광주", "기타"], n, p=[0.24, 0.27, 0.12, 0.10, 0.08, 0.19])
    job = rng.choice(["사무직", "전문직", "자영업", "생산직", "무직"], n, p=[0.36, 0.16, 0.18, 0.20, 0.10])
    housing = rng.choice(["자가", "전세", "월세"], n, p=[0.35, 0.35, 0.30])
    js = pd.Series(job)
    inc_b = js.map({"사무직": 420, "전문직": 580, "자영업": 410, "생산직": 330, "무직": 150}).to_numpy()
    income = np.round(np.clip(inc_b + (age - 40) * 2.5 + (gender == "남") * 25 + rng.normal(0, 95, n), 60, 990), 1)
    emp = np.where(job == "무직", rng.gamma(1.2, 0.8, n), rng.gamma(2.0, 4.2, n) + (age - 21) * 0.08)
    emp = np.round(np.clip(emp, 0, 40), 1)
    credit = np.round(np.clip(rng.normal(715, 80, n) + (income - 400) * 0.12 - (job == "무직") * 40, 415, 900))
    loans = np.clip(rng.poisson(1.3, n), 0, 8)
    dti = np.round(np.clip(rng.normal(35, 14.5, n) + loans * 1.5, 1, 95), 2)
    util = np.round(np.clip(rng.normal(46, 21, n) - (credit - 715) * 0.05, 0, 100), 2)
    purpose = rng.choice(["주택", "생활비", "사업", "기타", "학자금", "자동차"], n, p=[0.25, 0.25, 0.15, 0.12, 0.10, 0.13])
    amt_b = pd.Series(purpose).map({"주택": 2000, "생활비": 500, "사업": 1500, "기타": 600, "학자금": 400, "자동차": 1200}).to_numpy()
    amount = np.round(rng.lognormal(np.log(amt_b), 0.55)).astype(int)
    rate = np.round(np.clip(9.5 - 0.024 * (credit - 715) + (job == "무직") * 1.2 + rng.normal(0, 1.45, n), 3.5, 19.9), 2)
    term = np.empty(n, int)
    for jn, (vals, pr) in {"사무직": ([12, 24, 36, 48, 60], [0.05, 0.28, 0.30, 0.27, 0.10]),
                           "전문직": ([12, 24, 36, 48, 60], [0.10, 0.25, 0.30, 0.20, 0.15]),
                           "자영업": ([12, 24, 36, 48, 60], [0.20, 0.30, 0.25, 0.15, 0.10]),
                           "생산직": ([12, 24, 36, 48, 60], [0.15, 0.30, 0.30, 0.15, 0.10]),
                           "무직": ([12, 24, 36, 60], [0.55, 0.35, 0.07, 0.03])}.items():
        m = job == jn
        term[m] = rng.choice(vals, m.sum(), p=pr)
    # 사무직 장기 대출 몇 건 (72·84는 경계 안, 90·96·108·120은 위쪽 이상치)
    term[np.flatnonzero(job == "사무직")[:6]] = [72, 84, 90, 96, 108, 120]
    late = rng.poisson(np.clip(0.4 + (util - 46) * 0.012 - (credit - 715) * 0.004, 0.02, None))
    logit = (-3.5 + 0.75 * late - 0.012 * (credit - 715) + 0.03 * (dti - 37) + 0.02 * (util - 46) + 0.15 * loans
             + (job == "무직") * 0.8 - 0.002 * (income - 400) + 0.12 * (rate - 9.5) + rng.normal(0, 0.3, n))
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({"age": age, "gender": gender, "region": region, "job_type": job, "housing_type": housing,
                       "monthly_income_10k": income, "employment_years": emp, "credit_score": credit,
                       "existing_loan_cnt": loans, "dti_pct": dti, "avg_utilization_pct": util, "loan_purpose": purpose,
                       "loan_amount_10k": amount, "interest_rate_pct": rate, "term_months": term,
                       "late_payments_12m": late, OUT: y})
    return inject_missing(rng, df, {"monthly_income_10k": 0.018, "employment_years": 0.012, "credit_score": 0.0085})


def questions(c):
    df, meta, t, proc, ml, dl = c
    fp = FILE.replace(".csv", "_processed.csv")
    q = []
    # 1
    q.append(q_task("classification", OUT))
    # 2 결측 최다 수치형 변수의 결측 수
    miss = {k: int(v) for k, v in df.isna().sum().items() if v and pyops.is_numeric(df[k])}
    top = max(miss, key=miss.get)
    srt = sorted(miss.values())
    assert srt[-1] > srt[-2]
    q.append(q_text(5, "결측값이 <b>가장 많은</b> 수치형 변수의 이름과 결측 개수를 쓰시오. (예: age, 12)", f"{top}, {miss[top]}", "기초정보분석",
                    accept=[f"{top} {miss[top]}", f"{top},{miss[top]}개", f"{top}, {miss[top]}개"],
                    explain="수치형 변수의 missing: " + ", ".join(f"{k} {v}개" for k, v in miss.items()) + f" → {top}, {miss[top]}.",
                    steps=["데이터 분석 › 기초정보분석 → 전체 컬럼 선택, 데이터 범위 = 전체 행 수 → [분석하기]",
                           "각 카드의 <b>missing</b> 비교 (데이터 정보의 missing_cell은 전체 합계라 쓰지 않는다)"]))
    # 3 표준편차 더 작은 쪽
    sds = {k: pyops.col_stats(df[k])["sd"] for k in ("dti_pct", "avg_utilization_pct")}
    small = min(sds, key=sds.get)
    q.append(q_choice(5, f"{C('dti_pct')}와 {C('avg_utilization_pct')} 중 <b>표준편차(sd)가 더 작은</b> 변수는?",
                      [C(k) for k in sds], C(small), "기초정보분석", keep_order=True,
                      explain="sd: " + ", ".join(f"{k} {v:.4f}" for k, v in sds.items()) + f" → 더 작은 쪽은 {small}. '큰 쪽'을 묻는 문항과 헷갈리지 말 것.",
                      steps=st_basic(FILE, "dti_pct, avg_utilization_pct", "sd")))
    # 4 박스 2중 조건 최대값
    g = df[(df["loan_purpose"] == "사업") & (df["gender"] == "남")]["monthly_income_10k"]
    b = pyops.box_stats(g)
    q.append(q_num(5, f"박스차트에서 Y={C('monthly_income_10k')}, X={C('loan_purpose')}, Hue={C('gender')}로 놓았을 때 "
                      f"<b>대출 목적이 사업이고 성별이 남</b>인 집단의 월소득 <b>최댓값(max)</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   b["max"], 2, "데이터 시각화",
                   explain=f"사업 × 남 상자의 max = {b['max']:g} (upper fence {b['upperfence']:g}). 이상치 점이 있으면 맨 위 점이 max다. "
                           "Y 컬럼은 월소득(monthly_income_10k)이며 대출 금액이 아니다.",
                   steps=st_box(FILE, "monthly_income_10k", "loan_purpose", "gender", item="max")))
    # 5 IQR
    st = pyops.col_stats(df["loan_amount_10k"])
    iqr = st["q3"] - st["q1"]
    q.append(q_num(5, f"기초정보분석에서 {C('loan_amount_10k')}의 <b>IQR(Q3 − Q1)</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   iqr, 2, "기초정보분석", explain=f"q3 {st['q3']:g} − q1 {st['q1']:g} = {iqr:g}. IQR은 화면에 바로 나오지 않으므로 직접 뺀다.",
                   steps=st_basic(FILE, "loan_amount_10k", "q1, q3") + ["Q3 − Q1 계산"]))
    # 6 히트맵 음의 상관 (10)
    num = [x for x in df.columns if pyops.is_numeric(df[x])]
    corr = df[num].corr()["credit_score"].drop("credit_score")
    opts = ["interest_rate_pct", "late_payments_12m", "avg_utilization_pct", "job_type"]
    neg = corr.idxmin()
    assert neg == "interest_rate_pct" and corr.drop(neg).min() > corr[neg] + 0.3, corr
    q.append(q_choice(10, f"히트맵(전체 데이터, 수치형 컬럼 전체)을 그렸을 때, <b>아래 보기 중에서</b> {C('credit_score')}와 <b>음(−)의 상관관계가 가장 강한</b> 변수는?",
                      [C(o) for o in opts], C(neg), "데이터 시각화",
                      explain="credit_score와의 상관계수: " + ", ".join(f"{o} {corr[o]:+.3f}" for o in opts[:3])
                              + f" (양의 최댓값은 {corr.idxmax()} {corr.max():+.3f}). 음(−) 중 절댓값이 가장 큰 것을 고른다. job_type은 범주형이라 히트맵에 없다.",
                      steps=st_heat(FILE)))
    # 7 박스 2중 조건 최솟값
    g = df[(df["job_type"] == "무직") & (df["housing_type"] == "전세")]["interest_rate_pct"]
    b = pyops.box_stats(g)
    q.append(q_num(5, f"박스차트에서 Y={C('interest_rate_pct')}, X={C('job_type')}, Hue={C('housing_type')}로 놓았을 때 "
                      f"<b>무직 · 전세</b> 집단의 금리 <b>최솟값(min)</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   b["min"], 2, "데이터 시각화",
                   explain=f"무직 × 전세 상자의 min = {b['min']:g} (lower fence {b['lowerfence']:g}). 상자 아래 경계(Q1 {b['q1']:g})와 혼동하지 말 것.",
                   steps=st_box(FILE, "interest_rate_pct", "job_type", "housing_type", item="min")))
    # 8 사무직 이상치 개수
    outc = {}
    for jn, s in df.groupby("job_type")["term_months"]:
        lo, hi = pyops.iqr_bounds(s)
        outc[jn] = int(((s < lo) | (s > hi)).sum())
    bs = pyops.box_stats(df.loc[df["job_type"] == "사무직", "term_months"])
    q.append(q_num(5, f"박스차트(Y={C('term_months')}, X={C('job_type')})에서 <b>사무직</b> 집단의 이상치(Outlier)는 모두 몇 개인가?",
                   outc["사무직"], 0, "데이터 시각화",
                   explain=f"사무직: q1 {bs['q1']:g}, q3 {bs['q3']:g} → IQR {bs['q3'] - bs['q1']:g}, 경계 [{bs['q1'] - 1.5 * (bs['q3'] - bs['q1']):g}, {bs['q3'] + 1.5 * (bs['q3'] - bs['q1']):g}]. "
                           f"upper fence보다 큰 장기 대출(90·96·108·120개월)이 점으로 따로 찍혀 {outc['사무직']}개다. 72·84개월은 경계 안이라 이상치가 아니다. 직업별 이상치 수: "
                           + ", ".join(f"{k} {v}" for k, v in outc.items()) + " — 다른 집단의 점을 세지 않도록 주의.",
                   steps=st_box(FILE, "term_months", "job_type", item="점(이상치) 유무")))
    # 9 median 대체 → Q1
    p1 = pyops.apply_ops(df, OPS[:1])
    q1n, q1o = pyops.col_stats(p1["monthly_income_10k_IM"])["q1"], pyops.col_stats(df["monthly_income_10k"])["q1"]
    q.append(q_num(5, f"데이터 가공에서 {C('monthly_income_10k')}의 결측을 <b>median</b>으로 대체했다. {C('monthly_income_10k_IM')}의 <b>Q1</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   q1n, 2, "데이터 가공", bullets=[op_line(OPS[0])],
                   explain=f"원본 q1 {q1o:.4f} → 대체 후 q1 {q1n:.4f}. 중앙값이 결측 수만큼 더해지며 분위수가 바뀐다.",
                   steps=[op_line(OPS[0]), f"기초정보분석 → {C('monthly_income_10k_IM')}의 q1"]))
    # 10 constant 600 → 평균
    p2 = pyops.apply_ops(df, OPS[:2])
    m0, m1 = df["credit_score"].mean(), p2["credit_score_IM"].mean()
    assert m1 < m0
    q.append(q_num(5, f"이어서 {C('credit_score')}의 결측을 <b>constant</b>(fill_value <b>600</b>)으로 대체했다. {C('credit_score_IM')}의 <b>평균</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   m1, 2, "데이터 가공", bullets=[op_line(OPS[1])],
                   explain=f"원본 평균 {m0:.4f}보다 낮은 600으로 {int(df['credit_score'].isna().sum())}개를 채웠으므로 평균이 {m1:.4f}로 약간 내려간다.",
                   steps=[op_line(OPS[1]), f"기초정보분석 → {C('credit_score_IM')}의 mean"]))
    # 11 누적 컬럼 수 (10)
    p5 = pyops.apply_ops(df, OPS[:5])
    q.append(q_num(10, "이어서 아래 작업을 했다. 이 시점 데이터의 <b>전체 컬럼 수</b>는? (앞 문항의 가공 결과를 모두 포함)",
                   len(p5.columns), 0, "데이터 가공", bullets=[op_line(o) for o in OPS[2:5]],
                   explain=f"원본 {len(df.columns)}개 + _IM 3개(monthly_income_10k_IM, credit_score_IM, employment_years_IM) − 삭제 2개(region, gender) = {len(p5.columns)}개. "
                           "결측 대체는 원본을 지우지 않고 새 컬럼을 추가한다.",
                   steps=[op_line(o) for o in OPS[2:5]] + ["가공 결과(또는 저장 후 기초정보분석 num_of_var)에서 컬럼 수 확인"]))
    # 12 percentile_filter 후 median (10)
    p6 = pyops.apply_ops(df, OPS[:6])
    v5 = p5["employment_years_IM"].dropna().to_numpy(dtype=float)
    lo, hi = np.quantile(v5, 0.05), np.quantile(v5, 0.99)
    med0, med1 = p5["employment_years_IM"].median(), pyops.col_stats(p6["employment_years_IM"])["median"]
    assert abs(med0 - med1) > 0.005
    q.append(q_num(10, f"이어서 전처리로 생성된 {C('employment_years_IM')}의 이상치를 아래 조건의 <b>percentile_filter</b>로 제거했다. 필터 후 {C('employment_years_IM')}의 <b>중앙값</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   med1, 2, "데이터 가공", bullets=[op_line(OPS[5])],
                   explain=f"하위 5% 값 {lo:.2f} 미만, 상위 1% 값 {hi:.2f} 초과인 {len(p5) - len(p6)}행이 지워져 {len(p6)}행이 남는다. "
                           f"아래쪽을 더 많이(5%) 자르므로 median이 {med0:g} → {med1:g}로 올라간다.",
                   steps=[op_line(OPS[5]), f"기초정보분석 → {C('employment_years_IM')}의 median"]))
    # 13 kbins_discretizer 결과의 최댓값 (구간 번호는 0부터)
    kd = proc["credit_score_IM_KD2"]
    cs = proc["credit_score_IM"]
    w = (cs.max() - cs.min()) / 10
    assert int(kd.max()) == 9 and int(kd.min()) == 0, (kd.min(), kd.max())
    q.append(q_num(5, f"이어서 {C('credit_score_IM')}에 아래 조건으로 데이터 변환을 하고 [가공데이터 저장]했다. 새로 생긴 {C('credit_score_IM_KD2')}의 <b>최댓값(max)</b>을 쓰시오.",
                   int(kd.max()), 0, "데이터 가공",
                   explain=f"uniform 전략은 최솟값 {cs.min():g} ~ 최댓값 {cs.max():g}를 폭 {w:g}인 10개 구간으로 똑같이 나누고, 각 값을 구간 번호로 바꾼다. "
                           f"구간 번호는 <b>0부터</b> 시작하므로 0~9이고 최댓값은 9다. 10으로 답하면 오답이다.",
                   steps=[op_line(OPS[6]), f"<b>[가공데이터 저장]</b> → {C(fp)}", f"기초정보분석 → {C('credit_score_IM_KD2')}의 max 확인"]))
    q[-1]["bullets"] = [op_line(OPS[6])]
    # 14 ML Precision (10)
    picks = ["knn", "rf", "lightgbm"]
    rows = [r for r in ml["rows"] if r["index"] in picks]
    bst = best(rows, "Prec.")
    acc_b = best(rows, "Accuracy")
    q.append(q_choice(10, f"가공 데이터({C(fp)})로 아래 조건의 머신러닝 학습을 했다. 다음 세 모델 중 <b>정밀도(Prec.) 평균</b>이 가장 높은 모델은?",
                      [r["model"] for r in rows], bst["model"], "머신러닝", bullets=ml_bullets(t, fp),
                      explain=f"{C(OUT)}는 0/1 정수 → 데이터 유형을 Categorical로 바꾼다. 결측 원본 3개와 변환 전 credit_score_IM은 제외한다. Prec.: "
                              + ", ".join(f"{r['model']} {r['metrics']['Prec.']:.4f}" for r in rows) + ", Accuracy: "
                              + ", ".join(f"{r['model']} {r['metrics']['Accuracy']:.4f}" for r in rows)
                              + (f". Accuracy 1위({acc_b['model']})를 고르면 오답 — 묻는 지표 열을 읽어야 한다." if acc_b is not bst
                                 else ". 기본 정렬(Accuracy)과 관계없이 Prec. 열을 직접 비교한다."),
                      steps=st_ml(fp, OUT, "Prec.")))
    # 15 DL + 시뮬레이션 (10)
    pred = dl["sims"][0]["pred"]
    vals = ", ".join(f"{C(k)}={v}" for k, v in sorted(SIM.items()))  # 시뮬레이션 입력 칸과 같은 순서(알파벳순)
    q.append(q_choice(10, "가공 데이터로 아래 조건의 딥러닝 학습을 하고 [모델 저장]한 뒤, 아래 고객을 시뮬레이션했을 때 예측 결과는?",
                      ["연체 (1)", "정상 (0)"], "연체 (1)" if str(pred) == "1" else "정상 (0)", "AI 모델 활용",
                      bullets=dl_bullets(t, fp) + ["시뮬레이션 입력: " + vals], keep_order=True,
                      explain=f"시뮬레이션 결과 {C(OUT + '_predictions')} = {pred} (확률 {dl['sims'][0]['proba']:.2f}). "
                              f"Output 데이터 유형 Category, <b>Output 컬럼의 활성함수</b> sigmoid, Learning Rate 0.005로 바꾼다. "
                              f"credit_score_IM_KD2 칸에는 구간 번호(0~9)를 넣는다.",
                      steps=st_dl(fp, OUT, ["Output 데이터 유형 <b>Category</b>, Output 활성함수 <b>sigmoid</b>, FC 레이어 수 3, 크기 128, 드롭아웃 0.2",
                                            "범주형 Input 3개의 인코더 <b>sparse</b>", "Epochs 15, Batch Size 128, Learning Rate <b>0.005</b>"])
                      + st_use("시뮬레이션") + ["제시된 값을 모두 입력 → [시뮬레이션]"]))
    return q
