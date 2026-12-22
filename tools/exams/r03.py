"""교재 실전형 A-1 — 직장인 번아웃 위험 (분류). 스캔 교재 실전 모의고사 1회의 출제 구조를 따라 자체 데이터로 재구성."""
import numpy as np
import pandas as pd

from .base import (C, inject_missing, process_bullets, ml_bullets, dl_bullets, pyops, best, per_class,  # noqa: F401
                   q_num, q_choice, q_text, q_task, hist_q, top_ratio, st_basic, st_box, st_dist, st_heat, st_proc,
                   st_ml, st_dl, st_use)

INFO = {"label": "교재 A · 1회", "group": "교재 실전형 A · basic-mock",
        "source": "AICE BASIC 교재(와이즈교육) 실전 모의고사 1회의 문항을 1:1로 옮김(묻는 내용·조건 동일) · 데이터와 문장은 자체 제작"}
FILE = "work_life_wellbeing.csv"
OUT = "burnout_risk"
META = {
    "title": "직장인 번아웃 위험 예측 (분류)", "task": "classification", "target": OUT, "file": FILE,
    "scenario": "한 기업의 인사 분석팀은 직원들의 번아웃을 미리 발견해 복지 정책을 설계하려 한다. 이를 위해 직원별 나이·소득·주당 근무시간·운동시간·수면시간·스트레스 점수·화면 사용시간과 거주 지역·식습관·학력, 건강·생산성·웰빙 점수를 모았다. 데이터 1행은 직원 1명이다.",
    "mission": "직원의 생활 습관·근무 환경 데이터로 번아웃 위험 여부(burnout_risk: 1=위험, 0=정상)를 예측하는 AI 모델을 만든다.",
    "columns": [
        ["age", "나이"], ["income", "연 소득(달러)"], ["work_hours_per_week", "주당 근무시간"],
        ["exercise_hours_per_week", "주당 운동시간"], ["sleep_hours_per_night", "하루 평균 수면시간"],
        ["stress_level", "스트레스 점수(0~10)"], ["daily_screen_time", "하루 평균 화면 사용시간"],
        ["city_type", "거주 지역 유형(urban/suburban/rural)"], ["diet_type", "식습관 유형"],
        ["education_level", "최종 학력"], ["health_score", "건강 점수(0~10)"],
        ["productivity_score", "업무 생산성 점수(0~10)"], ["wellbeing_index", "웰빙 지수(0~10)"],
        ["burnout_risk", "번아웃 위험 여부(1=위험, 0=정상) — 타깃"],
    ],
}
NUM_IM = ["income", "stress_level"]
CAT_IM = ["diet_type"]
OPS = [{"type": "impute", "col": "income", "strategy": "mean"},
       {"type": "impute", "col": "stress_level", "strategy": "mean"},
       {"type": "impute", "col": "diet_type", "strategy": "most_frequent"}]
INPUTS = ["age", "income_IM", "work_hours_per_week", "exercise_hours_per_week", "sleep_hours_per_night", "stress_level_IM",
          "daily_screen_time", "city_type", "diet_type_IM", "education_level", "health_score", "productivity_score", "wellbeing_index"]
CATS = ["city_type", "diet_type_IM", "education_level"]
SIM = {"age": 35, "income_IM": 72000, "work_hours_per_week": 56, "exercise_hours_per_week": 0.5, "sleep_hours_per_night": 4.8,
       "stress_level_IM": 9, "daily_screen_time": 8.5, "city_type": "urban", "diet_type_IM": "fast_food",
       "education_level": "bachelor", "health_score": 3.6, "productivity_score": 4.2, "wellbeing_index": 2.4}
TRAIN = {
    "process_ops": OPS,
    "ml": {"out": OUT, "dtype": "Categorical", "inputs": INPUTS, "ratio": 0.7, "cv": "stratifiedkfold", "folds": 2,
           "imbalance": "없음", "outlier": "포함", "models": ["lr", "rf", "lightgbm"]},
    "dl": {"out": OUT, "outType": "Category", "inputs": INPUTS,
           "outCfg": {"activation": "softmax", "fcLayers": 1, "fcSize": 128, "dropout": 0.2},
           "encoders": {c: ("sparse" if c in CATS else "passthrough") for c in INPUTS},
           "epochs": 20, "batch": 256, "earlyStop": 5, "optimizer": "adam", "lr": 0.001},
    "sims": [SIM],
}


def gen(seed: int = 3101) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 3000
    age = rng.integers(22, 61, n)
    edu = rng.choice(["high_school", "bachelor", "master", "phd"], n, p=[0.25, 0.45, 0.22, 0.08])
    edu_b = pd.Series(edu).map({"high_school": 0, "bachelor": 6000, "master": 13000, "phd": 20000}).to_numpy()
    income = np.round(rng.normal(52000, 9000, n) + edu_b + (age - 22) * 350, 0)
    city = rng.choice(["urban", "suburban", "rural"], n, p=[0.45, 0.35, 0.20])
    diet = rng.choice(["balanced", "high_protein", "fast_food", "vegetarian"], n, p=[0.27, 0.24, 0.28, 0.21])
    work = np.round(np.clip(rng.normal(40, 6, n) + (city == "urban") * 2.5, 20, 70), 1)
    ex_base = pd.Series(diet).map({"balanced": 3.2, "high_protein": 5.0, "fast_food": 1.6, "vegetarian": 3.6}).to_numpy()
    exercise = np.round(np.clip(rng.gamma(2.2, ex_base / 2.2), 0, 15), 1)
    screen = np.round(np.clip(rng.normal(5.2, 2.0, n) + (city == "urban") * 0.8, 0.5, 13), 1)
    sleep = np.round(np.clip(rng.normal(7.4, 0.9, n) - (work - 40) * 0.04 - (screen - 5) * 0.12, 3.5, 10), 1)
    stress_raw = 4 + (work - 40) * 0.14 + (screen - 5.2) * 0.55 - (sleep - 7) * 0.75 - exercise * 0.12 + rng.normal(0, 1.3, n)
    stress = np.clip(np.round(stress_raw), 0, 10)
    health = np.round(np.clip(6.5 + exercise * 0.25 - (diet == "fast_food") * 1.2 - stress * 0.18 + rng.normal(0, 1.0, n), 0, 10), 1)
    prod = np.round(np.clip(6.3 - (stress - 4) * 0.25 + (sleep - 7) * 0.35 + rng.normal(0, 1.1, n), 0, 10), 1)
    well = np.round(np.clip(3.2 + (sleep - 7) * 0.5 + exercise * 0.14 - (stress - 4) * 0.3 + (diet == "balanced") * 0.4
                            + rng.normal(0, 0.9, n), 0, 10), 2)
    logit = -1.0 + (stress - 4.5) * 0.85 + (work - 42) * 0.07 - (sleep - 7) * 0.6 - (well - 3) * 0.35 + rng.normal(0, 0.6, n)
    burn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({"age": age, "income": income, "work_hours_per_week": work, "exercise_hours_per_week": exercise,
                       "sleep_hours_per_night": sleep, "stress_level": stress, "daily_screen_time": screen,
                       "city_type": city, "diet_type": diet, "education_level": edu, "health_score": health,
                       "productivity_score": prod, "wellbeing_index": well, OUT: burn})
    return inject_missing(rng, df, {"income": 0.04, "stress_level": 0.05, "diet_type": 0.06})


def questions(c):
    df, meta, t, proc, ml, dl = c
    fp = FILE.replace(".csv", "_processed.csv")
    q = []
    q.append(q_task("classification", OUT))
    q.append(q_choice(5, "다음 중 <b>범주형 변수가 아닌</b> 것은?",
                      [C("city_type"), C("diet_type"), C("education_level"), C("stress_level")], C("stress_level"), "데이터 이해",
                      explain="stress_level은 이름에 level이 붙었지만 0~10의 숫자 점수라 수치형(float64)이다. 기초정보분석에서 숫자형 통계(평균·표준편차)가 나오는지로 확인할 수 있다."))
    q.append(q_num(5, f"{C(FILE)}에서 타깃({C(OUT)})을 제외한 <b>입력 변수</b>는 모두 몇 개인가?", len(df.columns) - 1, 0, "기초정보분석",
                   explain=f"기초정보분석의 num_of_var는 {len(df.columns)}(타깃 포함). 입력 변수는 {len(df.columns)}−1 = {len(df.columns) - 1}개.",
                   steps=["데이터 분석 › 기초정보분석 → 데이터 정보 카드의 <b>num_of_var</b> 확인", "타깃 1개를 뺀다"]))
    v = df["work_hours_per_week"].mean()
    q.append(q_num(5, f"전체 데이터 기준 {C('work_hours_per_week')}의 <b>평균(mean)</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   v, 2, "기초정보분석", explain=f"mean ≈ {v:.4f}.", steps=st_basic(FILE, "work_hours_per_week", "mean")))
    num = [x for x in df.columns if pyops.is_numeric(df[x]) and x not in ("stress_level", OUT)]
    corr = df[num + ["stress_level"]].corr()["stress_level"].drop("stress_level")
    opts = ["sleep_hours_per_night", "exercise_hours_per_week", "daily_screen_time", "health_score"]
    pos = max(opts, key=lambda x: corr[x])
    q.append(q_choice(10, f"히트맵(전체 데이터, 수치형 컬럼 전체)을 그렸을 때, <b>아래 보기 중에서</b> {C('stress_level')}과 <b>양(+)의 상관계수가 가장 큰</b> 변수는?",
                      [C(o) for o in opts], C(pos), "데이터 시각화",
                      explain="상관계수: " + ", ".join(f"{o} {corr[o]:+.3f}" for o in opts) + ". 절댓값이 가장 큰 음수를 고르면 오답이다. "
                              f"히트맵에는 타깃 burnout_risk(0/1 숫자)도 함께 나오며 stress_level과 {df['stress_level'].corr(df[OUT]):+.3f}로 더 크지만, 보기에 없는 타깃이므로 보기 중에서 고른다.",
                      steps=st_heat(FILE)))
    b = pyops.box_stats(df.loc[df["city_type"] == "urban", "wellbeing_index"])
    q.append(q_num(5, f"박스차트에서 X 컬럼을 {C('city_type')}, Y 컬럼을 {C('wellbeing_index')}로 놓았을 때 <b>urban</b>의 중앙값(median)을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   b["median"], 2, "데이터 시각화", explain=f"urban 상자의 median ≈ {b['median']:.4f}.", steps=st_box(FILE, "wellbeing_index", "city_type", item="median")))
    meds = {k: pyops.box_stats(g)["median"] for k, g in df.groupby("diet_type")["exercise_hours_per_week"]}
    top = max(meds, key=meds.get)
    q.append(q_text(5, f"박스차트(X={C('diet_type')}, Y={C('exercise_hours_per_week')})에서 운동시간의 <b>중앙값이 가장 큰</b> 식습관 유형을 쓰시오. (결측값은 무시)",
                    top, "데이터 시각화", explain="그룹별 median: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(meds.items())) + ".",
                    steps=st_box(FILE, "exercise_hours_per_week", "diet_type", item="median")))
    tv, tn, tp = top_ratio(proc["diet_type_IM"])
    q.append(q_num(10, f"데이터 가공에서 결측치를 아래처럼 처리하고 저장했다. 가공 데이터의 {C('diet_type_IM')} <b>최빈값 비율(%)</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   tp, 2, "데이터 가공", bullets=process_bullets(OPS, FILE),
                   explain=f"most_frequent로 결측을 채우면 최빈값({tv})이 결측 개수만큼 늘어난다. {tn}/{len(proc)}×100 ≈ {tp:.4f}%. 원본 diet_type의 비율과 다르다.",
                   steps=st_proc(FILE, OPS) + [f"기초정보분석 → {C(fp)} · {C('diet_type_IM')} → 최빈값 표의 <b>비율</b>"]))
    b = pyops.box_stats(proc.loc[proc["diet_type_IM"] == "balanced", "wellbeing_index"])
    q.append(q_num(5, f"가공 데이터({C(fp)})로 박스차트(X={C('diet_type_IM')}, Y={C('wellbeing_index')})를 그렸을 때 <b>balanced</b>의 Q3를 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   b["q3"], 2, "데이터 시각화", explain=f"balanced 상자의 q3 ≈ {b['q3']:.4f}. 원본 diet_type으로 그리면 값이 달라진다.",
                   steps=st_box(fp, "wellbeing_index", "diet_type_IM", item="q3")))
    q.append(hist_q(5, proc["income_IM"], f"가공 데이터의 분포차트에서 {C('income_IM')}의 <b>건수가 가장 많은 구간</b>은?", "데이터 시각화",
                    steps=st_dist(fp, "income_IM")))
    g = proc.loc[proc["age"] == 43, "productivity_score"]
    b = pyops.box_stats(g)
    iqr = b["q3"] - b["q1"]
    q.append(q_num(10, f"가공 데이터로 박스차트(X={C('age')}, Y={C('productivity_score')})를 그렸다. 나이가 <b>43세</b>인 직원들의 업무 생산성 점수의 "
                   f"<b>IQR(Q3 − Q1)</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   iqr, 2, "데이터 시각화",
                   explain=f"X축 age=43 상자({len(g)}명)의 q1 = {b['q1']:.2f}, q3 = {b['q3']:.2f} → IQR = {iqr:.2f}. "
                           f"IQR은 상자의 길이라 화면에 직접 나오지 않으므로 q3에서 q1을 뺀다. 수염 끝(upper fence {b['upperfence']:.2f} · lower fence {b['lowerfence']:.2f})을 빼면 오답이다.",
                   steps=st_box(fp, "productivity_score", "age", item="q1, q3") + ["X축에서 43 위치의 상자에 마우스를 올려 q1·q3 확인", "Q3 − Q1 계산"]))
    picks = ["lr", "rf", "lightgbm"]
    rows = [r for r in ml["rows"] if r["index"] in picks]
    bst = best(rows, "Accuracy")
    q.append(q_choice(10, "아래 조건으로 머신러닝 학습을 했을 때, 다음 세 모델 중 <b>Accuracy 평균</b>이 가장 높은 모델은?",
                      [r["model"] for r in rows], bst["model"], "머신러닝", bullets=ml_bullets(t, fp),
                      explain=f"{C(OUT)}는 0/1 정수라 Numeric으로 자동 지정된다 → Categorical로 바꿔야 분류 모델이 학습된다. "
                              + ", ".join(f"{r['model']} {r['metrics']['Accuracy']:.4f}" for r in rows) + ".",
                      steps=st_ml(fp, OUT, "Accuracy") + ["교차 검증 fold 수를 <b>2</b>로 바꾸는 것을 잊지 말 것"]))
    acc = dl["metrics"]["accuracy"]
    q.append(q_num(10, f"아래 조건으로 딥러닝 학습을 하고 <b>[모델 저장]</b>했다. 결과의 {C('accuracy')} 값을 소수점 다섯째 자리에서 반올림하여 넷째 자리까지 쓰시오.",
                   acc, 4, "딥러닝", bullets=dl_bullets(t, fp),
                   explain=f"accuracy ≈ {acc:.4f}. Output 데이터 유형을 Category로 바꾸고, 범주형 입력의 인코더를 sparse로 바꾼다.",
                   steps=st_dl(fp, OUT, ["Output 데이터 유형 <b>Category</b>, 활성함수 softmax, FC 레이어 수 1, 크기 128, 드롭아웃 0.2",
                                         "범주형 Input 3개의 인코더 <b>sparse</b>", "Epochs 20, Batch Size 256"])))
    IK = f"{OUT}_1"  # AIDU [변수 영향도 확인]의 출력 변수
    imp = [k for k, _ in dl["importance"][IK]]
    top5, rest = imp[:5], imp[5:]
    opts = top5[:3] + [rest[-1]]
    q.append(q_choice(5, f"위에서 저장한 딥러닝 모델로 <b>변수 영향도 확인</b>(출력 변수 {C(IK)})을 했을 때 <b>상위 5개에 들지 않는</b> 변수는?",
                      [C(o) for o in opts], C(rest[-1]), "AI 모델 활용",
                      explain="영향도 결과 상위 5: " + ", ".join(top5) + ".", steps=st_use("변수 영향도 확인", f"출력 변수 {IK} → [분석하기]")))
    pred = dl["sims"][0]["pred"]
    vals = ", ".join(f"{C(k)}={v}" for k, v in sorted(SIM.items()))  # 시뮬레이션 입력 칸과 같은 순서(알파벳순)
    q.append(q_choice(5, "저장한 딥러닝 모델로 아래 직원의 번아웃 위험을 시뮬레이션했을 때 결과는?",
                      ["위험 있음 (1)", "위험 없음 (0)"], "위험 있음 (1)" if str(pred) == "1" else "위험 없음 (0)", "AI 모델 활용",
                      bullets=[vals], keep_order=True,
                      explain=f"시뮬레이션 결과 {C(OUT + '_predictions')} = {pred}. 입력 칸 이름이 _IM으로 바뀐 컬럼에 값을 넣는다.",
                      steps=st_use("시뮬레이션") + ["제시된 값을 모두 입력 → [시뮬레이션]"]))
    return q
