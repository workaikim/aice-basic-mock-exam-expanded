"""교재 실전형 A-3 — 생활 습관 기반 잠재 건강 위험군 (분류). 스캔 교재 실전 모의고사 3회의 출제 구조를 따라 자체 데이터로 재구성."""
import numpy as np
import pandas as pd

from .base import (C, inject_missing, process_bullets, ml_bullets, dl_bullets, pyops, best, per_class, dl_variant,  # noqa: F401
                   q_num, q_choice, q_text, q_task, hist_q, top_ratio, st_basic, st_box, st_dist, st_heat, st_proc,
                   st_ml, st_dl, st_use, bin_label)

INFO = {"label": "교재 A · 3회", "group": "교재 실전형 A · basic-mock",
        "source": "AICE BASIC 교재(와이즈교육) 실전 모의고사 3회의 문항을 1:1로 옮김(묻는 내용·조건 동일) · 데이터와 문장은 자체 제작"}
FILE = "health_latent_risk.csv"
OUT = "label_latent_risk"
META = {
    "title": "생활 습관으로 잠재 건강 위험군 분류 (분류)", "task": "classification", "target": OUT, "file": FILE,
    "scenario": "지자체와 병원이 함께 운영하는 건강관리 앱은 아직 증상은 없지만 관리가 필요한 '잠재 건강 위험군'을 미리 찾아 상담을 권하려 한다. 앱 이용자의 걸음 수·화면 사용시간·야간 활동 비율·수면 패턴과 근무 형태·식사 규칙성·스트레스 수준을 수집했다. 데이터 1행은 이용자 1명이다.",
    "mission": "생활 습관 기록으로 잠재 건강 위험군 여부(label_latent_risk: Yes/No)를 예측하는 AI 모델을 만든다.",
    "columns": [
        ["avg_daily_steps", "일 평균 걸음 수"], ["screen_time_hour", "일 평균 화면 사용시간(시간)"],
        ["late_night_activity_ratio", "야간(자정~새벽) 활동 비율(0~1)"], ["sleep_variability", "수면시간 변동성(일별 표준편차, 시간)"],
        ["weekend_sleep_shift", "주말 수면시간 이동량(시간)"], ["work_type", "근무 형태(Office/Shift/Remote)"],
        ["meal_regularity", "식사 규칙성(Regular/Irregular)"], ["stress_level", "스트레스 수준(Low/Medium/High)"],
        ["label_latent_risk", "잠재 건강 위험군 여부(Yes/No) — 타깃"],
    ],
}
OPS = [{"type": "impute", "col": "sleep_variability", "strategy": "median"},
       {"type": "impute", "col": "weekend_sleep_shift", "strategy": "median"},
       {"type": "impute", "col": "stress_level", "strategy": "most_frequent"}]
INPUTS = ["avg_daily_steps", "screen_time_hour", "late_night_activity_ratio", "sleep_variability_IM",
          "weekend_sleep_shift_IM", "work_type", "meal_regularity", "stress_level_IM"]
CATS = ["work_type", "meal_regularity", "stress_level_IM"]
SIM = {"avg_daily_steps": 9800, "screen_time_hour": 2.5, "late_night_activity_ratio": 0.06, "sleep_variability_IM": 0.55,
       "weekend_sleep_shift_IM": 0.3, "work_type": "Office", "meal_regularity": "Regular", "stress_level_IM": "Low"}
DL_CHANGE = {"epochs": 50}
TRAIN = {
    "process_ops": OPS,
    "ml": {"out": OUT, "dtype": "Categorical", "inputs": INPUTS, "ratio": 0.7, "cv": "stratifiedkfold", "folds": 10,
           "imbalance": "없음", "outlier": "포함", "models": ["knn", "dt", "rf"]},
    "dl": {"out": OUT, "outType": "Category", "inputs": INPUTS,
           "outCfg": {"activation": "softmax", "fcLayers": 1, "fcSize": 128, "dropout": 0},
           "encoders": {c: ("sparse" if c in CATS else "passthrough") for c in INPUTS},
           "epochs": 20, "batch": 256, "earlyStop": 5, "optimizer": "adam", "lr": 0.001},
    "dl_extra": [DL_CHANGE],
    "sims": [SIM],
}


def gen(seed: int = 5303) -> pd.DataFrame:
    R = lambda k: np.random.default_rng([seed, k])  # noqa: E731  (변수마다 독립 난수열)
    n = 3600
    work = R(1).choice(["Office", "Shift", "Remote"], n, p=[0.45, 0.25, 0.30])
    meal = np.where(R(2).random(n) < np.select([work == "Shift", work == "Remote"], [0.62, 0.42], 0.30), "Irregular", "Regular")
    sp = R(3).random(n)
    hi_p = np.select([work == "Shift", work == "Office"], [0.38, 0.27], 0.17)
    lo_p = np.select([work == "Shift", work == "Office"], [0.20, 0.30], 0.42)
    stress = np.where(sp < hi_p, "High", np.where(sp < hi_p + lo_p, "Low", "Medium"))
    steps_mu = np.select([work == "Shift", work == "Office"], [9000, 7200], 5600)
    steps = np.clip(np.round(R(4).normal(steps_mu, 1900)), 800, 20000).astype(int)
    scr_mu = np.select([work == "Shift", work == "Office"], [4.8, 6.8], 8.0)
    screen = np.round(np.clip(scr_mu + R(5).gamma(2.0, 0.8, n) - 1.6 + R(6).normal(0, 1.1, n), 0.3, 16), 2)
    late = np.where(work == "Shift", R(7).beta(6, 7, n), R(8).beta(2, 11, n)) + (stress == "High") * 0.04
    late = np.round(np.clip(late, 0, 0.95), 3)
    sv = 0.55 + 0.9 * late + 0.12 * (meal == "Irregular") + 0.08 * (stress == "High") + R(9).gamma(3.0, 0.08, n)
    sv = np.round(np.clip(sv, 0.15, 2.5), 3)
    wss = np.round(np.clip(0.6 + 1.6 * late + 0.004 * (screen - 6) * 60 + R(10).gamma(2.0, 0.35, n) - 0.5, 0, 5), 2)
    logit = 4.5 * (-0.75 + 4.2 * (sv - 1.0) + 1.0 * (stress == "High") + 0.35 * (stress == "Medium") - 0.00028 * (steps - 7200)
                   + 0.22 * (screen - 6.5) + 0.45 * (meal == "Irregular") + 0.25 * (wss - 1)) + R(11).normal(0, 0.3, n)
    y = np.where(R(12).random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
    df = pd.DataFrame({"avg_daily_steps": steps, "screen_time_hour": screen, "late_night_activity_ratio": late,
                       "sleep_variability": sv, "weekend_sleep_shift": wss, "work_type": work, "meal_regularity": meal,
                       "stress_level": stress, OUT: y})
    return inject_missing(R(13), df, {"sleep_variability": 0.0525, "weekend_sleep_shift": 0.0425, "stress_level": 0.035})


def questions(c):
    df, meta, t, proc, ml, dl = c
    fp = FILE.replace(".csv", "_processed.csv")
    q = []
    q.append(q_task("classification", OUT))
    q.append(q_choice(5, "이 데이터에서 모델이 맞혀야 하는 <b>예측 대상 변수</b>는?",
                      [C("stress_level"), C("sleep_variability"), C(OUT), C("meal_regularity")], C(OUT), "데이터 이해",
                      explain=f"시나리오의 목표는 '잠재 건강 위험군' 여부이므로 {C(OUT)}(Yes/No)가 타깃이다. stress_level도 범주형이지만 입력 변수다."))
    miss = {col: pyops.col_stats(df[col]) for col in df.columns}
    mc = max(miss, key=lambda k: miss[k]["missing"])
    ms = miss[mc]
    others = ", ".join(f"{k} {v['missing']}개" for k, v in miss.items() if v["missing"] and k != mc)
    q.append(q_num(5, "결측값이 <b>가장 많은</b> 변수를 찾아, 그 변수의 <b>결측 비율(%)</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   ms["missing_pct"], 2, "기초정보분석",
                   explain=f"결측 개수: {mc} {ms['missing']}개(가장 많음), {others}. {ms['missing']} ÷ {len(df)} × 100 ≈ {ms['missing_pct']:.4f}%. "
                           f"비율을 0.0x 형태로 쓰지 말고 % 단위로 답한다.",
                   steps=["데이터 분석 › 기초정보분석 → 결측이 있는 컬럼을 하나씩 선택", "결과 카드의 <b>missing</b>(개수)·<b>missing(%)</b> 비교"]))
    q.append(q_num(5, "이 데이터에 기록된 <b>대상자는 모두 몇 명</b>인가? (1행 = 1명)", len(df), 0, "기초정보분석",
                   explain=f"행 수 = {len(df)}. 결측이 있는 컬럼의 count({len(df) - ms['missing']} 등)를 보면 틀린다.",
                   steps=["데이터 분석 › 기초정보분석 → 데이터 정보 카드의 <b>행 수</b> 확인"]))
    b = pyops.box_stats(df["screen_time_hour"])
    fence = b["q3"] + 1.5 * (b["q3"] - b["q1"])
    nout = int((df["screen_time_hour"] > fence).sum())
    q.append(q_num(10, f"박스차트(Y={C('screen_time_hour')}, X 없음)에서 위쪽 수염 끝, 즉 <b>upper fence</b> 값을 소수점 둘째 자리까지 쓰시오. "
                   "(이 선보다 위에 따로 찍힌 점들이 위쪽 이상치다)",
                   b["upperfence"], 2, "데이터 시각화",
                   explain=f"상자에 마우스를 올리면 upper fence = {b['upperfence']:.2f}가 바로 보인다. 그 위에 찍힌 점(이상치)은 {nout}명. "
                           f"upper fence는 Q3+1.5×IQR(≈ {fence:.2f}) 안에 들어오는 실제 데이터 중 가장 큰 값이라 계산값과 조금 다르다. "
                           f"맨 위 점인 max({b['max']:.2f})나 상자 윗변 q3({b['q3']:.2f})를 답하면 오답이다.",
                   steps=st_box(FILE, "screen_time_hour", item="upper fence")))
    b = pyops.box_stats(df.loc[df["work_type"] == "Office", "avg_daily_steps"])
    iqr = b["q3"] - b["q1"]
    q.append(q_num(5, f"박스차트(X={C('work_type')}, Y={C('avg_daily_steps')})에서 <b>Office</b> 그룹 걸음 수의 <b>IQR(Q3 − Q1)</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   iqr, 2, "데이터 시각화",
                   explain=f"Office 상자의 q1 = {b['q1']:.2f}, q3 = {b['q3']:.2f} → IQR = {iqr:.2f}. 경계값(Q3+1.5×IQR)을 답하면 오답이다.",
                   steps=st_box(FILE, "avg_daily_steps", "work_type", item="q1, q3") + ["Q3 − Q1 계산"]))
    tv, tn, tp = top_ratio(proc["stress_level_IM"])
    raw_top = pyops.top5(df["stress_level"])[0]
    q.append(q_num(10, f"데이터 가공에서 결측치를 아래처럼 처리하고 저장했다(타깃은 대상 아님). 가공 데이터의 {C('stress_level_IM')} <b>최빈값 비율(%)</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   tp, 2, "데이터 가공", bullets=process_bullets(OPS, FILE),
                   explain=f"수치형은 평균이 아니라 <b>중앙값(median)</b>, 범주형은 최빈값으로 채운다. stress_level 결측 {int(df['stress_level'].isna().sum())}개가 최빈값 {tv}로 채워져 "
                           f"{raw_top[1]}개({raw_top[2]:.2f}%) → {tn}개, {tn}/{len(proc)}×100 ≈ {tp:.4f}%.",
                   steps=st_proc(FILE, OPS) + [f"기초정보분석 → {C(fp)} · {C('stress_level_IM')} → 최빈값 표의 <b>비율</b>"]))
    nfill = int(df["weekend_sleep_shift"].isna().sum())
    med = pyops.col_stats(df["weekend_sleep_shift"])["median"]
    q.append(hist_q(5, proc["weekend_sleep_shift_IM"],
                    f"가공 데이터의 분포차트에서 {C('weekend_sleep_shift_IM')}의 <b>건수가 가장 많은 구간</b>에는 몇 명이 있는가? (막대 높이)",
                    "데이터 시각화", ask="count", steps=st_dist(fp, "weekend_sleep_shift_IM"),
                    explain=None))
    hb = pyops.histogram(proc["weekend_sleep_shift_IM"])
    i = int(np.argmax(hb["counts"]))
    q[-1]["explain"] = (f"구간 폭 {hb['width']:g} — 가장 높은 막대는 {bin_label(hb['start'], hb['width'], i)}, "
                        f"높이 {int(hb['counts'][i])}명. 결측 {nfill}개가 모두 중앙값({med:g})으로 채워져 그 막대가 튀어 오른다. 구간이 아니라 <b>인원 수</b>를 답한다.")
    q.append(hist_q(5, proc["sleep_variability_IM"],
                    f"가공 데이터의 분포차트에서 {C('sleep_variability_IM')}를 {C('stress_level_IM')}으로 나누어 볼 때, <b>High</b> 그룹에서 건수가 가장 많은 구간은?",
                    "데이터 시각화", groups=proc["stress_level_IM"], key="High",
                    steps=st_dist(fp, "sleep_variability_IM", hue="stress_level_IM")))
    g = proc.loc[(proc["meal_regularity"] == "Regular") & (proc["stress_level_IM"] == "Low"), "late_night_activity_ratio"]
    b = pyops.box_stats(g)
    allmax = proc.loc[proc["meal_regularity"] == "Regular", "late_night_activity_ratio"].max()
    q.append(q_num(5, f"가공 데이터로 박스차트(X={C('meal_regularity')}, Y={C('late_night_activity_ratio')}, Hue={C('stress_level_IM')})를 그렸다. "
                      f"<b>Regular이면서 stress_level_IM이 Low</b>인 상자의 <b>최댓값(이상치 포함)</b>을 소수점 셋째 자리까지 쓰시오.",
                   b["max"], 3, "데이터 시각화",
                   explain=f"Regular·Low 상자의 max = {b['max']:.3f} (upper fence {b['upperfence']:.3f} 위의 점까지 포함). "
                           f"Hue를 넣지 않고 Regular 전체 최댓값({allmax:.3f})을 보면 오답이다.",
                   steps=st_box(fp, "late_night_activity_ratio", "meal_regularity", hue="stress_level_IM", item="max(가장 위 점)")))
    picks = ["knn", "dt", "rf"]
    mrows = [r for r in ml["rows"] if r["index"] in picks]
    bst = best(mrows, "Prec.")
    q.append(q_choice(10, "아래 조건으로 머신러닝 학습을 했을 때, 다음 세 모델 중 <b>Precision(Prec.) 평균</b>이 가장 높은 모델은?",
                      [r["model"] for r in mrows], bst["model"], "머신러닝", bullets=ml_bullets(t, fp),
                      explain=", ".join(f"{r['model']} Prec. {r['metrics']['Prec.']:.4f} (Accuracy {r['metrics']['Accuracy']:.4f})" for r in mrows)
                              + ". Accuracy 칸이 아니라 Prec. 칸을 비교한다. 타깃이 Yes/No 문자열이라 데이터 유형은 자동으로 Categorical이다.",
                      steps=st_ml(fp, OUT, "Prec.")))
    f1 = per_class(dl)["Yes"]["f1_score"]
    macro = float(__import__("re").search(r'"avg_f1_score_macro": ([0-9.]+)', dl["text"]).group(1))
    q.append(q_num(10, f"아래 조건으로 딥러닝 학습을 하고 <b>[모델 저장]</b>했다. 결과에서 클래스 <b>'Yes'의 F1 score</b>를 소수점 다섯째 자리에서 반올림하여 넷째 자리까지 쓰시오.",
                   f1, 4, "딥러닝", bullets=dl_bullets(t, fp),
                   explain=f"결과 로그 per_class_stats의 \"Yes\" → f1_score ≈ {f1:.4f}. overall_stats의 평균 F1(macro {macro:.4f})을 답하면 오답이다. "
                           f"(accuracy {dl['metrics']['accuracy']:.4f})",
                   steps=st_dl(fp, OUT, ["Output 데이터 유형 <b>Category</b>, 활성함수 softmax, FC 레이어 수 1, 크기 128, 드롭아웃 0",
                                         "범주형 Input 3개의 인코더 <b>sparse</b>", "Epochs 20, Batch Size 256"])))
    IK = f"{OUT}_Yes"  # AIDU [변수 영향도 확인]의 출력 변수
    imp = [k for k, _ in dl["importance"][IK]]
    opts = [imp[0], imp[2], imp[4], imp[-1]]
    q.append(q_choice(5, f"위에서 저장한 딥러닝 모델로 <b>변수 영향도 확인</b>(출력 변수 {C(IK)})을 했을 때 <b>영향력이 가장 큰</b> 변수는?",
                      [C(o) for o in opts], C(imp[0]), "AI 모델 활용",
                      explain="영향도 결과 순위: " + ", ".join(f"{i + 1}.{k}" for i, k in enumerate(imp))
                              + ". '상위 5개에 없는 것'이 아니라 <b>1위</b>를 묻는다.",
                      steps=st_use("변수 영향도 확인", f"출력 변수 {IK} → [분석하기]")))
    sim = dl["sims"][0]
    vals = ", ".join(f"{C(k)}={v}" for k, v in sorted(SIM.items()))  # 시뮬레이션 입력 칸과 같은 순서(알파벳순)
    q.append(q_choice(5, "저장한 딥러닝 모델로 아래 이용자를 시뮬레이션했을 때 잠재 건강 위험군 판정 결과는?",
                      ["Yes (위험군)", "No (위험군 아님)"], "Yes (위험군)" if sim["pred"] == "Yes" else "No (위험군 아님)", "AI 모델 활용",
                      bullets=[vals], keep_order=True,
                      explain=f"시뮬레이션 결과 {C(OUT + '_predictions')} = {sim['pred']} (확률 {sim['proba']:.4f}). 걸음 수가 많고 수면이 규칙적인 저위험 프로필이다.",
                      steps=st_use("시뮬레이션") + ["제시된 값을 모두 입력 → [시뮬레이션]"]))
    v = dl_variant(DL_CHANGE)
    acc2 = v["metrics"]["accuracy"]
    q.append(q_num(10, "12번과 같은 조건에서 <b>전체 학습 데이터를 몇 번 반복해서 학습할지</b>를 정하는 값만 50으로 바꿔 다시 학습했다. "
                       "이번에는 결과의 <b>accuracy</b>를 소수점 다섯째 자리에서 반올림하여 넷째 자리까지 쓰시오.",
                   acc2, 4, "딥러닝",
                   explain=f"설명이 가리키는 하이퍼파라미터는 <b>Epochs</b>(20 → 50). Early Stop 5가 그대로라 50번을 다 돌기 전에 멈출 수 있다(실제 {v['epochs_run']}회). "
                           f"12번은 클래스별 F1, 이번에는 accuracy로 지표가 바뀐다. accuracy {dl['metrics']['accuracy']:.4f} → {acc2:.4f}.",
                   steps=st_dl(fp, OUT, ["12번 설정 그대로, 학습 Parameter의 <b>Epochs 50</b>"])))
    return q
