"""교재 실전형 B-3 — 제조 공정 설비 고장 (분류·불균형). 이패스 교재 실전 모의고사 3회의 출제 구조를 따라 자체 데이터로 재구성."""
import numpy as np
import pandas as pd

from .base import (C, inject_missing, process_bullets, ml_bullets, dl_bullets, pyops, best, per_class,  # noqa: F401
                   q_num, q_choice, q_text, q_task, hist_q, top_ratio, st_basic, st_box, st_dist, st_heat, st_proc,
                   st_ml, st_dl, st_use)

INFO = {"label": "교재 B · 3회", "group": "교재 실전형 B",
        "source": "이패스 AICE BASIC 교재 실전 모의고사 3회의 문항을 1:1로 옮김(묻는 내용·조건 동일) · 데이터와 문장은 자체 제작"}
FILE = "manufacturing_process.csv"
OUT = "failure"
META = {
    "title": "제조 공정 설비 고장 예측 (분류)", "task": "classification", "target": OUT, "file": FILE,
    "scenario": "부품 제조 공장의 설비보전팀은 설비가 멈추기 전에 고장을 예측해 점검 일정을 조정하려 한다. 설비 종류·작업 교대조·투입 자재 등급과 설비 온도·진동·작동 압력·연속 가동 시간·점검 후 경과일·불량률을 기록했다. 고장은 전체의 일부에 불과한 불균형 데이터다. 데이터 1행은 설비 1대의 한 작업 구간 기록이다.",
    "mission": "공정 조건과 설비 상태 기록으로 설비 고장 여부(failure: 1=고장, 0=정상)를 예측하는 AI 모델을 만든다.",
    "columns": [
        ["machine_type", "설비 종류(A-Press/B-Lathe/C-Mill/D-Weld)"], ["shift", "작업 교대조(주간/야간/교대)"],
        ["material_grade", "투입 자재 등급(G1/G2/G3)"], ["temperature_c", "설비 온도(℃)"],
        ["vibration_mm_s", "진동 속도(mm/s)"], ["pressure_kpa", "작동 압력(kPa)"],
        ["runtime_hours", "연속 가동 시간(시간)"], ["last_maintenance_days", "최근 점검 후 경과일"],
        ["defect_rate_pct", "불량률(%)"], ["failure", "설비 고장 여부(1=고장, 0=정상) — 타깃"],
    ],
}
OPS = [{"type": "impute", "col": "temperature_c", "strategy": "mean"},
       {"type": "filter", "col": "pressure_kpa", "method": "missing"},
       {"type": "filter", "col": "temperature_c_IM", "method": "percentile", "lower": 0.01, "upper": 0.99},
       {"type": "numeric", "col": "runtime_hours", "strategy": "sqrt"}]
INPUTS = ["machine_type", "shift", "material_grade", "temperature_c_IM", "vibration_mm_s", "pressure_kpa",
          "runtime_hours_SQRT", "last_maintenance_days", "defect_rate_pct"]
CATS = ["machine_type", "shift", "material_grade"]
SIM = {"machine_type": "D-Weld", "shift": "야간", "material_grade": "G2", "temperature_c_IM": 68.4, "vibration_mm_s": 4.12,
       "pressure_kpa": 312, "runtime_hours_SQRT": 11.8, "last_maintenance_days": 96, "defect_rate_pct": 2.35}
DL_CFG = {"out": OUT, "outType": "Category", "inputs": INPUTS,
          "outCfg": {"activation": "sigmoid", "fcLayers": 2, "fcSize": 64, "dropout": 0.2},
          "encoders": {c: ("sparse" if c in CATS else "passthrough") for c in INPUTS},
          "epochs": 30, "batch": 128, "earlyStop": 5, "optimizer": "adam", "lr": 0.001}
TRAIN = {
    "process_ops": OPS,
    "ml": {"out": OUT, "dtype": "Categorical", "inputs": INPUTS, "ratio": 0.7, "cv": "stratifiedkfold", "folds": 10,
           "imbalance": "RandomUnderSampler", "outlier": "포함", "models": ["knn", "lr", "lightgbm"]},
    "dl": DL_CFG,
    "sims": [SIM],
}


def gen(seed: int = 3301) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 6000
    mach = rng.choice(["A-Press", "B-Lathe", "C-Mill", "D-Weld"], n, p=[0.30, 0.28, 0.24, 0.18])
    shift = rng.choice(["주간", "야간", "교대"], n, p=[0.476, 0.32, 0.204])
    grade = rng.choice(["G1", "G2", "G3"], n, p=[0.45, 0.35, 0.20])
    m_t = pd.Series(mach).map({"A-Press": 3.0, "B-Lathe": 0.0, "C-Mill": -2.0, "D-Weld": 6.0}).to_numpy()
    temp = 62 + m_t + rng.normal(0, 7, n)
    hot = rng.random(n) < 0.006
    temp[hot] = rng.normal(104, 8, hot.sum())
    temp = np.round(temp, 1)
    vib = np.round(np.clip(1.2 + 0.11 * (temp - 55) + rng.gamma(2.0, 0.55, n), 0.2, None), 2)
    press = np.round(rng.normal(300, 34, n) + 0.5 * (temp - 65))
    spike = rng.random(n) < 0.012
    press[spike] = rng.integers(425, 556, spike.sum())
    s_rt = pd.Series(shift).map({"주간": 0.82, "야간": 1.18, "교대": 1.0}).to_numpy()
    runtime = np.round(np.clip(rng.normal(10, 3.2, n), 0.6, None) ** 2 * s_rt, 1)
    maint = rng.integers(1, 181, n)
    g_d = pd.Series(grade).map({"G1": 0.0, "G2": 0.25, "G3": 0.7}).to_numpy()
    defect = np.round(np.clip(1.4 + 0.025 * (temp - 65) + 0.12 * vib + g_d + rng.normal(0, 0.6, n), 0.05, None), 2)
    logit = (-3.3 + 0.09 * (temp - 65) + 0.6 * (vib - 3.5) + 0.012 * (press - 300) + 0.011 * (runtime - 110)
             + 0.022 * (maint - 90) + 1.0 * (defect - 2.2) + (mach == "D-Weld") * 0.7 + rng.normal(0, 0.3, n))
    fail = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({"machine_type": mach, "shift": shift, "material_grade": grade, "temperature_c": temp,
                       "vibration_mm_s": vib, "pressure_kpa": press.astype(int), "runtime_hours": runtime,
                       "last_maintenance_days": maint, "defect_rate_pct": defect, OUT: fail})
    return inject_missing(rng, df, {"temperature_c": 0.015, "pressure_kpa": 0.016})


def questions(c):
    df, meta, t, proc, ml, dl = c
    fp = FILE.replace(".csv", "_processed.csv")
    q = []
    # 1 문제 유형
    q.append(q_task("classification", OUT))
    # 2 최대값
    v = pyops.col_stats(df["vibration_mm_s"])["maximum"]
    q.append(q_num(5, f"기초정보분석에서 {C('vibration_mm_s')}의 <b>최대값(maximum)</b>을 소수점 둘째 자리까지 쓰시오.", v, 2, "기초정보분석",
                   explain=f"vibration_mm_s 카드의 maximum = {v:.2f}. 데이터 범위가 기본 1000행이면 다른 값이 나오니 전체 행으로 맞춘다.",
                   steps=st_basic(FILE, "vibration_mm_s", "maximum")))
    # 3 결측 있는 수치형 변수 개수
    miss = {k: int(n) for k, n in df.isna().sum().items() if n}
    nmiss = [k for k in miss if pyops.is_numeric(df[k])]
    q.append(q_num(5, "결측값이 하나 이상 있는 변수 중 <b>수치형 변수</b>는 모두 몇 개인가?", len(nmiss), 0, "기초정보분석",
                   explain="결측이 있는 변수: " + ", ".join(f"{k}({n}개)" for k, n in miss.items())
                           + f" → 모두 수치형이므로 {len(nmiss)}개. (범주형 카드에는 평균·표준편차가 없다)",
                   steps=["데이터 분석 › 기초정보분석 → 전체 컬럼 선택, 데이터 범위 = 전체 행 수 → [분석하기]",
                          "각 카드의 <b>missing</b>이 0보다 큰 변수를 찾고 수치형(평균·표준편차가 나오는 카드)만 센다"]))
    # 4 주간 비율
    tops = {r[0]: r for r in pyops.top5(df["shift"])}
    p = tops["주간"][2]
    q.append(q_num(5, f"{C('shift')}에서 <b>주간</b>이 차지하는 비율(%)을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.", p, 2, "기초정보분석",
                   explain=f"최빈값 표: 주간 {tops['주간'][1]}건 / 전체 {len(df)}행 × 100 ≈ {p:.4f}%.",
                   steps=st_basic(FILE, "shift", "최빈값 표의 비율")))
    # 5 히트맵 (10)
    num = [x for x in df.columns if pyops.is_numeric(df[x])]
    corr = df[num].corr()["temperature_c"].drop("temperature_c")
    opts = ["vibration_mm_s", "defect_rate_pct", "pressure_kpa", "machine_type"]
    pos = max(opts[:3], key=lambda x: corr[x])
    assert pos == "vibration_mm_s" and corr.drop(pos).max() < corr[pos] - 0.15, corr
    q.append(q_choice(10, f"히트맵(전체 데이터, 수치형 컬럼 전체)을 그렸을 때, <b>아래 보기 중에서</b> {C('temperature_c')}과 <b>양(+)의 상관계수가 가장 큰</b> 변수는?",
                      [C(o) for o in opts], C(pos), "데이터 시각화",
                      explain="temperature_c와의 상관계수: " + ", ".join(f"{o} {corr[o]:+.3f}" for o in opts[:3])
                              + ". machine_type은 범주형이라 히트맵에 나타나지 않는다(함정 보기).",
                      steps=st_heat(FILE)))
    # 6 박스 2중 조건 (10)
    g1 = df[df[OUT] == 1]
    meds = {k: pyops.box_stats(s)["median"] for k, s in g1.groupby("shift")["runtime_hours"]}
    lo = min(meds, key=meds.get)
    srt = sorted(meds.values())
    assert srt[1] - srt[0] > 3, meds
    q.append(q_text(10, f"박스차트(X={C(OUT)}, Y={C('runtime_hours')}, Hue={C('shift')})에서 {C(OUT)}가 <b>1</b>인 상자들 중 "
                        f"중앙값이 <b>가장 낮은</b> 교대조와 그 중앙값을 쓰시오. (예: 야간, 110.5)",
                    f"{lo}, {meds[lo]:g}", "데이터 시각화", accept=[f"{lo}, {meds[lo]:.2f}", f"{lo}, {meds[lo]:.1f}"],
                    explain="failure=1의 교대조별 median: " + ", ".join(f"{k} {v:.2f}" for k, v in meds.items())
                            + f" → 가장 낮은 것은 {lo}({meds[lo]:g}). '가장 낮은'을 '가장 큰'으로 읽지 않도록 주의.",
                    steps=st_box(FILE, "runtime_hours", OUT, "shift", item="median") + ["X=1 위치의 세 상자 중 median이 가장 낮은 것 선택"]))
    # 7 failure=1 defect Q3
    b = pyops.box_stats(g1["defect_rate_pct"])
    q.append(q_num(5, f"박스차트(Y={C('defect_rate_pct')}, X={C(OUT)})에서 <b>failure=1</b> 상자의 Q3를 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   b["q3"], 2, "데이터 시각화",
                   explain=f"failure=1 상자의 q3 ≈ {b['q3']:.4f} (q1 {b['q1']:.4f}, median {b['median']:.4f}). 상자의 윗변이 Q3이며 upper fence와 다르다.",
                   steps=st_box(FILE, "defect_rate_pct", OUT, item="q3")))
    # 8 pressure 최댓값 이상치
    b = pyops.box_stats(df["pressure_kpa"])
    assert b["max"] > b["upperfence"]
    q.append(q_num(5, f"박스차트(Y={C('pressure_kpa')})에서 위쪽 이상치(점) 중 <b>가장 큰 값</b>을 쓰시오.", b["max"], 0, "데이터 시각화",
                   explain=f"upper fence {b['upperfence']:.0f}보다 큰 점들이 이상치이고, 맨 위 점 = max = {b['max']:.0f}. 기초정보분석의 maximum과 같다.",
                   steps=st_box(FILE, "pressure_kpa", item="max")))
    # 9 평균 대체 → 평균 불변
    p1 = pyops.apply_ops(df, OPS[:1])
    m0, m1 = df["temperature_c"].mean(), p1["temperature_c_IM"].mean()
    q.append(q_num(5, f"데이터 가공에서 {C('temperature_c')}의 결측값을 평균값(mean)으로 대체했다. 새로 생긴 {C('temperature_c_IM')}의 <b>평균(mean)</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   m1, 2, "데이터 가공", bullets=[base_line(o) for o in OPS[:1]],
                   explain=f"평균으로 결측을 채우면 평균은 변하지 않는다: 원본 mean {m0:.4f} = 대체 후 mean {m1:.4f}. (표준편차는 조금 줄어든다)",
                   steps=st_proc(FILE, OPS[:1])[:-1] + [f"기초정보분석에서 {C('temperature_c_IM')}의 mean 확인"]))
    # 10 결측 행 삭제 후 행 수
    p2 = pyops.apply_ops(df, OPS[:2])
    q.append(q_num(5, f"이어서 {C('pressure_kpa')}에 <b>missing_filter</b>를 적용해 결측 행을 삭제했다. 남은 <b>전체 행 수</b>는?", len(p2), 0, "데이터 가공",
                   bullets=[base_line(OPS[1])],
                   explain=f"pressure_kpa 결측 {miss['pressure_kpa']}개 행이 지워진다: {len(df)} − {miss['pressure_kpa']} = {len(p2)}.",
                   steps=[base_line(OPS[1]), "가공 결과 화면(또는 저장 후 기초정보분석 num_of_obs)에서 행 수 확인"]))
    # 11 percentile_filter 후 sd (10)
    p3 = pyops.apply_ops(df, OPS[:3])
    v2 = p2["temperature_c_IM"].dropna().to_numpy(dtype=float)
    lo_b, hi_b = np.quantile(v2, 0.01), np.quantile(v2, 0.99)
    sd = p3["temperature_c_IM"].std(ddof=1)
    q.append(q_num(10, f"이어서 전처리로 생성된 {C('temperature_c_IM')}의 이상치를 <b>percentile_filter</b>(파라미터는 기본값)로 제거했다. 필터 후 {C('temperature_c_IM')}의 <b>표준편차(sd)</b>를 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   sd, 2, "데이터 가공", bullets=[base_line(OPS[2])],
                   explain=f"기본값 lower_limit 0.01 · upper_limit 0.99 → 하위 1% 값 {lo_b:.2f} 미만, 상위 1% 값 {hi_b:.2f} 초과인 {len(p2) - len(p3)}행이 지워져 {len(p3)}행이 남는다. "
                           f"sd: 필터 전 {p2['temperature_c_IM'].std(ddof=1):.4f} → 필터 후 {sd:.4f}. 고온 이상치가 빠지면서 sd가 줄어든다.",
                   steps=[base_line(OPS[2]), f"기초정보분석에서 {C('temperature_c_IM')}의 sd 확인"]))
    # 12 제곱근 변환 분포 해석
    p4 = pyops.apply_ops(df, OPS)
    sk0 = p3["runtime_hours"].skew()
    sk1 = p4["runtime_hours_SQRT"].skew()
    assert sk0 > 0.9 and abs(sk1) < 0.25 and len(p4) == len(p3), (sk0, sk1)
    right = "변환 후 데이터는 값들이 가운데를 중심으로 비교적 고르게(좌우 대칭에 가깝게) 분포한다"
    q.append(q_choice(5, f"이어서 {C('runtime_hours')}에 <b>numeric_transformer</b>(strategy Square Root)를 적용하고 [가공데이터 저장]했다. "
                         f"분포차트로 변환 후 컬럼 {C('runtime_hours_SQRT')}의 분포를 확인했을 때 옳은 설명은?",
                      ["변환 후 데이터는 값들이 오른쪽으로 길게 늘어진 형태이다",
                       "변환 후 데이터는 값들이 특정 구간에 집중되지 않고 넓게 퍼져 있다",
                       right, "변환 후 데이터는 전체 데이터 개수가 감소한다"],
                      right, "데이터 가공", bullets=[base_line(OPS[3])], keep_order=True,
                      explain=f"runtime_hours는 왜도 {sk0:.2f}로 오른쪽 꼬리가 길다. 제곱근을 씌우면 큰 값이 많이 줄어 왜도 {sk1:.2f}의 "
                              f"좌우 대칭에 가까운 모양이 된다. 변환은 행을 지우지 않는다(행 수 {len(p4)} 그대로).",
                      steps=[base_line(OPS[3]), f"<b>[가공데이터 저장]</b> → {C(fp)}",
                             f"시각화 분석 › 분포차트에서 {C('runtime_hours')}, {C('runtime_hours_SQRT')}을 차례로 그려 비교"]))
    # 13 ML Precision (10)
    picks = ["knn", "lr", "lightgbm"]
    rows = [r for r in ml["rows"] if r["index"] in picks]
    bst = best(rows, "Prec.")
    acc_b = best(rows, "Accuracy")
    q.append(q_choice(10, f"가공 데이터({C(fp)})로 아래 조건의 머신러닝 학습을 했다. 다음 세 모델 중 <b>정밀도(Prec.) 평균</b>이 가장 높은 모델은?",
                      [r["model"] for r in rows], bst["model"], "머신러닝", bullets=ml_bullets(t, fp),
                      explain=f"{C(OUT)}는 0/1 정수라 Numeric으로 자동 지정된다 → Categorical로 바꿔야 분류 모델이 학습된다. "
                              f"결측 원본 temperature_c와 변환 전 runtime_hours는 제외한다. Prec.: "
                              + ", ".join(f"{r['model']} {r['metrics']['Prec.']:.4f}" for r in rows)
                              + (f". 결과 표는 기본으로 Accuracy 순 정렬이고 Accuracy 1위는 {acc_b['model']}라서, Prec. 열을 따로 읽지 않으면 틀린다."
                                 if acc_b is not bst else ". 결과 표는 기본으로 Accuracy 순 정렬이므로 정렬과 상관없이 Prec. 열을 직접 비교해야 한다."),
                      steps=st_ml(fp, OUT, "Prec.") + ["타겟 데이터 불균형 처리 <b>RandomUnderSampler</b>"]))
    # 14 DL class-1 f1 (10)
    f1 = per_class(dl)["1"]["f1_score"]
    f0 = per_class(dl)["0"]["f1_score"]
    q.append(q_num(10, f"가공 데이터로 아래 조건의 딥러닝 학습을 하고 <b>[모델 저장]</b>했다. 결과의 per_class_stats에서 <b>클래스 \"1\"의 f1_score</b>를 소수점 다섯째 자리에서 반올림하여 넷째 자리까지 쓰시오.",
                   f1, 4, "딥러닝", bullets=dl_bullets(t, fp),
                   explain=f"per_class_stats[\"1\"].f1_score ≈ {f1:.4f}. 클래스 \"0\"의 f1({f0:.4f})은 다수 클래스라 훨씬 높으니 혼동하지 말 것. "
                           f"Output 데이터 유형을 Category로 바꾼 뒤 <b>Output 컬럼의 활성함수</b>를 sigmoid로 지정한다(FC 레이어 활성함수 아님).",
                   steps=st_dl(fp, OUT, ["Output 데이터 유형 <b>Category</b>, Output 활성함수 <b>sigmoid</b>, FC 레이어 수 2, 크기 64, 드롭아웃 0.2",
                                         "범주형 Input 3개의 인코더 <b>sparse</b>", "Epochs 30, Batch Size 128"])))
    # 15 시뮬레이션
    pred = dl["sims"][0]["pred"]
    vals = ", ".join(f"{C(k)}={v}" for k, v in sorted(SIM.items()))  # 시뮬레이션 입력 칸과 같은 순서(알파벳순)
    q.append(q_choice(5, "저장한 딥러닝 모델로 아래 조건의 설비를 시뮬레이션했을 때 예측 결과는?",
                      ["고장 (1)", "정상 (0)"], "고장 (1)" if str(pred) == "1" else "정상 (0)", "AI 모델 활용",
                      bullets=[vals], keep_order=True,
                      explain=f"시뮬레이션 결과 {C(OUT + '_predictions')} = {pred} (확률 {dl['sims'][0]['proba']:.2f}). "
                              "교대조(shift)까지 모든 값을 지정했다 — 비워 두면 드롭다운 기본값이 들어가 결과가 달라질 수 있다. "
                              "_IM·_SQRT 컬럼 칸에 값을 넣는다.",
                      steps=st_use("시뮬레이션") + ["제시된 값을 모두 입력 → [시뮬레이션]"]))
    return q


def base_line(o):
    from .base import op_line
    return op_line(o)
