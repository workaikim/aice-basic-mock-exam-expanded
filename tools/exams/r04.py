"""교재 실전형 A-2 — 연구소 별관 일일 전력 사용량 (회귀). 스캔 교재 실전 모의고사 2회의 출제 구조를 따라 자체 데이터로 재구성."""
import numpy as np
import pandas as pd

from .base import (C, inject_missing, process_bullets, ml_bullets, dl_bullets, pyops, best, dl_variant,  # noqa: F401
                   q_num, q_choice, q_text, q_task, hist_q, st_basic, st_box, st_dist, st_heat, st_proc,
                   st_ml, st_dl, st_use)

INFO = {"label": "교재 A · 2회", "group": "교재 실전형 A · basic-mock",
        "source": "AICE BASIC 교재(와이즈교육) 실전 모의고사 2회의 문항을 1:1로 옮김(묻는 내용·조건 동일) · 데이터와 문장은 자체 제작"}
FILE = "energy_usage.csv"
OUT = "daily_energy_kwh"
META = {
    "title": "연구소 별관 일일 전력 사용량 예측 (회귀)", "task": "regression", "target": OUT, "file": FILE,
    "scenario": "OO연구소는 실험동 별관에 예비 전력 설비를 새로 들이기 위해 필요한 용량을 가늠하려 한다. 하루 단위로 기온·습도·냉방/난방 필요 지수·건물 사용률·설비 가동시간과 요일 구분·계절을 기록했다. 냉방·난방 필요 지수와 건물 사용률은 전력량에 비선형으로 작용하는 것으로 알려져 있다. 데이터 1행은 하루를 뜻한다.",
    "mission": "하루 기상·사용 기록으로 일일 전력 사용량(daily_energy_kwh, kWh)을 예측하는 AI 모델을 만든다.",
    "columns": [
        ["avg_temp", "일 평균 기온(°C)"], ["avg_humidity", "일 평균 습도(%)"],
        ["cooling_degree", "냉방 필요 지수(기온이 20°C를 넘는 정도)"], ["heating_degree", "난방 필요 지수(기온이 16°C에 못 미치는 정도)"],
        ["occupancy_rate", "건물 사용률(%, 5% 단위로 기록)"], ["equipment_runtime_hour", "주요 설비 일일 가동시간(시간)"],
        ["day_type", "요일 구분(Weekday/Weekend)"], ["season", "계절(Spring/Summer/Fall/Winter)"],
        ["daily_energy_kwh", "일일 전력 사용량(kWh) — 타깃"],
    ],
}
OPS = [{"type": "impute", "col": "avg_humidity", "strategy": "mean"},
       {"type": "impute", "col": "equipment_runtime_hour", "strategy": "mean"},
       {"type": "impute", "col": "day_type", "strategy": "most_frequent"}]
INPUTS = ["avg_temp", "avg_humidity_IM", "cooling_degree", "heating_degree", "occupancy_rate",
          "equipment_runtime_hour_IM", "day_type_IM", "season"]
CATS = ["day_type_IM", "season"]
SIM = {"avg_temp": 31.5, "avg_humidity_IM": 74, "cooling_degree": 11.5, "heating_degree": 0, "occupancy_rate": 90,
       "equipment_runtime_hour_IM": 16, "day_type_IM": "Weekday", "season": "Summer"}
DL_CHANGE = {"batch": 64}
TRAIN = {
    "process_ops": OPS,
    "ml": {"out": OUT, "dtype": "Numeric", "inputs": INPUTS, "ratio": 0.7, "cv": "kfold", "folds": 10,
           "imbalance": "없음", "outlier": "포함", "models": ["knn", "dt", "rf"]},
    "dl": {"out": OUT, "outType": "Numerical", "inputs": INPUTS,
           "outCfg": {"activation": "relu", "fcLayers": 1, "fcSize": 64, "dropout": 0},
           "encoders": {c: ("sparse" if c in CATS else "passthrough") for c in INPUTS},
           "epochs": 50, "batch": 128, "earlyStop": 5, "optimizer": "adam", "lr": 0.001},
    "dl_extra": [DL_CHANGE],
    "sims": [SIM],
}


def gen(seed: int = 4202) -> pd.DataFrame:
    R = lambda k: np.random.default_rng([seed, k])  # noqa: E731  (변수마다 독립 난수열 → 한 변수만 손봐도 나머지는 그대로)
    n = 2190  # 6년치(하루 = 1행)
    dates = pd.date_range("2019-01-01", periods=n, freq="D")
    doy = dates.dayofyear.to_numpy()
    month = dates.month.to_numpy()
    season = np.select([np.isin(month, [3, 4, 5]), np.isin(month, [6, 7, 8]), np.isin(month, [9, 10, 11])],
                       ["Spring", "Summer", "Fall"], "Winter")
    day_type = np.where(dates.dayofweek.to_numpy() >= 5, "Weekend", "Weekday")
    temp = np.round(12.5 + 14 * np.sin(2 * np.pi * (doy - 110) / 365.25) + R(1).normal(0, 2.8, n), 1)
    hum = np.round(np.clip(44 + 0.6 * (temp - 12.5) + R(2).gamma(1.2, 10.0, n) + R(3).normal(0, 2.5, n), 20, 98), 1)
    cool = np.round(np.clip(temp - 20 + R(4).normal(0, 0.8, n), 0, None), 1)
    heat = np.round(np.clip(16 - temp + R(5).normal(0, 0.8, n), 0, None), 1)
    occ = np.where(day_type == "Weekday", R(13).normal(0.74, 0.09, n), R(7).normal(0.33, 0.11, n))
    occ_pct = np.clip(np.round(occ * 20) * 5, 5, 95).astype(int)  # 5% 단위 기록 → 값 19종
    occ = occ_pct / 100
    run = np.round(np.clip(6 + 0.42 * heat + 0.30 * cool + 7 * occ + R(8).normal(0, 1.3, n), 1, 24), 2)
    kwh = 8 + 26 * occ + 1.6 * run + 0.09 * cool ** 1.8 + 0.55 * heat + 6 * (occ - 0.5) ** 2 * (cool > 5) + R(9).normal(0, 2.5, n)
    kwh = np.round(np.clip(kwh, 5, None), 2)
    df = pd.DataFrame({"avg_temp": temp, "avg_humidity": hum, "cooling_degree": cool, "heating_degree": heat,
                       "occupancy_rate": occ_pct, "equipment_runtime_hour": run, "day_type": day_type, "season": season,
                       OUT: kwh})
    return inject_missing(R(10), df, {"avg_humidity": 0.045, "equipment_runtime_hour": 0.05, "day_type": 0.035})


def questions(c):
    df, meta, t, proc, ml, dl = c
    fp = FILE.replace(".csv", "_processed.csv")
    q = []
    q.append(q_task("regression", OUT))
    q.append(q_choice(5, "이 분석에서 모델이 예측해야 하는 <b>종속변수(타깃)</b>는?",
                      [C(OUT), C("equipment_runtime_hour"), C("occupancy_rate"), C("cooling_degree")], C(OUT), "데이터 이해",
                      explain=f"시나리오의 목표가 '일일 전력 사용량' 예측이므로 {C(OUT)}가 타깃이다. 나머지는 전력량을 설명하는 입력 변수다."))
    rows = len(df)
    hm = int(df["avg_humidity"].isna().sum())
    q.append(q_num(5, f"{C(FILE)}은 1행이 하루 기록이다. 이 데이터는 <b>모두 며칠치</b> 기록인가?", rows, 0, "기초정보분석",
                   explain=f"기초정보분석의 행 수(size)는 {rows}. 결측이 있는 {C('avg_humidity')}의 개수(count)는 {rows - hm}라서, 그 칸을 보면 틀린다.",
                   steps=["데이터 분석 › 기초정보분석 → 데이터 정보 카드의 <b>행 수</b> 확인", "결측이 있는 컬럼의 count가 아니라 전체 행 수를 본다"]))
    mx = df[OUT].max()
    q.append(q_num(5, f"{C(OUT)}의 <b>최댓값(max)</b>을 소수점 둘째 자리까지 쓰시오.", mx, 2, "기초정보분석",
                   explain=f"수치형 통계의 maximum = {mx:.2f} kWh.", steps=st_basic(FILE, OUT, "maximum")))
    num = [x for x in df.columns if pyops.is_numeric(df[x])]
    corr = df[num].corr()["avg_temp"]
    opts = ["equipment_runtime_hour", "occupancy_rate", "avg_humidity"]
    neg = min(opts, key=lambda x: corr[x])
    q.append(q_choice(10, f"히트맵(전체 데이터, 수치형 컬럼 전체)을 그렸을 때, <b>아래 보기 중에서</b> {C('avg_temp')}와 <b>음(−)의 상관관계가 가장 강한</b> 변수는?",
                      [C(o) for o in opts] + [C("season")], C(neg), "데이터 시각화",
                      explain="avg_temp와의 상관계수(보기): " + ", ".join(f"{o} {corr[o]:+.3f}" for o in opts)
                              + ". season은 범주형이라 히트맵에 아예 나오지 않는다(보기의 함정). 기온이 낮을수록 난방 설비가 오래 돌아 가동시간과 음의 상관이 생긴다."
                              + f" 참고로 전체 컬럼 중에서는 heating_degree({corr['heating_degree']:+.3f})가 가장 강하지만, 기온이 16°C에 못 미치는 정도를 기온으로 계산한 파생 변수라 당연히 강하게 나오며 보기에는 없다.",
                      steps=st_heat(FILE)))
    bs = {k: pyops.box_stats(g) for k, g in df.groupby("season")["equipment_runtime_hour"]}
    meds = sorted(bs, key=lambda k: -bs[k]["median"])
    top = meds[0]
    assert bs[meds[0]]["median"] - bs[meds[1]]["median"] > 0.5, bs
    q.append(q_num(5, f"박스차트(X={C('season')}, Y={C('equipment_runtime_hour')})에서 <b>중앙값이 가장 큰 계절</b>의 중앙값을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   bs[top]["median"], 2, "데이터 시각화",
                   explain="계절별 중앙값: " + ", ".join(f"{k} {bs[k]['median']:.2f}" for k in sorted(bs))
                           + f" → 가운데 선이 가장 높은 상자는 {top}, median ≈ {bs[top]['median']:.4f}.",
                   steps=st_box(FILE, "equipment_runtime_hour", "season", item="가운데 선이 가장 높은 상자의 median")))
    wd = pyops.box_stats(df.loc[df["day_type"] == "Weekday", "occupancy_rate"])
    q.append(q_num(5, f"박스차트(X={C('day_type')}, Y={C('occupancy_rate')})에서 <b>Weekday의 Q3</b>를 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   wd["q3"], 2, "데이터 시각화",
                   explain=f"Weekday 상자의 윗변 q3 ≈ {wd['q3']:.4f}. 가운데 선(median {wd['median']:.2f})이나 아랫변(q1 {wd['q1']:.2f})을 읽으면 오답이다.",
                   steps=st_box(FILE, "occupancy_rate", "day_type", item="q3")))
    q.append(hist_q(5, df["avg_temp"], f"분포차트에서 {C('avg_temp')}를 <b>season으로 나누어</b> 볼 때, <b>Fall</b>(가을)에서 건수가 가장 많은 구간은?",
                    "데이터 시각화", groups=df["season"], key="Fall", steps=st_dist(FILE, "avg_temp", hue="season")))
    q.append(hist_q(5, df[OUT], f"분포차트(X={C(OUT)}, Hue={C('occupancy_rate')})에서 {C('occupancy_rate')}가 <b>70</b>인 날들만 볼 때, "
                                f"건수가 가장 많은 구간은?",
                    "데이터 시각화", groups=df["occupancy_rate"], key=70,
                    steps=st_dist(FILE, OUT, hue="occupancy_rate") + ["범례에서 <b>70</b>을 더블클릭하면 그 그룹만 남는다"]))
    med_im = pyops.col_stats(proc["avg_humidity_IM"])["median"]
    med_raw = pyops.col_stats(df["avg_humidity"])["median"]
    q.append(q_num(10, f"데이터 가공에서 결측치를 아래처럼 처리하고 저장했다(타깃은 대상 아님). 가공 데이터의 {C('avg_humidity_IM')} <b>중앙값(median)</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   med_im, 2, "데이터 가공", bullets=process_bullets(OPS, FILE),
                   explain=f"평균({df['avg_humidity'].mean():.2f})으로 결측 {int(df['avg_humidity'].isna().sum())}개를 채우면 중앙값이 평균 쪽으로 움직인다. "
                           f"원본 avg_humidity median {med_raw:.2f} → avg_humidity_IM median ≈ {med_im:.4f}.",
                   steps=st_proc(FILE, OPS) + [f"기초정보분석 → {C(fp)} · {C('avg_humidity_IM')} → <b>median</b>"]))
    picks = ["knn", "dt", "rf"]
    mrows = [r for r in ml["rows"] if r["index"] in picks]
    bst = best(mrows, "R2")
    q.append(q_choice(10, "아래 조건으로 머신러닝 학습을 했을 때, 다음 세 모델 중 <b>R2 평균</b>이 가장 높은 모델은?",
                      [r["model"] for r in mrows], bst["model"], "머신러닝", bullets=ml_bullets(t, fp),
                      explain="R2는 1에 가까울수록(클수록) 좋다. " + ", ".join(f"{r['model']} {r['metrics']['R2']:.4f}" for r in mrows)
                              + ". 타깃이 연속값이라 데이터 유형은 Numeric 그대로 둔다.",
                      steps=st_ml(fp, OUT, "R2")))
    mse = dl["metrics"]["loss"]
    q.append(q_num(10, f"아래 조건으로 딥러닝 학습을 하고 <b>[모델 저장]</b>했다. 결과의 MSE({C('loss')}) 값을 소수점 다섯째 자리에서 반올림하여 넷째 자리까지 쓰시오.",
                   mse, 4, "딥러닝", bullets=dl_bullets(t, fp),
                   explain=f"회귀에서 loss = mean_squared_error ≈ {mse:.4f} (MAE {dl['metrics']['mean_absolute_error']:.4f}, R2 {dl['metrics']['r2']:.4f}).",
                   steps=st_dl(fp, OUT, ["Output 데이터 유형 <b>Numerical</b>, 활성함수 relu, FC 레이어 수 1, 크기 64, 드롭아웃 0",
                                         "범주형 Input 2개의 인코더 <b>sparse</b>", "Epochs 50, Batch Size 128"])))
    IK = OUT  # AIDU [변수 영향도 확인]의 출력 변수
    imp = [k for k, _ in dl["importance"][IK]]
    top5, rest = imp[:5], imp[5:]
    opts = top5[:3] + [rest[-1]]
    q.append(q_choice(5, f"위에서 저장한 딥러닝 모델로 <b>변수 영향도 확인</b>(출력 변수 {C(IK)})을 했을 때 <b>상위 5개에 들지 않는</b> 변수는?",
                      [C(o) for o in opts], C(rest[-1]), "AI 모델 활용",
                      explain="영향도 결과 순위: " + ", ".join(f"{i + 1}.{k}" for i, k in enumerate(imp)) + ".",
                      steps=st_use("변수 영향도 확인", f"출력 변수 {IK} → [분석하기]")))
    pred = dl["sims"][0]["pred"]
    vals = ", ".join(f"{C(k)}={v}" for k, v in sorted(SIM.items()))  # 시뮬레이션 입력 칸과 같은 순서(알파벳순)
    q.append(q_num(5, "저장한 딥러닝 모델로 아래 조건의 하루 전력 사용량을 예측하시오. 결과를 소수점 다섯째 자리에서 반올림하여 넷째 자리까지 쓰시오.",
                   pred, 4, "AI 모델 활용", bullets=[vals],
                   explain=f"시뮬레이션 결과 {C(OUT + '_predictions')} ≈ {pred:.4f} kWh. 결측을 채운 컬럼은 입력 칸 이름이 _IM으로 바뀌어 있다.",
                   steps=st_use("시뮬레이션") + ["제시된 값을 모두 입력 → [시뮬레이션]"]))
    v = dl_variant(DL_CHANGE)
    mse2 = v["metrics"]["loss"]
    q.append(q_num(10, "12번과 같은 조건에서 <b>가중치를 한 번 업데이트할 때 사용하는 데이터 묶음의 크기</b>만 64로 바꿔 다시 학습했다. 결과의 MSE(loss)를 소수점 다섯째 자리에서 반올림하여 넷째 자리까지 쓰시오.",
                   mse2, 4, "딥러닝",
                   explain=f"설명이 가리키는 하이퍼파라미터는 <b>Batch Size</b>(128 → 64). Epochs(전체 데이터를 몇 번 반복 학습하는지)와 헷갈리지 말 것. "
                           f"MSE {mse:.4f} → {mse2:.4f}.",
                   steps=st_dl(fp, OUT, ["12번 설정 그대로, 학습 Parameter의 <b>Batch Size 64</b>"])))
    return q
