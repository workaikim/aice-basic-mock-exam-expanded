"""교재 실전형 A-4 — 스마트팜 시간대별 에너지 사용량 (회귀). 스캔 교재 실전 모의고사 4회의 출제 구조를 따라 자체 데이터로 재구성."""
import numpy as np
import pandas as pd

from .base import (C, inject_missing, process_bullets, ml_bullets, dl_bullets, pyops, best, dl_variant,  # noqa: F401
                   q_num, q_choice, q_text, q_task, hist_q, top_ratio, st_basic, st_box, st_dist, st_heat, st_proc,
                   st_ml, st_dl, st_use, bin_label)

INFO = {"label": "교재 A · 4회", "group": "교재 실전형 A · basic-mock",
        "source": "AICE BASIC 교재(와이즈교육) 실전 모의고사 4회의 문항을 1:1로 옮김(묻는 내용·조건 동일) · 데이터와 문장은 자체 제작"}
FILE = "smartfarm_energy.csv"
OUT = "energy_kwh"
META = {
    "title": "스마트팜 시간대별 에너지 사용량 예측 (회귀)", "task": "regression", "target": OUT, "file": FILE,
    "scenario": "스마트팜 운영사는 계약재배 단가를 정하기 위해 온실 운영에 드는 에너지를 미리 알고 싶어 한다. 온실 센서(내부 온도·습도·CO2·조명·관수량·환기 강도·외부 기온)와 작물 유형·생육 단계·운영 모드를 시간대 블록(Day/Night)마다 기록했다. 데이터 1행은 한 온실의 한 시간대 블록 기록이다.",
    "mission": "온실 환경·운영 정보로 시간대 블록별 에너지 사용량(energy_kwh, kWh)을 예측하는 AI 모델을 만든다.",
    "columns": [
        ["inside_temp", "온실 내부 온도(°C)"], ["inside_humidity", "온실 내부 습도(%)"], ["co2_ppm", "내부 CO2 농도(ppm)"],
        ["light_intensity", "인공 조명 세기(μmol/m²/s)"], ["irrigation_liter", "관수량(L)"], ["ventilation_rate", "환기 강도(0~1)"],
        ["outside_temp", "외부 기온(°C)"], ["crop_type", "작물 유형(Leafy/Fruit/Flower)"], ["growth_stage", "생육 단계(Early/Mid/Late)"],
        ["operation_mode", "운영 모드(Auto/Manual/EnergySave)"], ["time_block", "시간대 블록(Day/Night)"],
        ["energy_kwh", "해당 시간대 블록의 에너지 사용량(kWh) — 타깃"],
    ],
}
OPS = [{"type": "impute", "col": "co2_ppm", "strategy": "mean"},
       {"type": "impute", "col": "ventilation_rate", "strategy": "mean"},
       {"type": "impute", "col": "operation_mode", "strategy": "constant", "fill": "Auto"}]
INPUTS = ["inside_temp", "inside_humidity", "co2_ppm_IM", "light_intensity", "irrigation_liter", "ventilation_rate_IM",
          "outside_temp", "crop_type", "growth_stage", "operation_mode_IM", "time_block"]
CATS = ["crop_type", "growth_stage", "operation_mode_IM", "time_block"]
SIM = {"inside_temp": 19.5, "inside_humidity": 70, "co2_ppm_IM": 720, "light_intensity": 260, "irrigation_liter": 1.4,
       "ventilation_rate_IM": 0.2, "outside_temp": 6, "crop_type": "Leafy", "growth_stage": "Early",
       "operation_mode_IM": "EnergySave", "time_block": "Night"}
DL_CHANGE = {"epochs": 50, "lr": 0.01}
TRAIN = {
    "process_ops": OPS,
    "ml": {"out": OUT, "dtype": "Numeric", "inputs": INPUTS, "ratio": 0.7, "cv": "kfold", "folds": 10,
           "imbalance": "없음", "outlier": "포함", "models": ["lr", "dt", "lightgbm"]},
    "dl": {"out": OUT, "outType": "Numerical", "inputs": INPUTS,
           "outCfg": {"activation": "relu", "fcLayers": 1, "fcSize": 128, "dropout": 0.2},
           "encoders": {c: ("sparse" if c in CATS else "passthrough") for c in INPUTS},
           "epochs": 20, "batch": 128, "earlyStop": 5, "optimizer": "adam", "lr": 0.001},
    "dl_extra": [DL_CHANGE],
    "sims": [SIM],
}
CAT_COLS = ["crop_type", "growth_stage", "operation_mode", "time_block"]


def gen(seed: int = 6404) -> pd.DataFrame:
    R = lambda k: np.random.default_rng([seed, k])  # noqa: E731  (변수마다 독립 난수열)
    n = 4000
    crop = R(1).choice(["Leafy", "Fruit", "Flower"], n, p=[0.40, 0.35, 0.25])
    stage = R(2).choice(["Early", "Mid", "Late"], n, p=[0.30, 0.40, 0.30])
    mode = R(3).choice(["Manual", "Auto", "EnergySave"], n, p=[0.41, 0.38, 0.21])
    tb = np.where(R(4).random(n) < 0.57, "Day", "Night")
    day = tb == "Day"
    out_t = np.round(R(5).normal(14, 7.5, n) - 4 * ~day, 1)
    in_t = np.round(np.where(day, 23.0, 18.5) + 0.15 * (out_t - 14) + R(6).normal(0, 1.2, n), 1)
    hum_mu = pd.Series(crop).map({"Leafy": 72, "Fruit": 65, "Flower": 60}).to_numpy()
    in_h = np.round(np.clip(hum_mu + R(7).normal(0, 5.5, n), 35, 98), 1)
    co2_mu = pd.Series(stage).map({"Early": 830, "Mid": 760, "Late": 700}).to_numpy() - 40 * day
    co2 = np.round(co2_mu + R(8).normal(0, 85, n)).astype(float)
    light = np.round(np.clip(np.where(day, R(9).normal(160, 55, n), R(10).normal(292, 36, n)), 0, None), 1)
    irr_mu = pd.Series(crop).map({"Leafy": 1.6, "Fruit": 3.0, "Flower": 2.0}).to_numpy()
    irr_sd = pd.Series(crop).map({"Leafy": 0.45, "Fruit": 0.95, "Flower": 0.55}).to_numpy()
    irr = np.clip(irr_mu + 0.25 * day + R(11).normal(0, 1, n) * irr_sd, 0.1, None)
    burst = (crop == "Leafy") & (R(12).random(n) < 0.02)  # 배관 세척·일괄 관수 같은 드문 대량 관수
    irr = np.round(np.where(burst, R(13).uniform(6.5, 11.5, n), irr), 2)
    vent = np.round(np.clip(0.35 + 0.05 * (in_t - 20) + 0.1 * day + R(14).normal(0, 0.12, n), 0, 1), 2)
    mode_mul = pd.Series(mode).map({"Manual": 1.08, "Auto": 1.0, "EnergySave": 0.82}).to_numpy()
    crop_eff = pd.Series(crop).map({"Leafy": 0.0, "Fruit": 1.5, "Flower": 0.8}).to_numpy()
    pump = 3.0 * np.minimum(irr, 4) + 0.8 * np.clip(irr - 4, 0, None)  # 관수 펌프: 일정량 이상은 증가폭 둔화
    heat = 0.03 * np.clip(16 - out_t, 0, None) ** 2                    # 난방: 추울수록 가파르게 증가
    fan = 3.5 * vent * (in_t > 23)                                     # 고온일 때만 환기팬 가동
    kwh = (4 + pump + 0.02 * light + fan + heat + crop_eff) * mode_mul + R(15).normal(0, 1.2, n)
    kwh = np.round(np.clip(kwh, 1, None), 2)
    df = pd.DataFrame({"inside_temp": in_t, "inside_humidity": in_h, "co2_ppm": co2, "light_intensity": light,
                       "irrigation_liter": irr, "ventilation_rate": vent, "outside_temp": out_t, "crop_type": crop,
                       "growth_stage": stage, "operation_mode": mode, "time_block": tb, OUT: kwh})
    return inject_missing(R(16), df, {"co2_ppm": 0.05, "ventilation_rate": 0.04, "operation_mode": 0.07})


def questions(c):
    df, meta, t, proc, ml, dl = c
    fp = FILE.replace(".csv", "_processed.csv")
    q = []
    q.append(q_task("regression", OUT))
    q.append(q_choice(5, "이 분석에서 모델이 예측해야 하는 <b>타깃 변수</b>는?",
                      [C("light_intensity"), C("irrigation_liter"), C(OUT), C("operation_mode")], C(OUT), "데이터 이해",
                      explain=f"시나리오의 목표는 시간대 블록별 에너지 사용량이므로 {C(OUT)}가 타깃이다."))
    tops = {col: pyops.top5(df[col])[0] for col in CAT_COLS}
    win = max(tops, key=lambda k: tops[k][2])
    q.append(q_text(5, "범주형 변수 4개(crop_type, growth_stage, operation_mode, time_block) 중 <b>최빈값 비율이 가장 큰 변수의 이름</b>을 쓰시오.",
                    win, "기초정보분석",
                    explain="범주형 통계의 최빈값 비율: " + ", ".join(f"{k} {v[0]} {v[2]:.2f}%" for k, v in tops.items())
                            + f". 값이 2개(Day/Night)뿐인 {win}의 비율이 가장 크다. 최빈값({tops[win][0]})이 아니라 <b>변수 이름</b>을 답한다.",
                    steps=["데이터 분석 › 기초정보분석 → 범주형 컬럼 4개 선택 → [분석하기]", "각 컬럼의 최빈값 표에서 1위 <b>비율</b> 비교"]))
    q.append(q_num(5, f"{C(FILE)}에서 타깃({C(OUT)})을 제외한 <b>입력 변수</b>는 모두 몇 개인가?", len(df.columns) - 1, 0, "데이터 이해",
                   explain=f"데이터 정보의 컬럼 수 {len(df.columns)}개 − 타깃 1 = {len(df.columns) - 1}개. 타깃까지 세면 {len(df.columns)}로 틀린다.",
                   steps=["데이터 분석 › 기초정보분석 → 데이터 정보 카드의 컬럼 수 확인", "타깃 1개를 뺀다"]))
    num = [x for x in df.columns if pyops.is_numeric(df[x])]
    corr = df[num].corr()[OUT]
    opts = ["irrigation_liter", "ventilation_rate", "light_intensity"]
    pos = max(opts, key=lambda x: corr[x])
    q.append(q_choice(10, f"히트맵(전체 데이터, 수치형 컬럼 전체)을 그렸을 때, <b>아래 보기 중에서</b> {C(OUT)}와 <b>양(+)의 상관관계가 가장 강한</b> 변수는?",
                      [C(o) for o in opts] + [C("operation_mode")], C(pos), "데이터 시각화",
                      explain=f"{OUT}와의 상관계수: " + ", ".join(f"{o} {corr[o]:+.3f}" for o in opts)
                              + ". operation_mode는 범주형이라 히트맵에 나오지 않는다(보기의 함정).",
                      steps=st_heat(FILE)))
    q.append(hist_q(5, df["inside_humidity"], f"분포차트(X={C('inside_humidity')}, Hue={C('crop_type')})에서 <b>Fruit</b> 그룹의 가장 높은 막대는 몇 건인가?",
                    "데이터 시각화", groups=df["crop_type"], key="Fruit", ask="count",
                    steps=st_dist(FILE, "inside_humidity", hue="crop_type") + ["Fruit 막대 중 가장 높은 막대의 count를 읽는다"]))
    q.append(hist_q(5, df["light_intensity"], f"분포차트에서 {C('light_intensity')}를 {C('time_block')}으로 나누어 볼 때, <b>Night</b>에서 건수가 가장 많은 구간은?",
                    "데이터 시각화", groups=df["time_block"], key="Night", steps=st_dist(FILE, "light_intensity", hue="time_block")))
    meds = {k: pyops.box_stats(g)["median"] for k, g in df.groupby("growth_stage")["co2_ppm"]}
    topg = max(meds, key=meds.get)
    q.append(q_choice(5, f"박스차트(X={C('growth_stage')}, Y={C('co2_ppm')})에서 CO2 농도의 <b>중앙값이 가장 큰</b> 생육 단계는? (결측값은 무시)",
                      ["Early", "Mid", "Late"], topg, "데이터 시각화",
                      explain="생육 단계별 median: " + ", ".join(f"{k} {v:.1f}" for k, v in meds.items()) + ". 아직 가공 전이므로 원본 co2_ppm으로 그린다.",
                      steps=st_box(FILE, "co2_ppm", "growth_stage", item="median")))
    bx = {k: pyops.box_stats(g) for k, g in df.groupby("crop_type")["irrigation_liter"]}
    topc = max(bx, key=lambda k: bx[k]["max"])
    wide = max(bx, key=lambda k: bx[k]["q3"] - bx[k]["q1"])
    q.append(q_choice(5, f"박스차트(X={C('crop_type')}, Y={C('irrigation_liter')})에서 <b>가장 큰 이상치 값</b>이 나타나는 작물 유형은?",
                      ["Fruit", "Flower", "Leafy"], topc, "데이터 시각화",
                      explain="작물별 최댓값(가장 위 점): " + ", ".join(f"{k} {v['max']:.2f}" for k, v in sorted(bx.items()))
                              + f". 상자 길이(IQR)가 가장 긴 것은 {wide}"
                              + (f"({bx[wide]['q3'] - bx[wide]['q1']:.2f})라서 상자 크기로 고르면 오답이다." if wide != topc else "."),
                      steps=st_box(FILE, "irrigation_liter", "crop_type", item="max(가장 위 점)")))
    tv, tn, tp = top_ratio(proc["operation_mode_IM"])
    raw = {v: (cnt, pct) for v, cnt, pct in pyops.top5(df["operation_mode"])}
    nmiss = int(df["operation_mode"].isna().sum())
    mf = pyops.most_frequent(df["operation_mode"])
    q.append(q_num(10, f"데이터 가공에서 결측치를 아래처럼 처리하고 저장했다. 가공 데이터의 {C('operation_mode_IM')} <b>최빈값 비율(%)</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   tp, 2, "데이터 가공", bullets=process_bullets(OPS, FILE),
                   explain=f"범주형 결측 {nmiss}개를 최빈값이 아니라 <b>상수 'Auto'</b>로 채운다. 원본 비율 Auto {raw['Auto'][1]:.2f}%, Manual {raw['Manual'][1]:.2f}% → "
                           f"가공 후 최빈값 {tv} {tn}개, {tn}/{len(proc)}×100 ≈ {tp:.4f}%. most_frequent로 채우면 {mf}가 "
                           f"{(raw[mf][0] + nmiss) / len(df) * 100:.2f}%가 되어 다른 답이 나온다.",
                   steps=st_proc(FILE, OPS) + [f"기초정보분석 → {C(fp)} · {C('operation_mode_IM')} → 최빈값 표의 <b>비율</b>"]))
    picks = ["lr", "dt", "lightgbm"]
    mrows = [r for r in ml["rows"] if r["index"] in picks]
    bst = best(mrows, "MAE", lower=True)
    q.append(q_choice(10, "아래 조건으로 머신러닝 학습을 했을 때, 다음 세 모델 중 <b>MAE 평균 기준으로 성능이 가장 좋은</b> 모델은?",
                      [r["model"] for r in mrows], bst["model"], "머신러닝", bullets=ml_bullets(t, fp),
                      explain="MAE는 오차의 크기라 <b>작을수록</b> 좋다. " + ", ".join(f"{r['model']} {r['metrics']['MAE']:.4f}" for r in mrows) + ".",
                      steps=st_ml(fp, OUT, "MAE") + ["MAE는 오름차순(작은 값이 1위)"]))
    mae = dl["metrics"]["mean_absolute_error"]
    q.append(q_num(10, f"아래 조건으로 딥러닝 학습을 하고 <b>[모델 저장]</b>했다. 결과의 {C('mean_absolute_error')} 값을 소수점 다섯째 자리에서 반올림하여 넷째 자리까지 쓰시오.",
                   mae, 4, "딥러닝", bullets=dl_bullets(t, fp),
                   explain=f"mean_absolute_error ≈ {mae:.4f} (loss=MSE {dl['metrics']['loss']:.4f}, R2 {dl['metrics']['r2']:.4f}).",
                   steps=st_dl(fp, OUT, ["Output 데이터 유형 <b>Numerical</b>, 활성함수 relu, FC 레이어 수 1, 크기 128, 드롭아웃 0.2",
                                         "범주형 Input 4개의 인코더 <b>sparse</b>", "Epochs 20, Batch Size 128"])))
    IK = OUT  # AIDU [변수 영향도 확인]의 출력 변수
    imp = [k for k, _ in dl["importance"][IK]]
    opts = [imp[0], imp[3], imp[6], imp[-1]]
    q.append(q_choice(5, f"위에서 저장한 딥러닝 모델로 <b>변수 영향도 확인</b>(출력 변수 {C(IK)})을 했을 때 <b>영향력이 가장 큰</b> 변수는?",
                      [C(o) for o in opts], C(imp[0]), "AI 모델 활용",
                      explain="영향도 결과 순위: " + ", ".join(f"{i + 1}.{k}" for i, k in enumerate(imp)) + ".",
                      steps=st_use("변수 영향도 확인", f"출력 변수 {IK} → [분석하기]")))
    pred = dl["sims"][0]["pred"]
    vals = ", ".join(f"{C(k)}={v}" for k, v in sorted(SIM.items()))  # 시뮬레이션 입력 칸과 같은 순서(알파벳순)
    q.append(q_num(5, f"저장한 딥러닝 모델로 아래 조건의 시간대 블록 에너지 사용량({C(OUT)})을 예측하시오. 결과를 소수점 다섯째 자리에서 반올림하여 넷째 자리까지 쓰시오.",
                   pred, 4, "AI 모델 활용", bullets=[vals],
                   explain=f"시뮬레이션 결과 {C(OUT + '_predictions')} ≈ {pred:.4f} kWh. co2_ppm_IM·ventilation_rate_IM·operation_mode_IM 칸에 값을 넣는다.",
                   steps=st_use("시뮬레이션") + ["제시된 값을 모두 입력 → [시뮬레이션]"]))
    v = dl_variant(DL_CHANGE)
    mae2 = v["metrics"]["mean_absolute_error"]
    q.append(q_num(10, "12번과 같은 조건에서 <b>Epochs를 50</b>, <b>학습률(learning rate)을 0.01</b>로 바꿔 다시 학습했다. "
                       f"결과의 {C('mean_absolute_error')}를 소수점 다섯째 자리에서 반올림하여 넷째 자리까지 쓰시오.",
                   mae2, 4, "딥러닝",
                   explain=f"두 값 모두 학습 Parameter 탭에 있다(학습률 기본값 0.001 → 0.01). Early Stop 5는 그대로라 실제 {v['epochs_run']}회 학습. "
                           f"MAE {mae:.4f} → {mae2:.4f}.",
                   steps=st_dl(fp, OUT, ["12번 설정 그대로, 학습 Parameter의 <b>Epochs 50</b>, <b>Learning Rate 0.01</b>"])))
    return q
