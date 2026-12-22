"""교재 실전형 A-5 — 온라인·모바일 결제 이상 거래 탐지 (분류). 스캔 교재 실전 모의고사 5회의 출제 구조를 따라 자체 데이터로 재구성."""
import numpy as np
import pandas as pd

from .base import (C, inject_missing, process_bullets, ml_bullets, dl_bullets, pyops, best, per_class,  # noqa: F401
                   q_num, q_choice, q_text, q_task, hist_q, top_ratio, dl_variant, fmt, st_basic, st_box, st_dist, st_heat,
                   st_proc, st_ml, st_dl, st_use)

INFO = {"label": "교재 A · 5회", "group": "교재 실전형 A · basic-mock",
        "source": "AICE BASIC 교재(와이즈교육) 실전 모의고사 5회의 문항을 1:1로 옮김(묻는 내용·조건 동일) · 데이터와 문장은 자체 제작"}
FILE = "fraud_detection.csv"
OUT = "label_fraud"
META = {
    "title": "결제 이상 거래 탐지 (분류)", "task": "classification", "target": OUT, "file": FILE,
    "scenario": "한 은행은 온라인·모바일 결제에서 생기는 사기 의심 거래를 사람이 일일이 확인하기 어려워 자동으로 걸러내는 모델을 도입하려 한다. 거래 금액·시각·직전 거래와의 간격·당일 거래 횟수·최근 7일 평균 금액·거주지와의 거리와 결제 수단·가맹점 업종·국가·기기를 모았다. 데이터 1행은 거래 1건이다.",
    "mission": "거래 기록으로 이상 거래 여부(label_fraud: 1=이상 거래, 0=정상 거래)를 예측하는 AI 모델을 만든다.",
    "columns": [
        ["transaction_amount", "거래 금액(달러)"], ["transaction_hour", "거래 시각(0~23시)"],
        ["transaction_interval_min", "직전 거래와의 간격(분)"], ["daily_transaction_count", "당일 거래 횟수"],
        ["avg_transaction_amount_7d", "최근 7일 평균 거래 금액(달러)"], ["distance_from_home_km", "거주지와 거래 장소 사이 거리(km)"],
        ["payment_method", "결제 수단(Card/Mobile/Online)"], ["merchant_category", "가맹점 업종(Retail/Food/Digital/Travel)"],
        ["country", "거래 국가 구분(Domestic/Overseas)"], ["device_type", "결제 기기(Mobile/PC/Tablet)"],
        ["label_fraud", "이상 거래 여부(1=이상 거래, 0=정상 거래) — 타깃"],
    ],
}
OPS = [{"type": "impute", "col": "transaction_interval_min", "strategy": "most_frequent"},
       {"type": "impute", "col": "distance_from_home_km", "strategy": "most_frequent"},
       {"type": "impute", "col": "device_type", "strategy": "constant", "fill": "PC"}]
INPUTS = ["transaction_amount", "transaction_hour", "transaction_interval_min_IM", "daily_transaction_count",
          "avg_transaction_amount_7d", "distance_from_home_km_IM", "payment_method", "merchant_category", "country", "device_type_IM"]
CATS = ["payment_method", "merchant_category", "country", "device_type_IM"]
SIM = {"transaction_amount": 640, "transaction_hour": 4, "transaction_interval_min_IM": 2, "daily_transaction_count": 9,
       "avg_transaction_amount_7d": 95, "distance_from_home_km_IM": 260, "payment_method": "Online",
       "merchant_category": "Digital", "country": "Overseas", "device_type_IM": "Mobile"}
RETRAIN = {"outCfg": {"dropout": 0.2}, "epochs": 50}
TRAIN = {
    "process_ops": OPS,
    "ml": {"out": OUT, "dtype": "Categorical", "inputs": INPUTS, "ratio": 0.7, "cv": "stratifiedkfold", "folds": 10,
           "imbalance": "없음", "outlier": "포함", "models": ["lr", "dt", "rf"]},
    "dl": {"out": OUT, "outType": "Category", "inputs": INPUTS,
           "outCfg": {"activation": "softmax", "fcLayers": 1, "fcSize": 128, "dropout": 0},
           "encoders": {c: ("sparse" if c in CATS else "passthrough") for c in INPUTS},
           "epochs": 20, "batch": 256, "earlyStop": 5, "optimizer": "adam", "lr": 0.001},
    "dl_extra": [RETRAIN],
    "sims": [SIM],
}


def gen(seed: int = 3505) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 5000
    # 시간대별 거래량(낮 많음·새벽 적음)과 시간대별 이상 거래 가중치(새벽 4시 최고)
    vol = np.array([1.2, 0.8, 0.6, 0.5, 0.5, 1.0, 3.0, 4.0, 5.5, 6.5, 6.5, 6.5, 7.0, 6.5, 6.0, 6.0, 6.0, 6.5, 7.0, 7.0, 6.0, 4.5, 3.0, 2.0])
    hour = rng.choice(24, n, p=vol / vol.sum())
    hb = np.zeros(24)
    hb[[0, 1, 2, 3, 4, 5, 6, 23]] = [0.9, 1.3, 1.6, 2.1, 2.6, 1.9, 1.3, 0.5]
    country = rng.choice(["Domestic", "Overseas"], n, p=[0.8, 0.2])
    merch = rng.choice(["Retail", "Food", "Digital", "Travel"], n, p=[0.36, 0.30, 0.22, 0.12])
    pay = rng.choice(["Card", "Mobile", "Online"], n, p=[0.48, 0.30, 0.22])
    dev = np.where(pay == "Mobile", rng.choice(["Mobile", "PC", "Tablet"], n, p=[0.85, 0.05, 0.10]),
                   rng.choice(["Mobile", "PC", "Tablet"], n, p=[0.42, 0.40, 0.18]))
    dev_b = pd.Series(dev).map({"Mobile": 1.25, "PC": 1.0, "Tablet": 0.92}).to_numpy()
    avg7 = np.round(rng.lognormal(np.log(105), 0.32, n) * dev_b, 2)
    dcount = rng.poisson(2.2, n) + 1
    dist = rng.lognormal(np.log(7), 0.8, n) + (country == "Overseas") * rng.uniform(80, 400, n)
    logit = (-4.05 + hb[hour] + (country == "Overseas") * 1.3 + (pay == "Online") * 0.6 + (dcount - 3) * 0.28
             + np.log1p(dist) * 0.32 + rng.normal(0, 0.5, n))
    fraud = rng.random(n) < 1 / (1 + np.exp(-logit))
    over_b = np.where(country == "Overseas", 1.8, 1.0)
    amt = avg7 * rng.lognormal(-0.25, 0.36, n) * over_b
    big = rng.uniform(1.4, 4.6, n) * avg7 * over_b
    small = avg7 * rng.lognormal(-0.7, 0.45, n)
    amt = np.where(fraud, np.where(rng.random(n) < 0.3, small, big), amt)
    amt = np.where(amt > 900, 900 + (amt - 900) * 0.35, amt)  # 아주 큰 금액은 완만하게 눌러 범위를 줄임
    amt = np.round(np.clip(amt, 1.0, None), 2)
    dist = np.where(fraud & (rng.random(n) < 0.55), dist + rng.uniform(20, 160, n), dist)
    dcount = np.where(fraud, dcount + rng.integers(0, 4, n), dcount)
    legit_iv = np.where(rng.random(n) < 0.15, rng.geometric(0.3, n), np.round(rng.gamma(1.4, 70, n)) + 1)
    fraud_iv = np.where(rng.random(n) < 0.7, rng.geometric(0.38, n), np.round(rng.gamma(1.4, 50, n)) + 1).astype(float)
    interval = np.where(fraud, fraud_iv, legit_iv)
    df = pd.DataFrame({"transaction_amount": amt, "transaction_hour": hour, "transaction_interval_min": interval,
                       "daily_transaction_count": dcount, "avg_transaction_amount_7d": avg7,
                       "distance_from_home_km": np.round(dist, 1), "payment_method": pay, "merchant_category": merch,
                       "country": country, "device_type": dev, OUT: fraud.astype(int)})
    # 행 순서는 무작위라 의미가 없다: Food 최대 금액 행이 앞 2000행 밖에 오도록 자리를 바꿔 '데이터 범위' 문항이 성립하게 한다
    i = int(df.loc[df["merchant_category"] == "Food", "transaction_amount"].idxmax())
    if i < 2000:
        j = n - 1 - i
        df.iloc[[i, j]] = df.iloc[[j, i]].to_numpy()
    df = df.astype({"transaction_hour": int, "daily_transaction_count": int, OUT: int})
    return inject_missing(rng, df, {"transaction_interval_min": 0.04, "distance_from_home_km": 0.035, "device_type": 0.05})


def questions(c):
    df, meta, t, proc, ml, dl = c
    fp = FILE.replace(".csv", "_processed.csv")
    q = []
    q.append(q_task("classification", OUT))
    nrow = len(df)
    cnt_iv = int(df["transaction_interval_min"].notna().sum())
    q.append(q_num(5, f"{C(FILE)}에는 거래 1건이 1행으로 기록되어 있다. 이 파일에 담긴 <b>거래 기록은 모두 몇 건</b>인가?", nrow, 0, "기초정보분석",
                   explain=f"데이터 정보의 num_of_obs(행 수) = {nrow}. 결측이 있는 {C('transaction_interval_min')} 카드의 결측 제외 개수({cnt_iv})를 보면 틀린다.",
                   steps=["데이터 분석 › 기초정보분석 → 데이터 범위를 전체 행 수로 맞춘다", "데이터 정보 카드의 <b>num_of_obs</b> 확인"]))
    top_pay = pyops.most_frequent(df["payment_method"])
    tp = pyops.top5(df["payment_method"])
    q.append(q_text(5, f"고객들이 가장 많이 사용한 결제 수단({C('payment_method')})은 무엇인가? 값 그대로 쓰시오.", top_pay, "기초정보분석",
                    explain="최빈값 표: " + ", ".join(f"{v} {n}건({p:.2f}%)" for v, n, p in tp) + ".",
                    steps=st_basic(FILE, "payment_method", "최빈값 1위")))
    sd = pyops.col_stats(df["transaction_interval_min"])["sd"]
    q.append(q_num(5, f"{C('transaction_interval_min')} 값들이 평균을 중심으로 얼마나 흩어져 있는지를 나타내는 기술통계량을 구하여 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   sd, 2, "기초정보분석",
                   explain=f"평균 주변의 흩어진 정도 = 표준편차(sd) ≈ {sd:.4f}. 분산(sd²)이나 IQR을 답하면 오답이다.",
                   steps=st_basic(FILE, "transaction_interval_min", "sd(표준편차)")))
    bno = pyops.box_stats(df.loc[df[OUT] == 0, "transaction_amount"])
    allmax = float(df["transaction_amount"].max())
    assert bno["max"] < allmax
    q.append(q_num(10, f"박스차트로 확인할 때, <b>정상 거래(0)</b> 가운데 가장 큰 {C('transaction_amount')}를 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오. (이상치 점 포함)",
                   bno["max"], 2, "데이터 시각화",
                   explain=f"X={C(OUT)}, Y={C('transaction_amount')} 박스차트의 0 상자 max ≈ {bno['max']:.2f} (upper fence {bno['upperfence']:.2f}가 아니라 맨 위 이상치 점). "
                           f"전체 최댓값 {allmax:.2f}는 이상 거래(1)에서 나온 값이라 오답이다.",
                   steps=st_box(FILE, "transaction_amount", OUT, item="max")))
    ct = pd.crosstab(df["transaction_hour"], df[OUT])
    f1 = ct[1].sort_values(ascending=False)
    h_fraud, h_fraud2 = int(f1.index[0]), int(f1.index[1])      # 정답, 이상 거래 2위
    h_total = int(ct.sum(axis=1).idxmax())                       # 전체 거래 최다 (색 구분 없이 가장 높은 막대)
    h_normal = int(ct[0].idxmax())                               # 정상 거래 최다 (0 막대를 읽은 경우)
    hrs = sorted({h_fraud, h_fraud2, h_total, h_normal})
    assert len(hrs) == 4 and f1.iloc[0] - f1.iloc[1] >= 3, (h_fraud, h_fraud2, h_total, h_normal)
    q.append(q_choice(10, f"분포차트(X={C('transaction_hour')}, Hue={C(OUT)})에서 <b>이상 거래(1)</b>가 가장 많이 발생한 시각은?",
                      [f"{h}시" for h in hrs], f"{h_fraud}시", "데이터 시각화", keep_order=True,
                      explain=f"이상 거래(1) 막대만 보면 {h_fraud}시가 {ct.loc[h_fraud, 1]}건으로 가장 높다({h_fraud2}시 {ct.loc[h_fraud2, 1]}건). "
                              f"{h_total}시는 전체 거래({ct.loc[h_total].sum()}건), {h_normal}시는 정상 거래(0, {ct.loc[h_normal, 0]}건)가 가장 많은 시각이라 막대 색을 구분하지 않으면 오답이다.",
                      steps=st_dist(FILE, "transaction_hour", hue=OUT) + ["1(이상 거래) 막대 중 가장 높은 막대의 시각을 고른다"]))
    tv, tn, tpct = top_ratio(proc["transaction_interval_min_IM"])
    nmiss = int(df["transaction_interval_min"].isna().sum())
    q.append(q_num(10, f"데이터 가공에서 결측치를 아래처럼 처리하고 저장했다. 가공 데이터의 {C('transaction_interval_min_IM')}에서 <b>최빈값의 비율(%)</b>을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   tpct, 2, "데이터 가공", bullets=process_bullets(OPS, FILE),
                   explain=f"수치형도 most_frequent로 채울 수 있다. 최빈값 {fmt(tv)}분이 원래 {tn - nmiss}건 + 결측 {nmiss}건 = {tn}건 → {tn}/{len(proc)}×100 ≈ {tpct:.4f}%. "
                           "수치형 컬럼도 기초정보분석의 최빈값 표에서 비율을 바로 읽을 수 있다.",
                   steps=st_proc(FILE, OPS) + [f"기초정보분석 → {C(fp)} · {C('transaction_interval_min_IM')} → 최빈값 표의 <b>비율</b>"]))
    meds = {k: pyops.box_stats(g)["median"] for k, g in proc.groupby("device_type_IM")["avg_transaction_amount_7d"]}
    mtop = max(meds, key=meds.get)
    ms = sorted(meds.values(), reverse=True)
    assert ms[0] - ms[1] > 5, meds
    q.append(q_choice(5, f"가공 데이터로 박스차트(X={C('device_type_IM')}, Y={C('avg_transaction_amount_7d')})를 그렸다. <b>중앙값이 가장 큰</b> 결제 기기는?",
                      ["PC", "Tablet", "Mobile"], mtop, "데이터 시각화",
                      explain="기기별 median: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(meds.items())) + ". 결측을 'PC'로 채웠기 때문에 원본 device_type과 PC 상자가 조금 다르다.",
                      steps=st_box(fp, "avg_transaction_amount_7d", "device_type_IM", item="median")))
    q.append(hist_q(5, proc["transaction_amount"], f"가공 데이터의 분포차트(X={C('transaction_amount')}, Hue={C('country')})에서 <b>Overseas</b> 거래의 건수가 가장 많은 구간은?",
                    "데이터 시각화", groups=proc["country"], key="Overseas",
                    steps=st_dist(fp, "transaction_amount", hue="country")))
    rng_n = 2000
    head = proc.iloc[:rng_n]
    fm = float(head.loc[head["merchant_category"] == "Food", "transaction_amount"].max())
    fm_all = float(proc.loc[proc["merchant_category"] == "Food", "transaction_amount"].max())
    assert abs(fm - fm_all) > 1
    q.append(q_num(5, f"가공 데이터로 박스차트(X={C('merchant_category')}, Y={C('transaction_amount')})를 그리되 <b>데이터 범위를 {rng_n}</b>으로 설정했다. "
                      f"<b>Food</b> 가맹점의 최대 거래 금액(max)을 소수점 셋째 자리에서 반올림하여 둘째 자리까지 쓰시오.",
                   fm, 2, "데이터 시각화",
                   explain=f"데이터 범위 {rng_n} = 앞에서부터 {rng_n}행만 사용. 이때 Food 상자의 max ≈ {fm:.2f}. 범위를 전체 행으로 두면 {fm_all:.2f}가 나와 오답이다.",
                   steps=[f"데이터 분석 › <b>시각화 분석</b> → 작업 데이터 {C(fp)}", f"시각화 유형 <b>박스차트</b>, 데이터 범위 슬라이더를 <b>{rng_n}</b>으로",
                          f"Y 컬럼 {C('transaction_amount')}, X 컬럼 {C('merchant_category')} → [분석하기]", "Food 상자의 <b>max</b> 확인"]))
    picks = ["lr", "dt", "rf"]
    rows = [r for r in ml["rows"] if r["index"] in picks]
    bst = best(rows, "F1")
    q.append(q_choice(10, "아래 조건으로 머신러닝 학습을 했을 때, 다음 세 모델 중 <b>F1 평균</b>이 가장 높은 모델은?",
                      [r["model"] for r in rows], bst["model"], "머신러닝", bullets=ml_bullets(t, fp),
                      explain=f"{C(OUT)}는 0/1 정수라 Numeric으로 자동 지정된다 → <b>Categorical</b>로 바꿔야 분류 모델이 학습된다. F1: "
                              + ", ".join(f"{r['model']} {r['metrics']['F1']:.4f}" for r in rows) + ". 정렬 기본값 Accuracy 열이 아니라 F1 열을 읽는다.",
                      steps=st_ml(fp, OUT, "F1")))
    acc = dl["metrics"]["accuracy"]
    q.append(q_num(10, f"아래 조건으로 딥러닝 학습을 하고 <b>[모델 저장]</b>했다. 결과의 {C('accuracy')} 값을 소수점 다섯째 자리에서 반올림하여 넷째 자리까지 쓰시오.",
                   acc, 4, "딥러닝", bullets=dl_bullets(t, fp),
                   explain=f"accuracy ≈ {acc:.4f}. Output 데이터 유형을 Numerical에서 <b>Category</b>로 바꾸고, Output 컬럼의 활성함수 softmax, 범주형 Input 4개의 인코더를 sparse로 바꾼다.",
                   steps=st_dl(fp, OUT, ["Output 컬럼: 데이터 유형 <b>Category</b>, 활성함수 <b>softmax</b>, FC 레이어 수 1, 크기 128, 드롭아웃 0",
                                         "범주형 Input 4개의 인코더 <b>sparse</b>", "Epochs 20, Batch Size 256"])))
    IK = f"{OUT}_1"  # AIDU [변수 영향도 확인]의 출력 변수
    imp = [k for k, _ in dl["importance"][IK]]
    top5, rest = imp[:5], imp[5:]
    opts = top5[:3] + [rest[-1]]
    q.append(q_choice(5, f"위에서 저장한 딥러닝 모델로 <b>변수 영향도 확인</b>(출력 변수 {C(IK)})을 했을 때 <b>상위 5개에 들지 않는</b> 변수는?",
                      [C(o) for o in opts], C(rest[-1]), "AI 모델 활용",
                      explain="영향도 결과 순위: " + ", ".join(f"{i + 1}. {k}" for i, k in enumerate(imp)) + ".",
                      steps=st_use("변수 영향도 확인", f"출력 변수 {IK} → [분석하기]")))
    pred = dl["sims"][0]["pred"]
    vals = ", ".join(f"{C(k)}={v}" for k, v in sorted(SIM.items()))  # 시뮬레이션 입력 칸과 같은 순서(알파벳순)
    q.append(q_choice(5, "저장한 딥러닝 모델로 아래 거래를 시뮬레이션했을 때 예측 결과는?",
                      ["1 (이상 거래)", "0 (정상 거래)"], "1 (이상 거래)" if str(pred) == "1" else "0 (정상 거래)", "AI 모델 활용",
                      bullets=[vals], keep_order=True,
                      explain=f"시뮬레이션 결과 {C(OUT + '_predictions')} = {pred} (probability {dl['sims'][0]['proba']:.4f}). "
                              "새벽·해외·원거리·짧은 거래 간격이 겹친 고위험 거래다. 결측을 채운 컬럼은 _IM 칸에 입력한다.",
                      steps=st_use("시뮬레이션") + ["제시된 값을 모두 입력 → [시뮬레이션]"]))
    v2 = dl_variant(RETRAIN)
    a2 = v2["metrics"]["accuracy"]
    q.append(q_num(5, "12번 딥러닝 설정에서 다음 두 가지만 바꿔 다시 학습했다. 결과의 accuracy를 소수점 다섯째 자리에서 반올림하여 넷째 자리까지 쓰시오.",
                   a2, 4, "딥러닝",
                   bullets=["학습 중 과적합을 막기 위해 <b>뉴런 일부를 무작위로 꺼 두는 비율</b>을 0.2로 변경",
                            "<b>학습 데이터 전체를 몇 번 반복해서 학습할지</b>를 정하는 값을 50으로 변경", "그 외 설정은 12번과 동일"],
                   explain=f"뉴런을 무작위로 끄는 비율 = 드롭아웃(Output 컬럼 설정), 전체 반복 횟수 = Epochs(학습 설정). 재학습 accuracy ≈ {a2:.4f} "
                           f"(12번 {acc:.4f}). {'Early Stop 5가 그대로라 검증 손실이 5번 연속 나아지지 않으면 50에폭 전에 멈춘다(실행 ' + str(v2['epochs_run']) + '에폭).' if v2['epochs_run'] < 50 else '50에폭을 모두 학습했다.'}",
                   steps=st_dl(fp, OUT, ["12번과 같은 설정에서 드롭아웃 <b>0.2</b>, Epochs <b>50</b>으로만 변경"])))
    return q
