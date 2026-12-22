"""실전형 C-3 — 공장 연간 전력사용량 (회귀). 문항이 묻는 내용과 조건은 실전 유형을 따르고 문장과 데이터는 자체 제작."""
import pandas as pd

from .base import (C, ROOT, ml_bullets, dl_bullets, pyops, best, dl_variant,
                   q_num, q_choice, q_task, st_basic, st_box, st_proc, st_ml, st_dl, st_use, op_line)

INFO = {"label": "실전 C · 3회", "group": "실전형 C", "source": "실전 유형(회귀)의 흐름을 따라 자체 제작 · 데이터는 가상"}
FILE = "energy.csv"
OUT = "usage_year"
META = {
    "title": "공장 에너지 사용량 예측 (회귀)", "task": "regression", "target": OUT, "file": FILE,
    "scenario": "보안 전문 A회사는 공장의 에너지를 관리해 주는 스마트 공장 솔루션을 판다. 전기를 많이 쓰는 공장일수록 솔루션의 효과가 크므로, 공장마다 1년 동안 쓸 전기를 미리 예측해 사용량이 많을 것으로 보이는 공장부터 찾아가려 한다. 데이터 1행은 공장 한 곳의 기록이며, 학습용으로 만든 가상 데이터다.",
    "mission": "공장의 에너지 사용 기록으로 연간 전력사용량(usage_year)을 예측하는 AI 모델을 만든다.",
    "columns": [
        ["factory_id", "공장번호"], ["usage_year", "연간 전력사용량 — 타깃"], ["usage_time", "시간당 사용량"],
        ["usage_winter", "겨울철 사용량"], ["usage_summer", "여름철 사용량"], ["usage_m_pk", "성수기 월평균 사용량"],
        ["dev_type", "전력사용유형(A/B)"], ["effective_yn", "에너지 효율대상 여부(해당/미해당)"],
        ["demand_yn", "수요 자원대상 여부(해당/미해당)"], ["managed_yn", "에너지 관리대상 여부(해당/미해당)"],
    ],
}
IMP = lambda c, s: {"type": "impute", "col": c, "strategy": s}  # noqa: E731
OE = lambda c: {"type": "encode", "col": c, "method": "ordinal"}  # noqa: E731
OPS = [{"type": "drop", "col": "factory_id"}, IMP("dev_type", "most_frequent"), IMP("demand_yn", "most_frequent"),
       IMP("managed_yn", "most_frequent"), IMP("usage_time", "median"), OE("demand_yn_IM"), OE("managed_yn_IM")]
INPUTS = ["usage_winter", "usage_summer", "usage_m_pk", "effective_yn", "dev_type_IM", "usage_time_IM", "demand_yn_IM_OE", "managed_yn_IM_OE"]
SIM = {"usage_winter": 4200, "usage_summer": 5300, "usage_m_pk": 3000, "effective_yn": "미해당", "dev_type_IM": "A",
       "usage_time_IM": 3.5, "demand_yn_IM_OE": 0, "managed_yn_IM_OE": 0}
TRAIN = {
    "process_ops": OPS,
    "ml": {"out": OUT, "dtype": "Numeric", "inputs": INPUTS, "ratio": 0.7, "cv": "kfold", "folds": 10,
           "imbalance": "없음", "outlier": "포함", "models": ["lr", "knn", "dt"]},
    "dl": {"out": OUT, "outType": "Numerical", "inputs": INPUTS, "net": True, "znorm": True,
           "outCfg": {"activation": "linear", "fcLayers": 1, "fcSize": 64, "dropout": 0},
           "encoders": {c: "sparse" if c in ("effective_yn", "dev_type_IM") else "passthrough" for c in INPUTS},
           "epochs": 15, "batch": 64, "earlyStop": 5, "optimizer": "adam", "lr": 0.001},
    "dl_extra": [{"epochs": 25}],
    "sims": [SIM],
}


def gen():
    # 문제지로 배포한 energy.csv와 한 글자도 다르지 않게 하려고 새로 만들지 않고 보관본을 그대로 읽는다.
    return pd.read_csv(ROOT / "rounds" / "round15" / "data.csv")


def questions(c):
    df, meta, t, proc, ml, dl = c
    fp = FILE.replace(".csv", "_processed.csv")
    dv = dl_variant({"epochs": 25})
    q = [q_task("regression", OUT)]
    opts = ["usage_winter", "usage_summer", "effective_yn", "usage_time"]
    assert [k for k in opts if df[k].nunique() < 3] == ["effective_yn"]
    q.append(q_choice(5, "다음 중 <b>고유한 값(distinct)의 개수가 3개보다 적은</b> 컬럼은?", [C(k) for k in opts], C("effective_yn"), "기초정보분석",
                      explain=f"effective_yn은 해당과 미해당뿐이라 distinct가 2다. usage_time만 해도 {df['usage_time'].nunique()}개다. distinct(%)는 개수가 아니라 비율이다.",
                      steps=st_basic(FILE, "effective_yn", "distinct")))
    y = df[OUT]
    st = {"중앙값(median)": y.median(), "평균(mean)": y.mean(), "제3사분위수(q3)": y.quantile(.75), "최빈값": y.mode()[0]}
    assert len(y.mode()) == 1 and min(st, key=st.get) == "최빈값"
    q.append(q_choice(5, f"{C(OUT)}의 통계값 가운데 <b>가장 작은</b> 것은?", list(st), "최빈값", "기초정보분석",
                      explain=", ".join(f"{k} {v:,.2f}" for k, v in st.items()) + ". 최빈값은 가장 자주 나온 값이다. 그 값이 나온 횟수(빈도)와 헷갈리지 않는다.",
                      steps=st_basic(FILE, OUT, "mean · median · q3 · 최빈값 표의 첫 줄")))
    b1 = pyops.box_stats(df.loc[df["demand_yn"] == "해당", "usage_time"])
    q.append(q_num(5, f"박스차트로 {C('demand_yn')}에 따른 {C('usage_time')}의 분포를 그렸다. <b>해당</b> 그룹에서 이보다 큰 값을 이상치로 보는 <b>위쪽 경계(upper fence)</b>를 소수점 둘째 자리까지 쓰시오.",
                   b1["upperfence"], 2, "데이터 시각화",
                   explain=f"q1 {b1['q1']:.2f}, q3 {b1['q3']:.2f}. upper fence는 q3 + 1.5 × IQR을 넘지 않는 가장 큰 실제 값이다. max는 이상치까지 포함한 값이라 답이 아니다.",
                   steps=st_box(FILE, "usage_time", "demand_yn", item="upper fence")))
    b2 = pyops.box_stats(df.loc[df["effective_yn"] == "해당", OUT])
    q.append(q_num(5, f"박스차트로 {C('effective_yn')}에 따른 {C(OUT)}의 분포를 그렸다. <b>해당</b> 그룹의 <b>제1사분위수(q1)</b>를 천(k) 단위로 반올림하여 정수로 쓰시오. (예: 34.2k이면 34)",
                   b2["q1"] / 1000, 0, "데이터 시각화",
                   explain=f"q1은 {b2['q1'] / 1000:.4f}k다. 해당은 20,000개 가운데 {int((df['effective_yn'] == '해당').sum())}개뿐이라 데이터 범위를 1000으로 두면 상자가 나오지 않는다.",
                   steps=st_box(FILE, OUT, "effective_yn", item="q1")))
    ms = {k: int(v) for k, v in df.isna().sum().items() if v}
    q.append(q_num(5, "전체 컬럼 가운데 <b>결측치가 있는 컬럼</b>은 모두 몇 개인가?", len(ms), 0, "기초정보분석",
                   explain=", ".join(f"{k} {v}개" for k, v in ms.items()) + f". 빈칸의 개수({sum(ms.values())})가 아니라 컬럼의 개수를 묻는다.",
                   steps=[f"데이터 분석 › <b>기초정보분석</b> → 작업 데이터 {C(FILE)}", "데이터 범위를 <b>전체 행 수</b>로 맞춘다 (기본 1000행 주의)",
                          "컬럼 모두 선택 → [분석하기]", "컬럼마다 <b>missing</b>이 0보다 큰지 센다"]))
    d1 = df.drop(columns=["factory_id"])
    nn = sum(pyops.is_numeric(d1[k]) for k in d1)
    no = d1.shape[1] - nn
    f = lambda a, b: f"Numeric {a}개, Object {b}개"  # noqa: E731
    q.append(q_choice(5, "행을 구분하는 번호일 뿐인 컬럼을 <b>삭제</b>하고 [가공데이터 저장]했다. 남은 컬럼의 유형별 개수로 알맞은 것은?",
                      [f(nn, no), f(nn, no + 1), f(nn - 1, no + 1), f(nn + 1, no + 1)], f(nn, no), "데이터 가공",
                      explain=f"factory_id는 모든 행의 값이 다르다(distinct(%) 100). Object 하나가 빠져 {f(nn, no)}가 된다.",
                      steps=st_proc(FILE, OPS[:1])))
    a, b = int((df["dev_type"] == "B").sum()), int((proc["dev_type_IM"] == "B").sum())
    q.append(q_num(5, f"이어서 범주형 컬럼의 결측값을 모두 <b>최빈값</b>으로 대체했다. 새로 생긴 {C('dev_type_IM')}에서 <b>최빈값의 빈도(count)</b>를 쓰시오.", b, 0, "데이터 가공",
                   bullets=[op_line(o) for o in OPS[1:4]], explain=f"원래 B {a:,}건에 빈칸 {b - a:,}개가 채워져 {b:,}건이 된다. 원본 컬럼의 {a:,}을 쓰면 오답이다.",
                   steps=st_proc(FILE, OPS[1:4])[:-1] + [f"{C('dev_type_IM')}을 선택해 최빈값 표의 빈도 확인"]))
    s1 = proc["usage_time_IM"]
    q.append(q_num(5, f"이어서 수치형 컬럼의 결측값을 모두 <b>중앙값(median)</b>으로 대체했다. {C('usage_time_IM')}의 <b>표준편차(sd)</b>를 소수점 둘째 자리까지 쓰시오.", s1.std(), 2, "데이터 가공",
                   bullets=[op_line(OPS[4])], explain=f"빈칸 {ms['usage_time']}개에 중앙값 {df['usage_time'].median():.2f}이 들어간다. strategy의 기본값은 most_frequent이므로 median으로 바꿔야 한다.",
                   steps=st_proc(FILE, OPS[4:5])[:-1] + [f"{C('usage_time_IM')}을 선택해 sd 확인"]))
    s2 = proc["demand_yn_IM_OE"]
    q.append(q_num(5, f"이어서 아래 두 컬럼을 <b>ordinal_encoder</b>로 변환하고 [가공데이터 저장]했다. {C('demand_yn_IM_OE')}의 <b>표준편차(sd)</b>를 소수점 둘째 자리까지 쓰시오.", s2.std(), 2, "데이터 가공",
                   bullets=[op_line(o) for o in OPS[5:]], explain=f"미해당 0, 해당 1로 바뀐다. sd {s2.std():.2f}. 바로 옆의 mean({s2.mean():.2f})과 헷갈리지 않는다.",
                   steps=st_proc(FILE, OPS[5:])))
    rows = [r for r in ml["rows"] if r["index"] in t["ml"]["models"]]
    w = best(rows, "MSE", lower=True)
    q.append(q_choice(10, f"가공 데이터({C(fp)})로 아래 세 모델을 학습했다. <b>MSE 기준으로 성능이 가장 좋은</b> 모델은?", [r["model"] for r in rows], w["model"], "머신러닝", bullets=ml_bullets(t, fp),
                      explain="MSE: " + ", ".join(f"{r['model']} {r['metrics']['MSE']:,.0f}" for r in rows) + ". 오차를 제곱해 평균 낸 값이라 작을수록 좋다.", steps=st_ml(fp, OUT, "MSE")))
    m1, m2 = dl["metrics"]["loss"], dv["metrics"]["loss"]
    note = " 실제 AIDU에서는 실행할 때마다 값이 조금 달라진다."
    q.append(q_num(10, f"가공 데이터({C(fp)})로 아래 조건의 딥러닝 모델을 학습하고 저장했다. <b>MSE(mean_squared_error)</b>를 소수점 넷째 자리까지 쓰시오.", m1, 4, "딥러닝", bullets=dl_bullets(t, fp),
                   explain=f"evaluation의 mean_squared_error = {m1:.4f}. 크기를 맞춘(표준화한) 값으로 계산해서 머신러닝의 MSE보다 훨씬 작게 보인다." + note,
                   steps=st_dl(fp, OUT, ["범주형 Input 컬럼의 인코더를 <b>sparse</b>로 변경", "Output 컬럼을 눌러 활성함수·FC 레이어·드롭아웃 설정", "Epochs 15, Batch Size 64"])))
    im = dl["importance"][OUT]
    assert im[0][0] == "usage_time_IM" and im[0][1] > im[1][1] * 1.2, im
    q.append(q_choice(10, f"앞 문항에서 저장한 모델의 변수 영향도를 확인했다. {C(OUT)} 예측에 <b>가장 크게 영향을 주는</b> 컬럼은?", [C(k) for k in ("usage_winter", "usage_m_pk", OUT, "usage_time_IM")], C("usage_time_IM"), "AI 모델 활용",
                      explain="상위 3개: " + ", ".join(f"{k} {v:.4f}" for k, v in im[:3]) + f". {OUT}는 예측할 대상이라 영향을 주는 변수가 될 수 없다.", steps=st_use("변수 영향도 확인", "[분석하기] → 1위 확인")))
    p = dl["sims"][0]["pred"]
    q.append(q_num(10, f"같은 모델에 아래 조건을 넣어 시뮬레이션했다. 예측된 {C(OUT)}을 반올림하여 <b>정수</b>로 쓰시오.", p, 0, "AI 모델 활용",
                   bullets=[", ".join(f"{C(k)} {v}" for k, v in SIM.items())], explain=f"예측값 {p:.4f} → {p:.0f}.",
                   steps=st_use("시뮬레이션", "조건값을 이름을 보며 입력 → [시뮬레이션]")))
    q.append(q_num(10, "딥러닝 설정에서 <b>전체 데이터를 몇 번 반복해 학습할지 정하는 Parameter</b>만 <b>25</b>로 바꿔 다시 학습했다. <b>MSE</b>를 소수점 넷째 자리까지 쓰시오.", m2, 4, "딥러닝",
                   explain=f"Epochs를 15 → 25로 바꾼다. MSE가 {m1:.4f}에서 {m2:.4f}로 조금 줄어든다. {dv['epochs_run']}번째에서 멈춘 것은 Early Stop 때문이다." + note,
                   steps=st_dl(fp, OUT, ["<b>Epochs</b>만 25로 변경 (Batch Size와 헷갈리지 않기)"])))
    return q
