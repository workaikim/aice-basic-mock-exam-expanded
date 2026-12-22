"""실전형 C-1 — 편의점 신상 간식 품절 시간 (회귀). 문항이 묻는 내용과 조건은 실전 유형을 따르고 문장과 데이터는 자체 제작."""
import numpy as np
import pandas as pd

from .base import (C, process_bullets, ml_bullets, dl_bullets, pyops, best, per_class, dl_variant,  # noqa: F401
                   q_num, q_choice, q_text, q_task, st_basic, st_box, st_dist, st_proc, st_ml, st_dl, st_use, op_line)

INFO = {"label": "실전 C · 1회", "group": "실전형 C", "source": "실전 유형(회귀)의 흐름을 따라 자체 제작 · 데이터는 가상"}
FILE = "snack_soldout.csv"
OUT = "sellout_time"
META = {
    "title": "편의점 신상 간식 품절 시간 예측 (회귀)", "task": "regression", "target": OUT, "file": FILE,
    "scenario": "편의점을 운영하는 C회사는 매주 새로운 간식을 들여온다. 어떤 간식은 하루도 안 되어 동나고, 어떤 간식은 며칠이 지나도 진열대를 지킨다. C회사는 신상 간식이 다 팔릴 때까지 걸리는 시간을 미리 예측해 알맞은 때에 발주하려 한다. 비교가 공평하도록 모든 간식은 30개씩 똑같이 진열했다. 데이터 1행은 한 점포에 신상 간식 한 종류를 진열한 기록이며, 학습용으로 만든 가상 데이터다.",
    "mission": "신상 간식 진열 기록으로 품절될 때까지 걸리는 시간(sellout_time, 시간)을 예측하는 AI 모델을 만든다.",
    "columns": [
        ["stock_id", "진열번호"], ["shelf_height", "진열 높이(cm)"], ["expire_days", "남은 유통기한(일)"],
        ["school_distance", "가장 가까운 학교까지의 거리(m)"], ["calorie", "열량(kcal)"], ["plus_event", "1+1 행사 여부(있음/없음)"],
        ["day_temp", "낮 기온(℃)"], ["review_count", "리뷰 수(개)"], ["spicy_level", "맵기(1) 순한맛 / 2) 보통맛 / 3) 매운맛)"],
        ["entrance", "입구 진열 여부(진열/미진열)"], ["sns_count", "진열 전 일주일 동안 SNS에 언급된 횟수(회)"], ["price", "가격(원)"],
        ["sellout_time", "품절될 때까지 걸린 시간(시간) — 타깃"],
    ],
}
IMP = lambda c, s: {"type": "impute", "col": c, "strategy": s}  # noqa: E731
OE = lambda c: {"type": "encode", "col": c, "method": "ordinal"}  # noqa: E731
OPS = [IMP("plus_event", "most_frequent"), IMP("spicy_level", "most_frequent"), IMP("entrance", "most_frequent"),
       IMP("school_distance", "mean"), IMP("sns_count", "mean"), OE("plus_event_IM"), OE("spicy_level_IM"), OE("entrance_IM")]
INPUTS = ["shelf_height", "expire_days", "calorie", "day_temp", "review_count", "price", "school_distance_IM", "sns_count_IM",
          "plus_event_IM_OE", "spicy_level_IM_OE", "entrance_IM_OE"]
SIM = {"calorie": 420, "day_temp": 21, "entrance_IM_OE": 1, "expire_days": 90, "plus_event_IM_OE": 1, "price": 1900,
       "review_count": 25, "school_distance_IM": 150, "shelf_height": 130, "sns_count_IM": 95, "spicy_level_IM_OE": 2}
TRAIN = {
    "process_ops": OPS,
    "ml": {"out": OUT, "dtype": "Numeric", "inputs": INPUTS, "ratio": 0.7, "cv": "kfold", "folds": 10,
           "imbalance": "없음", "outlier": "포함", "models": ["lr", "dt", "lightgbm"]},
    "dl": {"out": OUT, "outType": "Numerical", "inputs": INPUTS, "net": True,
           "outCfg": {"activation": "linear", "fcLayers": 5, "fcSize": 32, "dropout": 0.2},
           "encoders": {c: "passthrough" for c in INPUTS}, "epochs": 10, "batch": 64, "earlyStop": 5, "optimizer": "adam", "lr": 0.001},
    "dl_extra": [{"outCfg": {"fcLayers": 1}}],
    "sims": [SIM],
}

zz = lambda x: (x - np.mean(x)) / np.std(x)  # noqa: E731


def miss(r, df, m):
    for c, p in m.items():
        df.loc[r.choice(len(df), int(len(df) * p), replace=False), c] = np.nan
    return df


def gen(n=20000):
    r=np.random.default_rng(701);u=r.normal(0,1,n)
    sns=np.clip(18+r.gamma(1.9,21,n),3,None).round().astype(int)            # SNS 언급 수(큰 값 쪽 꼬리)
    price=(np.clip(r.normal(2400,620,n),900,5200)/100).round().astype(int)*100
    dist=np.clip(r.gamma(3.2,120,n),30,1500).round().astype(int)
    sp=r.choice(['1) 순한맛','2) 보통맛','3) 매운맛'],n,p=[.18,.34,.48])
    plus=np.where(r.random(n)<.24,'있음','없음');ent=np.where(r.random(n)<.38,'진열','미진열')
    s=-.95*zz(np.sqrt(sns))+.85*zz(price)+.72*zz(dist)
    f=np.select([sp=='1) 순한맛',sp=='2) 보통맛'],[6.5,2.8],0)
    t=np.clip(12+17*np.exp(.40*s)+f+r.gamma(1.6,2.2,n)-2.2*(plus=='있음')-1.6*(ent=='진열'),6,None).round().astype(int)
    kcal=np.clip(r.normal(385,78,n),110,680).round().astype(int);hgt=np.clip(r.normal(118,26,n),40,185).round().astype(int)
    exp=np.clip(r.normal(118,34,n),20,240).round().astype(int);temp=np.clip(r.normal(17.5,6.8,n),-6,35).round(1)
    rev=np.clip(np.exp(r.normal(2.9,.55,n))*(1+11*(r.random(n)<.006)),1,None).round().astype(int)
    df=pd.DataFrame(dict(stock_id=[f'S{i:05d}' for i in range(1,n+1)],shelf_height=hgt,expire_days=exp,school_distance=dist,calorie=kcal,plus_event=plus,day_temp=temp,review_count=rev,spicy_level=sp,entrance=ent,sns_count=sns,price=price,sellout_time=t))
    return miss(r,df,dict(school_distance=.03,sns_count=.07,plus_event=.03,spicy_level=.05,entrance=.03))


def questions(c):
    df, meta, t, proc, ml, dl = c
    fp = FILE.replace(".csv", "_processed.csv")
    dv = dl_variant({"outCfg": {"fcLayers": 1}})
    q = [q_task("regression", OUT)]
    ty = {k: str(df[k].dtype) for k in ("calorie", "plus_event", "spicy_level", "entrance")}
    q.append(q_choice(5, "다음 중 <b>데이터 유형(data type)</b>이 나머지 셋과 <b>다른</b> 컬럼은?", [C(k) for k in ty], C("calorie"), "기초정보분석",
                      explain="calorie만 정수(int64)이고 나머지는 글자(object)다. 맵기는 1), 2), 3)으로 시작하지만 뒤에 글자가 있어 object다.",
                      steps=["데이터 분석 › <b>기초정보분석</b> → 컬럼 이름 옆의 유형 표시를 비교"]))
    sk = {k: float(df[k].skew()) for k in ("shelf_height", "calorie", "review_count", OUT)}
    assert [k for k, v in sk.items() if v >= 4] == ["review_count"], sk
    q.append(q_choice(5, "다음 수치형 컬럼 가운데 <b>왜도(skewness)가 4.0 이상</b>인 것은?", [C(k) for k in sk], C("review_count"), "기초정보분석",
                      explain="왜도: " + ", ".join(f"{k} {v:.2f}" for k, v in sk.items()) + ". 리뷰 수는 대부분 작고 몇 개만 아주 커서 오른쪽 꼬리가 길다.",
                      steps=st_basic(FILE, "review_count", "skewness")))
    md = df.groupby("spicy_level")[OUT].median()
    q.append(q_num(5, f"박스차트로 맵기({C('spicy_level')})에 따른 {C(OUT)}의 분포를 그렸다. <b>1) 순한맛</b> 상자의 <b>중앙값(median)</b>을 정수로 쓰시오.",
                   md["1) 순한맛"], 0, "데이터 시각화",
                   explain="중앙값: " + ", ".join(f"{k} {v:g}" for k, v in md.items()) + ". 이 가상 데이터에서는 매울수록 빨리 품절된다.",
                   steps=st_box(FILE, OUT, "spicy_level")))
    vc = df["spicy_level"].value_counts()
    q.append(q_choice(5, f"분포차트로 {C('spicy_level')}의 분포를 확인했을 때, <b>건수가 가장 많은</b> 값은?", sorted(vc.index), vc.index[0], "데이터 시각화", keep_order=True,
                      explain=", ".join(f"{k} {v:,}건" for k, v in vc.items()) + ". 막대가 1), 2), 3) 순서로 놓이지 않을 수 있으니 이름을 읽는다.",
                      steps=st_dist(FILE, "spicy_level")))
    q.append(q_choice(5, "행을 서로 구분하기 위한 번호일 뿐이라 <b>모델 학습에서 빼야 하는</b> 컬럼은?", [C(k) for k in ("day_temp", "price", "stock_id", "calorie")], C("stock_id"), "기초정보분석",
                      explain=f"stock_id는 {df['stock_id'].nunique():,}행의 값이 모두 다르다(distinct(%) 100). 품절 시간을 설명하지 못한다.",
                      steps=st_basic(FILE, "stock_id", "distinct(%)")))
    opts = ["sns_count", "day_temp", "calorie", "expire_days"]
    assert [k for k in opts if df[k].isna().any()] == ["sns_count"]
    q.append(q_choice(5, "다음 중 <b>결측치가 있는</b> 컬럼은?", [C(k) for k in opts], C("sns_count"), "기초정보분석",
                      explain=f"sns_count의 missing이 {int(df['sns_count'].isna().sum()):,}개이고 나머지는 0개다. zeros(값이 0인 개수)와 헷갈리지 않는다.",
                      steps=st_basic(FILE, "sns_count", "missing")))
    a, b = int((df["spicy_level"] == "3) 매운맛").sum()), int((proc["spicy_level_IM"] == "3) 매운맛").sum())
    q.append(q_num(5, f"범주형 컬럼의 결측값을 모두 <b>최빈값</b>으로 대체했다. 새로 생긴 {C('spicy_level_IM')}에서 <b>3) 매운맛</b>의 빈도(count)를 쓰시오.", b, 0, "데이터 가공",
                   bullets=[op_line(o) for o in OPS[:3]], explain=f"원래 {a:,}건에 빈칸 {b - a:,}개가 매운맛으로 채워져 {b:,}건이 된다. 원본 컬럼의 {a:,}을 쓰면 오답이다.",
                   steps=st_proc(FILE, OPS[:3])[:-1] + [f"{C('spicy_level_IM')}을 선택해 최빈값 표의 빈도 확인"]))
    s0, s1 = df["sns_count"], proc["sns_count_IM"]
    q.append(q_num(5, f"이어서 수치형 컬럼의 결측값을 모두 <b>평균값(mean)</b>으로 대체했다. {C('sns_count_IM')}의 <b>중앙값(median)</b>을 소수점 둘째 자리까지 쓰시오.", s1.median(), 2, "데이터 가공",
                   bullets=[op_line(o) for o in OPS[3:5]], explain=f"평균 {s0.mean():.2f}이 빈칸에 들어간다. 평균이 중앙값보다 커서 중앙값이 {s0.median():.2f}에서 {s1.median():.2f}으로 올라간다.",
                   steps=st_proc(FILE, OPS[3:5])[:-1] + [f"{C('sns_count_IM')}을 선택해 median 확인"]))
    m = proc["spicy_level_IM_OE"].mean()
    q.append(q_num(5, f"이어서 아래 세 컬럼을 <b>ordinal_encoder</b>로 변환하고 [가공데이터 저장]했다. {C('spicy_level_IM_OE')}의 <b>평균(mean)</b>을 반올림하여 소수점 둘째 자리까지 쓰시오.", m, 2, "데이터 가공",
                   bullets=[op_line(o) for o in OPS[5:]], explain=f"순한맛 0, 보통맛 1, 매운맛 2로 바뀐다. 평균 {m:.5f} → {m:.2f}. 번호는 1이 아니라 0부터 시작한다.",
                   steps=st_proc(FILE, OPS[5:])))
    rows = [r for r in ml["rows"] if r["index"] in t["ml"]["models"]]
    w = best(rows, "MAPE", lower=True)
    q.append(q_choice(10, f"가공 데이터({C(fp)})로 아래 세 모델을 학습했다. <b>MAPE가 가장 낮은</b> 모델은?", [r["model"] for r in rows], w["model"], "머신러닝", bullets=ml_bullets(t, fp),
                      explain="MAPE: " + ", ".join(f"{r['model']} {r['metrics']['MAPE']:.4f}" for r in rows) + ". 오차를 비율로 나타낸 값이라 작을수록 좋다.", steps=st_ml(fp, OUT, "MAPE")))
    r2 = dl["metrics"]["r2"]
    q.append(q_num(10, f"가공 데이터({C(fp)})로 아래 조건의 딥러닝 모델을 학습했다. <b>R2</b>를 소수점 넷째 자리까지 쓰시오.", r2, 4, "딥러닝", bullets=dl_bullets(t, fp),
                   explain=f"evaluation의 r2 = {r2:.4f}. {dl['epochs_run']}번째에서 일찍 멈춘 것은 성능이 5번 연속 좋아지지 않으면 멈추는 Early Stop 때문이다. 실제 AIDU에서는 실행할 때마다 값이 조금 달라진다.",
                   steps=st_dl(fp, OUT, ["Output 컬럼을 눌러 활성함수·FC 레이어·드롭아웃 설정", "Epochs 10, Batch Size 64"])))
    r2b = dv["metrics"]["r2"]
    q.append(q_num(5, "앞 문항의 설정에서 <b>히든 레이어의 개수를 뜻하는 Parameter</b>만 <b>1</b>로 바꿔 다시 학습하고 모델을 저장했다. <b>R2</b>를 소수점 넷째 자리까지 쓰시오.", r2b, 4, "딥러닝",
                   explain=f"FC 레이어 수를 5 → 1로 바꾼다. R2가 {r2:.4f}에서 {r2b:.4f}로 좋아진다. 층이 많다고 늘 좋은 것은 아니다.",
                   steps=st_dl(fp, OUT, ["<b>FC 레이어 수</b>만 1로 변경 (FC 레이어 크기와 헷갈리지 않기)"])))
    im = dv["importance"][OUT]
    top = [k for k, _ in im[:3]]
    assert set(top) == {"price", "sns_count_IM", "school_distance_IM"} and im[2][1] > im[3][1] * 1.3, im
    q.append(q_choice(5, f"앞 문항에서 저장한 모델의 변수 영향도를 확인했다. {C(OUT)} 예측에 영향을 주는 <b>상위 3개에 들지 않는</b> 컬럼은?", [C(k) for k in ("price", "sns_count_IM", "calorie", "school_distance_IM")], C("calorie"), "AI 모델 활용",
                      explain="상위 3개: " + ", ".join(f"{k} {v:.4f}" for k, v in im[:3]) + ". 열량은 거의 영향이 없다.", steps=st_use("변수 영향도 확인", "[분석하기] → 1~3위 확인")))
    p = dv["sims"][0]["pred"]
    q.append(q_num(5, f"같은 모델에 아래 조건을 넣어 시뮬레이션했다. 예측된 {C(OUT)}을 반올림하여 <b>정수</b>로 쓰시오.", p, 0, "AI 모델 활용",
                   bullets=[", ".join(f"{C(k)} {v}" for k, v in SIM.items())], explain=f"예측값 {p:.4f} → {p:.0f}시간. spicy_level_IM_OE의 2는 매운맛이다.",
                   steps=st_use("시뮬레이션", "조건값을 이름을 보며 입력 → [시뮬레이션]")))
    for i, x in enumerate(q):  # 배점 합계 100점
        x["points"] = 10 if i >= 10 else 5
    return q
