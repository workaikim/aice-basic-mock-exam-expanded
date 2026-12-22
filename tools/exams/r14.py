"""실전형 C-2 — 원전 부품 품질검사 결과 (분류). 문항이 묻는 내용과 조건은 실전 유형을 따르고 문장과 데이터는 자체 제작."""
import numpy as np
import pandas as pd

from .base import (C, process_bullets, ml_bullets, dl_bullets, pyops, best, per_class, dl_variant,  # noqa: F401
                   q_num, q_choice, q_text, q_task, st_basic, st_box, st_dist, st_proc, st_ml, st_dl, st_use, op_line)

INFO = {"label": "실전 C · 2회", "group": "실전형 C", "source": "실전 유형(분류)의 흐름을 따라 자체 제작 · 데이터는 가상"}
FILE = "nuclear_parts.csv"
OUT = "inspect_result"
META = {
    "title": "원전 부품 품질검사 결과 예측 (분류)", "task": "classification", "target": OUT, "file": FILE, "knn": True,
    "scenario": "원자력발전소에 들어갈 부품을 만들어 해외로 수출하는 A회사의 품질관리팀은 최종 검사에서 재검사를 받는 부품이 늘어 고민이다. 제작 기록을 분석해 재검사가 예상되는 부품을 미리 찾아 먼저 점검하려 한다. 데이터 1행은 부품 1개의 제작 기록이고, 빈칸은 입력이 누락된 것이다. 연습용으로 만든 가상 데이터이며, 재검사 비율은 연습을 위해 높게 정한 것으로 실제 원전 부품의 수치가 아니다.",
    "mission": "부품 제작 기록으로 최종 품질검사 결과(inspect_result: 재검사/합격)를 예측하는 AI 모델을 만든다.",
    "columns": [
        ["part_id", "부품번호"], ["size_accuracy", "치수 정확도(0~1, 최종 검사 전에 공장에서 미리 잰 점수)"], ["supply_exp", "만든 업체의 납품 경험(경험 있음/경험 없음)"],
        ["surface_grade", "표면 거칠기 등급(1) 매우 거침 ~ 5) 매우 매끈함)"], ["part_type", "부품 종류(밸브/펌프/볼트/베어링/센서)"], ["design_change", "설계 변경 횟수(회)"],
        ["part_size", "부품 크기(1) 소형 / 2) 중형 / 3) 대형 / 4) 초대형)"], ["make_type", "제작 방식(자동/수동)"], ["make_time", "제작 시간(분)"], ["inspect_result", "검사 결과(재검사/합격) — 타깃"],
    ],
}
IMP = lambda c, s: {"type": "impute", "col": c, "strategy": s}  # noqa: E731
OE = lambda c: {"type": "encode", "col": c, "method": "ordinal"}  # noqa: E731
OPS = [IMP("part_size", "most_frequent"), IMP("part_type", "most_frequent"), IMP("size_accuracy", "median"), IMP("make_time", "median"),
       {"type": "scale", "col": "design_change", "method": "standard"}, OE("part_size_IM"), OE("make_type"), OE("surface_grade"), OE("supply_exp"),
       {"type": "encode", "col": "part_type_IM", "method": "onehot"}]
TYPES = ["밸브", "베어링", "볼트", "센서", "펌프"]
INPUTS = ["size_accuracy_IM", "make_time_IM", "design_change_SS", "part_size_IM_OE", "make_type_OE", "surface_grade_OE", "supply_exp_OE"] + [f"part_type_IM_{x}" for x in TYPES]
COMMON = {"design_change_SS": 0, "make_time_IM": 60, "make_type_OE": 1, "part_size_IM_OE": 1, **{f"part_type_IM_{x}": int(x == "밸브") for x in TYPES},
          "supply_exp_OE": 0, "surface_grade_OE": 2}
TRAIN = {
    "process_ops": OPS,
    "ml": {"out": OUT, "dtype": "Categorical", "inputs": INPUTS, "ratio": 0.7, "cv": "stratifiedkfold", "folds": 10,
           "imbalance": "없음", "outlier": "포함", "models": ["knn", "dt", "lightgbm"]},
    "knn": [3, 20],
    "dl": {"out": OUT, "outType": "Category", "inputs": INPUTS, "net": True,
           "outCfg": {"activation": "softmax", "fcLayers": 2, "fcSize": 128, "dropout": 0.3},
           "encoders": {c: "passthrough" for c in INPUTS}, "epochs": 15, "batch": 64, "earlyStop": 5, "optimizer": "adam", "lr": 0.001},
    "sims": [{"size_accuracy_IM": 0.62, **COMMON}, {"size_accuracy_IM": 0.95, **COMMON}],
}


def miss(r, df, m):
    for c, p in m.items():
        df.loc[r.choice(len(df), int(len(df) * p), replace=False), c] = np.nan
    return df


def gen(n=18000):
    r=np.random.default_rng(802);c=lambda v,p:r.choice(v,n,p=p)
    a=np.clip(np.where(r.random(n)<.27,r.normal(.66,.045,n),r.normal(.90,.045,n)),.45,.99).round(3)
    lt=c(['자동','수동'],[.58,.42]);lot=c(['1) 소형','2) 중형','3) 대형','4) 초대형'],[.15,.22,.29,.34])
    ins=c(['경험 있음','경험 없음'],[.64,.36]);cn=c(['밸브','펌프','볼트','베어링','센서'],[.62,.13,.1,.08,.07])
    g=c(['1) 매우 거침','2) 거침','3) 보통','4) 매끈함','5) 매우 매끈함'],[.041,.17,.49,.26,.039]);dc=np.clip(r.exponential(1.7,n),0,6).astype(int)
    mt=np.clip(18+r.gamma(1.35,42,n),18,420).round().astype(int)
    z=-1.95+14*(.84-a)+.8*(ins=='경험 없음')+.22*dc+.3*(lt=='수동')+.25*(cn=='펌프')
    y=np.where(r.random(n)<1/(1+np.exp(-z)),'재검사','합격')
    df=pd.DataFrame(dict(part_id=[f'P{i:05d}' for i in range(1,n+1)],size_accuracy=a,supply_exp=ins,surface_grade=g,part_type=cn,design_change=dc,part_size=lot,make_type=lt,make_time=mt,inspect_result=y))
    return miss(r,df,dict(size_accuracy=.03,part_type=.12,part_size=.25,make_time=.04))


def questions(c):
    df, meta, t, proc, ml, dl = c
    fp = FILE.replace(".csv", "_processed.csv")
    import json
    from .base import ROOT
    knn = json.loads((ROOT / "rounds" / "round14" / "knn.json").read_text(encoding="utf-8"))
    q = [q_task("classification", OUT)]
    opts = ["design_change", "surface_grade", "make_time", "make_type"]
    assert [k for k in opts if df[k].isna().any()] == ["make_time"]
    q.append(q_choice(5, "다음 중 <b>결측치가 있는</b> 컬럼은?", [C(k) for k in opts], C("make_time"), "기초정보분석",
                      explain=f"make_time의 missing이 {int(df['make_time'].isna().sum()):,}개이고 나머지는 0개다.", steps=st_basic(FILE, "make_time", "missing")))
    nu = {k: int(df[k].nunique()) for k in ("make_type", "part_size", "supply_exp", "part_type")}
    q.append(q_choice(5, "다음 범주형 컬럼 가운데 <b>고유값의 개수(distinct)</b>가 가장 많은 것은?", [C(k) for k in nu], C(max(nu, key=nu.get)), "기초정보분석",
                      explain="distinct: " + ", ".join(f"{k} {v}개" for k, v in nu.items()) + ". 빈칸(missing)은 고유값으로 세지 않는다.", steps=st_basic(FILE, "part_type", "distinct")))
    g = df[df["part_size"] == "4) 초대형"]["make_type"].value_counts()
    q.append(q_num(5, f"분포차트로 제작 방식({C('make_type')})에 따른 부품 크기({C('part_size')})의 분포를 그렸다. 제작 방식이 <b>자동</b>이면서 크기가 <b>4) 초대형</b>인 부품은 몇 개인가?", int(g["자동"]), 0, "데이터 시각화",
                   explain=f"4) 초대형 막대는 자동 {g['자동']:,}개와 수동 {g['수동']:,}개로 나뉜다. 막대 전체 높이 {g.sum():,}을 쓰면 오답이다.", steps=st_dist(FILE, "part_size", "make_type")))
    v = df["surface_grade"].value_counts()
    q.append(q_num(5, f"분포차트로 {C('surface_grade')}의 분포를 확인했다. <b>5) 매우 매끈함</b>인 부품은 몇 개인가?", int(v["5) 매우 매끈함"]), 0, "데이터 시각화",
                   explain=f"매우 매끈함 {v['5) 매우 매끈함']}개, 매우 거침 {v['1) 매우 거침']}개로 두 막대의 높이가 비슷하다. 표시된 숫자를 읽는다.", steps=st_dist(FILE, "surface_grade")))
    q.append(q_choice(5, "행을 서로 구분하기 위한 번호일 뿐이라 <b>모델 학습에서 빼야 하는</b> 컬럼은?", [C(k) for k in ("design_change", "make_time", "make_type", "part_id")], C("part_id"), "기초정보분석",
                      explain=f"part_id는 {df['part_id'].nunique():,}행의 값이 모두 다르다. 부품을 구분할 뿐 검사 결과를 설명하지 못한다.", steps=st_basic(FILE, "part_id", "distinct(%)")))
    a, b = int((df["part_type"] == "밸브").sum()), int((proc["part_type_IM"] == "밸브").sum())
    q.append(q_num(5, f"범주형 컬럼의 결측값을 모두 <b>최빈값</b>으로 대체했다. 새로 생긴 {C('part_type_IM')}에서 <b>밸브</b>의 빈도(count)를 쓰시오.", b, 0, "데이터 가공", bullets=[op_line(o) for o in OPS[:2]],
                   explain=f"원래 {a:,}개에 빈칸 {b - a:,}개가 밸브로 채워져 {b:,}개가 된다. 원본 컬럼의 {a:,}을 쓰면 오답이다.", steps=st_proc(FILE, OPS[:2])[:-1] + [f"{C('part_type_IM')}을 선택해 최빈값 표의 빈도 확인"]))
    s0, s1 = df["make_time"], proc["make_time_IM"]
    q.append(q_num(5, f"이어서 수치형 컬럼의 결측값을 모두 <b>중앙값(median)</b>으로 대체했다. {C('make_time_IM')}의 <b>평균(mean)</b>을 반올림하여 소수점 둘째 자리까지 쓰시오.", s1.mean(), 2, "데이터 가공", bullets=[op_line(o) for o in OPS[2:4]],
                   explain=f"빈칸에 중앙값 {s0.median():g}이 들어가 평균이 {s0.mean():.2f}에서 {s1.mean():.2f}로 조금 내려간다. 채우는 값은 중앙값, 답은 평균이다.", steps=st_proc(FILE, OPS[2:4])[:-1] + [f"{C('make_time_IM')}을 선택해 mean 확인"]))
    m = proc["design_change_SS"].median()
    q.append(q_num(5, f"이어서 {C('design_change')}에 <b>Standard Scaler</b>를 적용했다. {C('design_change_SS')}의 <b>중앙값(median)</b>을 반올림하여 소수점 둘째 자리까지 쓰시오.", m, 2, "데이터 가공", bullets=[op_line(OPS[4])],
                   explain=f"(중앙값 {df['design_change'].median():g} − 평균 {df['design_change'].mean():.4f}) ÷ 표준편차 {df['design_change'].std(ddof=0):.4f} = {m:.4f}. 음수 부호를 빠뜨리지 않는다.", steps=st_proc(FILE, OPS[4:5])[:-1] + [f"{C('design_change_SS')}을 선택해 median 확인"]))
    new = [k for k in proc.columns if k.endswith("_OE") or k.startswith("part_type_IM_")]
    q.append(q_choice(5, "이어서 아래처럼 인코딩하고 [가공데이터 저장]했다. <b>이번 인코딩으로 새로 생긴 컬럼</b>은 모두 몇 개인가?", ["6개", "7개", "8개", "9개"], f"{len(new)}개", "데이터 가공", keep_order=True, bullets=[op_line(o) for o in OPS[5:]],
                      explain="ordinal_encoder는 컬럼마다 1개씩 4개, onehot_encoder는 부품 종류 수만큼 5개가 생긴다. 4 + 5 = 9개.", steps=st_proc(FILE, OPS[5:])))
    rows = [r for r in ml["rows"] if r["index"] in t["ml"]["models"]]
    w = best(rows, "AUC")
    q.append(q_choice(10, f"가공 데이터({C(fp)})로 아래 세 모델을 학습했다. <b>AUC가 가장 높은</b> 모델은?", [r["model"] for r in rows], w["model"], "머신러닝", bullets=ml_bullets(t, fp),
                      explain="AUC: " + ", ".join(f"{r['model']} {r['metrics']['AUC']:.4f}" for r in rows) + ". 두 클래스를 구별하는 능력이라 1에 가까울수록 좋다.", steps=st_ml(fp, OUT, "AUC")))
    ac = {k: r["rows"][0]["metrics"]["Accuracy"] for k, r in knn.items()}
    assert ac["20"] > ac["3"] + 0.02, ac
    q.append(q_num(10, "앞 문항과 같은 설정에서 <b>K Nearest Neighbor</b> 하나만 선택하고, <b>참조할 이웃의 개수를 뜻하는 Parameter</b>를 <b>3</b>과 <b>20</b>으로 바꿔 각각 학습했다. 두 결과 중 <b>더 높은 Accuracy 평균(Mean)</b>을 소수점 셋째 자리까지 쓰시오.", max(ac.values()), 3, "머신러닝",
                   explain=f"n_neighbors 3일 때 {ac['3']:.4f}, 20일 때 {ac['20']:.4f}. Fold별 값이 아니라 Mean 줄을 읽는다.", steps=["ML 모델 선택에서 K Nearest Neighbor만 선택", "<b>n_neighbors</b>를 3으로 두고 [학습 시작] → Mean 줄의 Accuracy 기록", "n_neighbors를 20으로 바꿔 다시 학습하고 비교"]))
    pc = per_class(dl)
    r1, r0 = pc["합격"]["recall"], pc["재검사"]["recall"]
    q.append(q_num(10, f"가공 데이터({C(fp)})로 아래 조건의 딥러닝 모델을 학습하고 저장했다. <b>합격</b> 클래스의 <b>Recall</b>을 소수점 셋째 자리까지 쓰시오.", r1, 3, "딥러닝", bullets=dl_bullets(t, fp),
                   explain=f"per_class_stats의 합격 recall = {r1:.4f}. 재검사의 recall은 {r0:.4f}로 낮다. 합격은 잘 맞히지만 정작 찾아야 할 재검사 부품은 많이 놓친다는 뜻이다. 실제 AIDU에서는 실행할 때마다 값이 조금 달라진다.",
                   steps=st_dl(fp, OUT, ["Output 컬럼을 눌러 Category·softmax·FC 레이어 설정", "Epochs 15, Batch Size 64"])))
    p = [x["pred"] for x in dl["sims"]]
    assert p == ["재검사", "합격"], p
    q.append(q_choice(10, "앞 문항에서 저장한 모델로 부품 A와 B를 시뮬레이션했다. 다른 조건은 같고 치수 정확도만 다르다. 예측 결과가 바르게 짝지어진 것은?", ["A 재검사, B 재검사", "A 재검사, B 합격", "A 합격, B 재검사", "A 합격, B 합격"], "A 재검사, B 합격", "AI 모델 활용", keep_order=True,
                      bullets=["공통 조건: " + ", ".join(f"{C(k)} {v}" for k, v in COMMON.items()), f"부품 A: {C('size_accuracy_IM')} 0.62", f"부품 B: {C('size_accuracy_IM')} 0.95"],
                      explain=f"재검사 확률이 A는 {dl['sims'][0]['probs']['재검사'] * 100:.1f}%, B는 {dl['sims'][1]['probs']['재검사'] * 100:.1f}%다.", steps=st_use("시뮬레이션", "부품 A의 값을 입력 → [시뮬레이션]", "size_accuracy_IM만 0.95로 바꿔 한 번 더 실행")))
    im = dl["importance"][f"{OUT}_재검사"]
    assert im[0][0] == "size_accuracy_IM" and im[0][1] > im[1][1] * 1.3
    q.append(q_choice(10, f"같은 모델의 변수 영향도를 확인했다. <b>재검사</b> 예측에 가장 크게 영향을 주는 컬럼은?", [C(k) for k in ("part_type_IM_밸브", "design_change_SS", "supply_exp_OE", "size_accuracy_IM")], C("size_accuracy_IM"), "AI 모델 활용",
                      explain=f"1위 {im[0][0]} {im[0][1]:.4f}, 2위 {im[1][0]} {im[1][1]:.4f}.", steps=st_use("변수 영향도 확인", f"출력 변수 <b>{OUT}_재검사</b> 선택 → [분석하기]")))
    return q
