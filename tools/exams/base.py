"""모의고사 회차 정의에 쓰는 공통 도구: 데이터 생성 보조, 문항 보조, 학습 결과 조회."""
import json
from decimal import Decimal, ROUND_HALF_UP
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pyops  # noqa: E402,F401

ROOT = pathlib.Path(__file__).resolve().parents[2]
N = 4000
C = lambda s: f"<code>{s}</code>"  # noqa: E731


def inject_missing(rng, df, cols_ratio):
    for col, ratio in cols_ratio.items():
        idx = rng.choice(len(df), size=int(round(len(df) * ratio)), replace=False)
        df.loc[idx, col] = np.nan
    return df


def choice(options, correct):
    """options: 보기 리스트, correct: 정답 보기 문자열 → (choices, 1-based answer)."""
    return options, options.index(correct) + 1


def best(rows, metric, lower=False):
    return sorted(rows, key=lambda r: r["metrics"][metric] * (1 if lower else -1))[0]


def ml_bullets(t, fname):
    m = t["ml"]
    return [f"작업 데이터: {C(fname)}",
            f"Output 컬럼: {C(m['out'])} · 데이터 유형 <b>{m['dtype']}</b>",
            "Input 컬럼: " + ", ".join(C(c) for c in m["inputs"]) + " (나머지 컬럼은 제외 컬럼으로 이동)",
            f"학습 데이터 비율 <b>{m['ratio']}</b> · 교차 검증 유형 <b>{m['cv']}</b> · 교차 검증 fold 수 <b>{m['folds']}</b>",
            f"타겟 데이터 불균형 처리 <b>{m['imbalance']}</b> · 이상치 제외 여부 <b>{m['outlier']}</b>"
            + (f" · 이상치 제외 범위 <b>{m.get('outlierPct', 0.01):g}</b>" if m["outlier"] == "제외" else ""),
            "ML 모델 선택: " + ", ".join(f"<b>{ML_NAMES[m['dtype']][k]}</b>" for k in m.get("models", ML_ORDER))
            + " (이 모델들만 선택) · 그 외 기본값"]


ML_ORDER = ["lr", "knn", "dt", "rf", "lightgbm"]
ML_NAMES = {"Categorical": {"lr": "Logistic Regression", "knn": "K Nearest Neighbor", "dt": "Decision Tree",
                            "rf": "Random Forest", "lightgbm": "Light Gradient Boosting Machine"},
            "Numeric": {"lr": "Linear Regression", "knn": "K Neighbors Regressor", "dt": "Decision Tree Regressor",
                        "rf": "Random Forest Regressor", "lightgbm": "Light Gradient Boosting Machine"}}


def dl_bullets(t, fname):
    d = t["dl"]
    o = d["outCfg"]
    enc = ", ".join(f"{C(k)}={v}" for k, v in d["encoders"].items() if v != "passthrough")
    return [f"작업 데이터: {C(fname)}",
            f"Output 컬럼: {C(d['out'])} · 데이터 유형 <b>{d['outType']}</b> · 활성함수 <b>{o['activation']}</b> · FC 레이어 수 <b>{o['fcLayers']}</b> · FC 레이어 크기 <b>{o['fcSize']}</b> · 드롭아웃 <b>{o['dropout']}</b>",
            "Input 컬럼: " + ", ".join(C(c) for c in d["inputs"]) + " (나머지 컬럼은 제외 컬럼으로 이동)",
            f"인코더 선택: {enc} (그 외 Input 컬럼은 기본값)",
            f"Epochs <b>{d['epochs']}</b> · Batch Size <b>{d['batch']}</b> · Early Stop <b>{d['earlyStop']}</b> · Optimizer <b>{d['optimizer']}</b> · Learning Rate <b>{d['lr']}</b> · 교차 검증 fold 수 <b>1</b>"]


def op_line(o):
    c = C(o["col"])
    t = o["type"]
    if t == "impute":
        extra = f" · fill_value <b>{o['fill']}</b>" if o.get("strategy") == "constant" else ""
        return f"{c} → 결측값 대체(basic_imputer) · strategy <b>{o['strategy']}</b>{extra} → [보기] → [적용]"
    if t == "scale":
        return f"{c} → Scale 조정(basic_scaler) · strategy <b>{'Min-Max Scaler' if o['method'] == 'minmax' else 'Standard Scaler'}</b> → [보기] → [적용]"
    if t == "quantile":
        return f"{c} → 데이터 변환 <b>quantile_transformer</b> · n_quantiles <b>{o.get('n_quantiles', 10)}</b> → [보기] → [적용]"
    if t == "numeric":
        return f"{c} → 데이터 변환 <b>numeric_transformer</b> · strategy <b>Square Root</b> → [보기] → [적용]"
    if t == "kbins":
        return f"{c} → 데이터 변환 <b>kbins_discretizer</b> · strategy <b>{o['strategy']}</b> · n_bins <b>{o['n_bins']}</b> → [보기] → [적용]"
    if t == "encode":
        return f"{c} → 데이터 변환 <b>{'ordinal_encoder' if o['method'] == 'ordinal' else 'onehot_encoder'}</b> → [보기] → [적용]"
    if t == "filter":
        if o["method"] == "missing":
            return f"{c} → 데이터 필터링 <b>missing_filter</b> → [보기] → [적용]"
        if o["method"] == "percentile":
            return (f"{c} → 데이터 필터링 <b>percentile_filter</b> · lower_limit <b>{o.get('lower', 0.01):g}</b>"
                    f" · upper_limit <b>{o.get('upper', 0.99):g}</b> → [보기] → [적용]")
        return f"{c} → 데이터 필터링 <b>iqr_filter</b> · multiplier <b>{o.get('mult', 1.5):g}</b> → [보기] → [적용]"
    if t == "drop":
        return f"{c} 컬럼 삭제"
    raise ValueError(t)


def process_bullets(ops, fname):
    return [op_line(o) for o in ops] + [f"가공 후 <b>[가공데이터 저장]</b>까지 수행한다. (원본 파일 {C(fname)})"]


def load_ctx(n):
    """회차 n의 (df, meta, train, proc, ml결과, dl결과) — answer_key 단계에서 사용."""
    from precompute import ml_key, dl_key
    d = ROOT / "rounds" / f"round{n}"
    df = pd.read_csv(d / "data.csv")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    train = json.loads((d / "train.json").read_text(encoding="utf-8"))
    ml = json.loads((d / "ml.json").read_text(encoding="utf-8"))
    dl = json.loads((d / "dl.json").read_text(encoding="utf-8"))
    proc = pyops.apply_ops(df, train["process_ops"])
    res = []
    for kind, keyf, store in (("ml", ml_key, ml), ("dl", dl_key, dl)):
        cfg = train.get(kind)
        if not cfg:
            res.append(None)
            continue
        cfg = dict(cfg, sig=pyops.relevant_sig(train["process_ops"], cfg["inputs"] + [cfg["out"]]))
        res.append(store[keyf(cfg)])
    return df, meta, train, proc, res[0], res[1]


# ---------------- 교재형 회차용 문항 빌더 ----------------
CUR = {"n": None}
_orig_load_ctx = load_ctx


def load_ctx(n):  # noqa: F811  (회차 번호를 기억해 dl_variant에서 사용)
    CUR["n"] = n
    return _orig_load_ctx(n)


def dl_variant(changes):
    """train.json의 dl 기본 설정에서 changes만 바꾼 학습 결과(dl_extra로 사전계산돼 있어야 함)."""
    import copy
    from precompute import dl_key
    d = ROOT / "rounds" / f"round{CUR['n']}"
    train = json.loads((d / "train.json").read_text(encoding="utf-8"))
    dl = json.loads((d / "dl.json").read_text(encoding="utf-8"))
    c = copy.deepcopy(train["dl"])
    for k, v in changes.items():
        if k == "outCfg":
            c["outCfg"].update(v)
        else:
            c[k] = v
    c["sig"] = pyops.relevant_sig(train["process_ops"], c["inputs"] + [c["out"]])
    return dl[dl_key(c)]


def per_class(dl):
    import re
    m = re.search(r"per_class_stats: (\{.*?\n\})", dl["text"], re.S)
    return json.loads(m.group(1))


def tol_of(digits):
    return round(0.5 * 10 ** -digits + 10 ** -(digits + 3), digits + 3)


def Q(points, kind, text, answer, area, explain="", steps=None, **kw):
    q = dict(points=points, type=kind, text=text, answer=answer, area=area, explain=explain, **kw)
    if steps:
        q["steps"] = steps
    return q


def round_half_up(value, digits):
    """문항 지시대로 '반올림'(사사오입). round()는 324.575 → 324.57(이진 부동소수 오차)이 되므로 쓰지 않는다."""
    d = Decimal(f"{float(value):.10f}").quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return int(d) if digits == 0 else float(d)


def q_num(points, text, value, digits, area, explain="", steps=None, **kw):
    v = round_half_up(value, digits) if digits is not None else value
    return Q(points, "number", text, v, area, explain, steps, tol=0 if digits == 0 else tol_of(digits), **kw)


def q_choice(points, text, options, correct, area, explain="", steps=None, keep_order=False, **kw):
    ch, a = choice(list(options), correct)
    return Q(points, "choice", text, a, area, explain, steps, choices=ch, keep_order=keep_order, **kw)


def q_text(points, text, value, area, explain="", steps=None, accept=None, **kw):
    q = Q(points, "text", text, str(value), area, explain, steps, **kw)
    if accept:
        q["accept"] = accept
    return q


def q_task(task, out):
    right = "분류" if task == "classification" else "회귀"
    return q_choice(5, f"<b>문제 상황</b>에 나온 <b>과제</b>({C(out)} 예측)를 해결하려면 어떤 유형의 머신러닝을 써야 하는가? (타깃 값의 형태는 문제 상황의 컬럼 설명에서 확인)",
                    ["회귀", "분류", "군집", "시계열 예측"], right, "문제 이해",
                    explain=("타깃이 정해진 범주(예/아니오 등) 중 하나이면 분류, 연속된 숫자이면 회귀다. "
                             "군집은 정답 레이블이 없을 때 쓰는 비지도 학습이다."),
                    keep_order=True)


def fmt(x):
    x = float(x)
    return f"{x:.0f}" if abs(x - round(x)) < 1e-9 else f"{x:g}"


def bin_label(start, w, i):
    a, b = start + i * w, start + (i + 1) * w
    return f"{fmt(round(a, 10))} 이상 {fmt(round(b, 10))} 미만"


def hist_q(points, s, text, area, groups=None, key=None, rank=1, explain="", steps=None, ask="bin"):
    """분포차트 최빈 구간(rank번째) 문항. ask='bin' → 구간 4지선다, 'count' → 그 막대의 건수(숫자)."""
    hb = pyops.histogram(s, groups)
    c = hb["by"][str(key)] if key is not None else hb["counts"]
    order = sorted(range(hb["n"]), key=lambda i: (-c[i], i))
    i = order[rank - 1]
    assert rank == 1 and c[order[0]] > c[order[1]] or rank == 2 and c[order[0]] > c[order[1]] > c[order[2]], ("구간 동률", text)
    if ask == "count":
        return q_num(points, text, int(c[i]), 0, area, explain or f"구간 폭 {fmt(hb['width'])} — {bin_label(hb['start'], hb['width'], i)} 막대 높이 = {int(c[i])}.", steps)
    lo = max(0, min(i - 1, hb["n"] - 4))
    opts = [bin_label(hb["start"], hb["width"], j) for j in range(lo, lo + 4)]
    return q_choice(points, text, opts, bin_label(hb["start"], hb["width"], i), area,
                    explain or f"분포차트 구간 폭은 {fmt(hb['width'])}. {'두 번째로 높은 막대' if rank == 2 else '가장 높은 막대(1위)'}는 {bin_label(hb['start'], hb['width'], i)} ({int(c[i])}건).",
                    steps, keep_order=True)


def top_ratio(s):
    return pyops.top5(s)[0]


def ml_name_opts(rows, picks):
    names = {r["index"]: r["model"] for r in rows}
    return [names[k] for k in picks]


# 풀이 순서 템플릿
def st_basic(fname, col, item):
    return [f"데이터 분석 › <b>기초정보분석</b> → 작업 데이터 {C(fname)}", "데이터 범위를 <b>전체 행 수</b>로 맞춘다 (기본 1000행 주의)",
            f"컬럼 {C(col)} 선택 → [분석하기]", f"결과 카드에서 <b>{item}</b> 확인"]


def st_box(fname, y, x=None, hue=None, item="median"):
    s = [f"데이터 분석 › <b>시각화 분석</b> → 작업 데이터 {C(fname)}", "시각화 유형 <b>박스차트</b>, 데이터 범위 = 전체 행 수",
         f"Y 컬럼 {C(y)}" + (f", X 컬럼 {C(x)}" if x else "") + (f", Hue 컬럼 {C(hue)}" if hue else "") + " → [분석하기]",
         f"해당 상자에 마우스를 올려 <b>{item}</b> 값 확인"]
    return s


def st_dist(fname, col, hue=None, rng="전체 행 수", legend_tip=True):
    # legend_tip: 한 그룹만 보면 되는 문항용 안내. 그룹끼리 비교·비율을 묻는 문항은 False (다른 그룹을 끄면 오답으로 이끈다)
    tip = " (범례에서 다른 그룹을 끄면 보기 쉽다)" if hue and legend_tip else ""
    return [f"데이터 분석 › <b>시각화 분석</b> → 작업 데이터 {C(fname)}", f"시각화 유형 <b>분포차트</b>, 데이터 범위 = {rng}",
            f"X 컬럼 {C(col)}" + (f", Hue 컬럼 {C(hue)}" if hue else "") + tip + " → [분석하기]",
            "막대에 마우스를 올려 구간과 count 확인"]


def st_heat(fname):
    return [f"데이터 분석 › <b>시각화 분석</b> → 작업 데이터 {C(fname)}", "시각화 유형 <b>히트맵</b>, 데이터 범위 = 전체 행 수, 컬럼 전체 선택 → [분석하기]",
            "타깃 행(또는 열)의 숫자를 비교 — 부호(+/−)까지 확인"]


def st_proc(fname, ops):
    return [f"데이터 분석 › <b>데이터 가공</b> → 작업 데이터 {C(fname)}"] + [op_line(o) for o in ops] + \
        [f"<b>[가공데이터 저장]</b> → {C(fname.replace('.csv', '_processed.csv'))} 생성"]


def st_ml(fname, out, metric):
    return [f"AI 모델 학습 › <b>머신러닝</b> → 작업 데이터 {C(fname)}", f"Output 컬럼 {C(out)}, 결측 원본 컬럼은 제외(→ _IM 사용)",
            "데이터 유형·교차 검증 설정 확인", "ML 모델 선택에서 <b>문제에 나온 모델만</b> 선택 → [학습 시작]", f"결과 표 정렬 기준을 <b>{metric}</b>로 바꿔 1위 확인"]


def st_dl(fname, out, extra):
    return [f"AI 모델 학습 › <b>딥러닝</b> → 작업 데이터 {C(fname)}", f"Output 컬럼 {C(out)}, 결측 원본 컬럼 제외", *extra, "[학습 시작] → 로그에서 지표 확인 → <b>[모델 저장]</b>"]


def st_use(mode, *more):
    return ["AI 모델 활용 → 저장한 딥러닝 모델 선택", f"활용 선택 <b>{mode}</b>", *more]
