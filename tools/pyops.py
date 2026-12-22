"""AIDU 데이터 분석·가공 규칙의 Python 기준 구현 (JS 시뮬레이터 검증·정답 산출용).

규칙
- size = 전체 행 수(결측 포함), distinct = 결측 제외 고유값 수, 비율(%)은 size 기준
- sd: 표본표준편차(ddof=1), skewness: pandas Series.skew()
- 분위수: numpy linear(= R type 7 = plotly 'linear')
- 최빈값 상위 5: 빈도 내림차순, 동률은 값 오름차순
- 박스 fence: Q1-1.5IQR 이상인 최소 데이터, Q3+1.5IQR 이하인 최대 데이터
"""
import math

import numpy as np
import pandas as pd

SUFFIX = {"impute": "_IM", "minmax": "_MS", "standard": "_SS", "quantile": "_QT1", "ordinal": "_OE", "sqrt": "_SQRT", "kbins": "_KD2"}


def is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s)


def _f(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def top5(s: pd.Series):
    size = len(s)
    vc = s.dropna().value_counts()
    items = sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    return [[(v.item() if hasattr(v, "item") else v), int(c), c / size * 100] for v, c in items]


def col_stats(s: pd.Series) -> dict:
    size = len(s)
    nn = s.dropna()
    d = {
        "size": size,
        "distinct": int(nn.nunique()),
        "distinct_pct": nn.nunique() / size * 100 if size else None,
        "missing": int(s.isna().sum()),
        "missing_pct": s.isna().sum() / size * 100 if size else None,
        "top5": top5(s),
    }
    if not is_numeric(s):
        return d
    v = nn.to_numpy(dtype=float)
    q = (lambda p: float(np.quantile(v, p))) if len(v) else (lambda p: None)
    d.update({
        "zeros": int((v == 0).sum()),
        "zeros_pct": (v == 0).sum() / size * 100 if size else None,
        "mean": _f(nn.mean()) if len(v) else None,
        "median": q(0.5),
        "sum": float(v.sum()),
        "sd": _f(nn.std(ddof=1)) if len(v) > 1 else None,
        "skewness": _f(nn.skew()) if len(v) > 2 else None,
        "minimum": float(v.min()) if len(v) else None,
        "maximum": float(v.max()) if len(v) else None,
        "min": float(v.min()) if len(v) else None,
        "p5": q(0.05), "q1": q(0.25), "q3": q(0.75), "p95": q(0.95),
        "max": float(v.max()) if len(v) else None,
    })
    return d


def corr_matrix(df: pd.DataFrame, cols) -> dict:
    c = df[list(cols)].corr(method="pearson")
    return {a: {b: _f(c.loc[a, b]) for b in cols} for a in cols}


def plotly_quantile(v: np.ndarray, p: float) -> float:
    """Plotly.js 박스차트(quartilemethod 'linear') 분위수: 위치 = p*n - 0.5 (Lib.interp). v는 정렬된 배열."""
    n = len(v)
    pos = p * n - 0.5
    if pos < 0:
        return float(v[0])
    if pos > n - 1:
        return float(v[-1])
    lo = int(np.floor(pos))
    frac = pos - lo
    hi = int(np.ceil(pos))
    return float(frac * v[hi] + (1 - frac) * v[lo])


def box_stats(s: pd.Series) -> dict:
    """박스차트에 마우스를 올렸을 때 보이는 값 (Plotly 계산 방식과 동일)."""
    v = np.sort(s.dropna().to_numpy(dtype=float))
    q1, med, q3 = (plotly_quantile(v, p) for p in (0.25, 0.5, 0.75))
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    # 경계에 딱 걸리는 값(예: 수학적으로 fence = 5.222)이 부동소수 오차로 빠지지 않게 허용오차를 둔다 (Plotly 차트와 일치)
    eps = 1e-9 * max(1.0, abs(lo), abs(hi))
    lo, hi = lo - eps, hi + eps
    return {"q1": q1, "median": med, "q3": q3,
            "lowerfence": float(v[v >= lo].min()), "upperfence": float(v[v <= hi].max()),
            "min": float(v.min()), "max": float(v.max())}


def iqr_bounds(s: pd.Series, mult: float = 1.5):
    v = s.dropna().to_numpy(dtype=float)
    q1, q3 = np.quantile(v, 0.25), np.quantile(v, 0.75)
    return float(q1 - mult * (q3 - q1)), float(q3 + mult * (q3 - q1))


def kbins_transform(s: pd.Series, strategy: str = "quantile", n_bins: int = 5) -> pd.Series:
    """sklearn KBinsDiscretizer(encode='ordinal') 재현. 결측이 있으면 오류."""
    if s.isna().any():
        raise ValueError("kbins: missing")
    x = s.to_numpy(dtype=float)
    if strategy == "uniform":
        edges = np.linspace(x.min(), x.max(), n_bins + 1)
    else:
        raw = np.quantile(x, np.arange(n_bins + 1) / n_bins)
        edges = raw[np.ediff1d(raw, to_begin=np.inf) > 1e-8]
    return pd.Series(np.searchsorted(edges[1:-1], x, side="right").astype(float), index=s.index)


def nice_width(rng, target=40):
    if not (rng > 0):
        return 1.0
    raw = rng / target
    k = math.floor(math.log10(raw))
    base = raw / 10 ** k
    step = next(x for x in (1, 2, 2.5, 5, 10) if x >= base)
    return step * 10 ** k


def histogram(s, groups=None):
    """viz/basicinfo 분포차트와 같은 구간(전체 범위 기준) → (start, width, n, counts[, 그룹별 counts])."""
    v = s.dropna().to_numpy(dtype=float)
    lo, hi = v.min(), v.max()
    w = nice_width(hi - lo)
    start = math.floor(lo / w) * w
    n = max(1, math.floor((hi - start) / w) + 1)

    def cnt(x):
        c = np.zeros(n, int)
        for t in x:
            c[min(n - 1, math.floor((t - start) / w + 1e-9))] += 1
        return c
    out = {"start": start, "width": w, "n": n, "counts": cnt(v)}
    if groups is not None:
        out["by"] = {str(k): cnt(s[groups == k].dropna().to_numpy(dtype=float)) for k in sorted(groups.dropna().unique(), key=str)}
    return out


def most_frequent(s: pd.Series):
    return top5(s)[0][0]


def quantile_transform(s: pd.Series, n_quantiles: int) -> pd.Series:
    """sklearn QuantileTransformer(output_distribution='uniform') 재현."""
    x = s.to_numpy(dtype=float)
    v = x[~np.isnan(x)]
    n = min(n_quantiles, len(v))
    refs = np.linspace(0, 1, n)
    qs = np.nanpercentile(v, refs * 100)
    out = 0.5 * (np.interp(x, qs, refs) - np.interp(-x, -qs[::-1], -refs[::-1]))
    out = np.clip(out, 0, 1)
    out[np.isnan(x)] = np.nan
    return pd.Series(out, index=s.index)


def apply_op(df: pd.DataFrame, op: dict) -> pd.DataFrame:
    df = df.copy()
    t, col = op["type"], op["col"]
    s = df[col]
    if t == "impute":
        st = op["strategy"]
        if st == "mean":
            fill = s.mean()
        elif st == "median":
            fill = float(np.quantile(s.dropna().to_numpy(dtype=float), 0.5))
        elif st == "most_frequent":
            fill = most_frequent(s)
        else:
            fill = op.get("fill", 0 if is_numeric(s) else "missing")
        df[col + SUFFIX["impute"]] = s.fillna(fill)
    elif t == "scale":
        m = op["method"]
        if m == "minmax":
            df[col + SUFFIX["minmax"]] = (s - s.min()) / (s.max() - s.min())
        else:
            df[col + SUFFIX["standard"]] = (s - s.mean()) / s.std(ddof=0)
    elif t == "quantile":
        df[col + SUFFIX["quantile"]] = quantile_transform(s, int(op.get("n_quantiles", 10)))
    elif t == "numeric":
        df[col + SUFFIX["sqrt"]] = np.sqrt(s.where(s >= 0))
    elif t == "kbins":
        df[col + SUFFIX["kbins"]] = kbins_transform(s, op.get("strategy", "quantile"), int(op.get("n_bins", 5)))
    elif t == "encode":
        cats = sorted(s.dropna().unique().tolist())
        if op["method"] == "ordinal":
            df[col + SUFFIX["ordinal"]] = s.map({c: float(i) for i, c in enumerate(cats)})
        else:
            for c in cats:
                df[f"{col}_{c}"] = (s == c).astype(float).where(s.notna())
    elif t == "filter":
        if op["method"] == "missing":
            df = df[s.notna()]
        elif op["method"] == "percentile":
            v = s.dropna().to_numpy(dtype=float)
            lo, hi = np.quantile(v, op.get("lower", 0.01)), np.quantile(v, op.get("upper", 0.99))
            df = df[s.isna() | ((s >= lo) & (s <= hi))]
        else:
            lo, hi = iqr_bounds(s, op.get("mult", 1.5))
            df = df[s.isna() | ((s >= lo) & (s <= hi))]
        df = df.reset_index(drop=True)
    elif t == "drop":
        df = df.drop(columns=[col])
    else:
        raise ValueError(t)
    return df


def _op_param(op: dict) -> str:
    if op["type"] == "filter" and op.get("method") == "iqr" and op.get("mult", 1.5) != 1.5:
        return f'iqr@{op["mult"]:g}'
    if op["type"] == "filter" and op.get("method") == "percentile":
        return f'percentile@{op.get("lower", 0.01):g}-{op.get("upper", 0.99):g}'
    if op["type"] == "kbins":
        return f'{op["strategy"]}@{int(op.get("n_bins", 5))}'
    return op.get("strategy") or op.get("method") or str(op.get("n_quantiles", ""))


def op_token(op: dict) -> str:
    param = _op_param(op)
    return f'{op["type"]}:{op["col"]}:{param}'


def ops_signature(ops) -> str:
    return "|".join(op_token(o) for o in ops) if ops else "raw"


def produced(op: dict):
    """op가 만드는 컬럼명 목록(onehot은 접두사 표시 'col_*'), filter는 None(행 영향)."""
    t, c = op["type"], op["col"]
    if t == "filter":
        return None
    if t == "drop":
        return []
    if t == "impute":
        return [c + SUFFIX["impute"]]
    if t == "scale":
        return [c + SUFFIX["minmax" if op["method"] == "minmax" else "standard"]]
    if t == "quantile":
        return [c + SUFFIX["quantile"]]
    if t == "numeric":
        return [c + SUFFIX["sqrt"]]
    if t == "kbins":
        return [c + SUFFIX["kbins"]]
    if t == "encode" and op["method"] == "ordinal":
        return [c + SUFFIX["ordinal"]]
    return [c + "_*"]


def relevant_sig(ops, cols) -> str:
    """학습 키용 서명: 사용 컬럼을 만든 op + 모든 filter op 의 토큰을 정렬해 연결. 없으면 'raw'."""
    cols = set(cols)
    toks = set()
    for o in ops:
        p = produced(o)
        if p is None or any((x[:-1] and any(c.startswith(x[:-1]) for c in cols)) if x.endswith("*") else x in cols for x in p):
            toks.add(op_token(o))
    return "|".join(sorted(toks)) if toks else "raw"


def apply_ops(df: pd.DataFrame, ops) -> pd.DataFrame:
    for o in ops:
        df = apply_op(df, o)
    return df
