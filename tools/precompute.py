"""ML/DL 학습 결과 사전계산 → rounds/roundN/{ml,dl}.json, tests/fixtures/keys.json

키 규칙은 assets/js/core/keys.js 와 바이트 단위 동일해야 한다.
ML 결과 표 형식은 AIDU(PyCaret compare_models), DL 텍스트는 AIDU(Ludwig) 형식을 흉내 낸다.
수치는 이 시뮬레이터 안에서만 일관(설계 6.4.1).
"""
import copy
import json
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score, matthews_corrcoef,
                             mean_absolute_error, mean_absolute_percentage_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score, confusion_matrix,
                             roc_curve, precision_recall_curve, average_precision_score)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from lightgbm import LGBMClassifier, LGBMRegressor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pyops  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
SEED = 123
TT = {"lr": 0.12, "knn": 0.08, "dt": 0.06, "rf": 0.85, "lightgbm": 0.42}


# ---------------- keys ----------------
def _dumps(o):
    return json.dumps(o, separators=(",", ":"), ensure_ascii=False)


def ml_key(c):
    return _dumps(["ml", c["sig"], c["out"], c["dtype"], sorted(c["inputs"]), f'{float(c["ratio"]):.2f}',
                   c["cv"], int(c["folds"]), c["imbalance"], outlier_tok(c)])


def dl_key(c):
    o = c["outCfg"]
    enc = sorted([[k, v] for k, v in c["encoders"].items() if k in c["inputs"]], key=lambda kv: kv[0])
    return _dumps(["dl", c["sig"], c["out"], c["outType"], sorted(c["inputs"]),
                   [o["activation"], int(o["fcLayers"]), int(o["fcSize"]), f'{float(o["dropout"]):.2f}'], enc,
                   int(c["epochs"]), int(c["batch"]), int(c["earlyStop"]), c["optimizer"], f'{float(c["lr"]):.4f}'])


# ---------------- data ----------------
def load_round(n):
    df = pd.read_csv(ROOT / "rounds" / f"round{n}" / "data.csv")
    train = json.loads((ROOT / "rounds" / f"round{n}" / "train.json").read_text(encoding="utf-8"))
    return df, train


def split_xy(df, cfg):
    X = df[cfg["inputs"]].copy()
    y = df[cfg["out"]].copy()
    if X.isna().any().any():
        return None  # 결측 포함 입력 → AIDU식 오류(결과 없음)
    return X, y


def preproc(X, scale=False):
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ("num", StandardScaler() if scale else "passthrough", num),
    ]), cat, num


def remove_outliers(X, y, pct):
    """AIDU '이상치 제외': 여러 입력 열을 함께 보고(IsolationForest) 비율 pct 만큼의 행을 학습 데이터에서 뺀다."""
    from sklearn.ensemble import IsolationForest
    pre, _, _ = preproc(X)
    Xt = pre.fit_transform(X)
    keep = IsolationForest(contamination=float(pct), random_state=SEED).fit(Xt).predict(Xt) == 1
    return X[keep], y[keep]


def outlier_tok(c):
    return "포함" if c["outlier"] == "포함" else f'제외@{float(c.get("outlierPct", 0.01)):.2f}'


def resample(X, y, how):
    if how == "없음":
        return X, y
    from imblearn.over_sampling import RandomOverSampler, SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    pre, cat, num = preproc(X)
    Xt = pd.DataFrame(pre.fit_transform(X))
    s = {"RandomUnderSampler": RandomUnderSampler, "RandomOverSampler": RandomOverSampler, "SMOTE": SMOTE}[how](random_state=SEED)
    Xr, yr = s.fit_resample(Xt, y)
    return Xr, yr


# ---------------- ML ----------------
def ml_models(task):
    if task == "classification":
        return [("lr", "Logistic Regression", LogisticRegression(max_iter=2000)),
                ("knn", "K Nearest Neighbor", KNeighborsClassifier()),
                ("dt", "Decision Tree", DecisionTreeClassifier(random_state=SEED)),
                ("rf", "Random Forest", RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)),
                ("lightgbm", "Light Gradient Boosting Machine", LGBMClassifier(random_state=SEED, verbose=-1))]
    return [("lr", "Linear Regression", LinearRegression()),
            ("knn", "K Neighbors Regressor", KNeighborsRegressor()),
            ("dt", "Decision Tree Regressor", DecisionTreeRegressor(random_state=SEED)),
            ("rf", "Random Forest Regressor", RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)),
            ("lightgbm", "Light Gradient Boosting Machine", LGBMRegressor(random_state=SEED, verbose=-1))]


def cls_metrics(y, pred, proba):
    try:
        auc = roc_auc_score(y, proba[:, 1]) if proba.shape[1] == 2 else roc_auc_score(y, proba, multi_class="ovr")
    except ValueError:
        auc = 0.0
    return {"Accuracy": accuracy_score(y, pred), "AUC": auc,
            "Recall": recall_score(y, pred, average="macro", zero_division=0),
            "Prec.": precision_score(y, pred, average="weighted", zero_division=0),
            "F1": f1_score(y, pred, average="weighted", zero_division=0),
            "Kappa": cohen_kappa_score(y, pred), "MCC": matthews_corrcoef(y, pred)}


def reg_metrics(y, pred):
    rmsle = float(np.sqrt(np.mean((np.log1p(np.clip(pred, 0, None)) - np.log1p(np.clip(y, 0, None))) ** 2)))
    mse = mean_squared_error(y, pred)
    return {"MAE": mean_absolute_error(y, pred), "MSE": mse, "RMSE": float(np.sqrt(mse)),
            "R2": r2_score(y, pred), "RMSLE": rmsle, "MAPE": mean_absolute_percentage_error(y, pred)}


def run_ml(df, cfg):
    xy = split_xy(df, cfg)
    if xy is None:
        return None
    X, y = xy
    task = "classification" if cfg["dtype"] == "Categorical" else "regression"
    if task == "regression" and not pd.api.types.is_numeric_dtype(y):
        return None  # 문자형 타깃을 Numeric으로 학습 → AIDU 오류(결과 없음)
    strat = y if task == "classification" else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=float(cfg["ratio"]), random_state=SEED, stratify=strat)
    if cfg["outlier"] == "제외":
        Xtr, ytr = remove_outliers(Xtr, ytr, cfg.get("outlierPct", 0.01))
    if cfg["cv"] == "stratifiedkfold" and task == "classification":
        folds = StratifiedKFold(n_splits=int(cfg["folds"]), shuffle=True, random_state=SEED)
    else:
        folds = KFold(n_splits=int(cfg["folds"]), shuffle=True, random_state=SEED)
    rows = []
    for idx, name, model in ml_models(task):
        scores = []
        for tr, va in folds.split(Xtr, ytr if task == "classification" else None):
            Xa, ya = Xtr.iloc[tr], ytr.iloc[tr]
            Xv, yv = Xtr.iloc[va], ytr.iloc[va]
            pre, _, _ = preproc(Xa, scale=False)
            if task == "classification" and cfg["imbalance"] != "없음":
                Xa_t = pre.fit_transform(Xa)
                from imblearn.over_sampling import RandomOverSampler, SMOTE
                from imblearn.under_sampling import RandomUnderSampler
                smp = {"RandomUnderSampler": RandomUnderSampler, "RandomOverSampler": RandomOverSampler,
                       "SMOTE": SMOTE}[cfg["imbalance"]](random_state=SEED)
                Xa_t, ya = smp.fit_resample(Xa_t, ya)
                m = copy.deepcopy(model).fit(Xa_t, ya)
                Xv_t = pre.transform(Xv)
                pred, proba = m.predict(Xv_t), m.predict_proba(Xv_t)
            else:
                p = Pipeline([("pre", pre), ("m", copy.deepcopy(model))]).fit(Xa, ya)
                pred = p.predict(Xv)
                proba = p.predict_proba(Xv) if task == "classification" else None
            scores.append(cls_metrics(yv, pred, proba) if task == "classification" else reg_metrics(yv, pred))
        met = {k: round(float(np.mean([s[k] for s in scores])), 4) for k in scores[0]}
        row = {"index": idx, "model": name, "metrics": met, "tt": TT[idx],
               # 모델 1개만 학습할 때 AIDU가 보여주는 Fold별 표(Mean/Std 포함)
               "folds": [{k: round(float(v), 4) for k, v in s.items()} for s in scores],
               "std": {k: round(float(np.std([s[k] for s in scores])), 4) for k in scores[0]}}
        if task == "classification":
            row["holdout"] = holdout_eval(model, Xtr, ytr, Xte, yte, cfg)
        if idx == "lr":
            pre, cat, num = preproc(Xtr)
            p = Pipeline([("pre", pre), ("m", copy.deepcopy(model))]).fit(Xtr, ytr)
            names = list(p.named_steps["pre"].get_feature_names_out())
            coef = np.atleast_2d(p.named_steps["m"].coef_)[0]
            row["coef"] = {n.split("__", 1)[1]: float(v) for n, v in zip(names, coef)}
            row["intercept"] = float(np.atleast_1d(p.named_steps["m"].intercept_)[0])
            row["cat"] = {c: sorted(Xtr[c].unique().tolist()) for c in cat}
            if task == "classification":
                row["classes"] = [int(c) if isinstance(c, (np.integer,)) else c for c in p.named_steps["m"].classes_]
        rows.append(row)
    return {"type": task, "rows": rows}


def _thin(a, b, n=60):
    """곡선 점을 n개 남짓으로 줄인다(처음·끝 유지)."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) > n:
        ix = np.unique(np.linspace(0, len(a) - 1, n).round().astype(int))
        a, b = a[ix], b[ix]
    return [round(float(v), 4) for v in a], [round(float(v), 4) for v in b]


def holdout_eval(model, Xtr, ytr, Xte, yte, cfg):
    """학습 데이터 전체로 학습 → 검증(hold-out) 데이터로 혼동행렬·Classification Report·ROC·PR 곡선."""
    pre, _, _ = preproc(Xtr, scale=False)
    A = pre.fit_transform(Xtr); ya = ytr
    if cfg["imbalance"] != "없음":
        from imblearn.over_sampling import RandomOverSampler, SMOTE
        from imblearn.under_sampling import RandomUnderSampler
        smp = {"RandomUnderSampler": RandomUnderSampler, "RandomOverSampler": RandomOverSampler,
               "SMOTE": SMOTE}[cfg["imbalance"]](random_state=SEED)
        A, ya = smp.fit_resample(A, ya)
    m = copy.deepcopy(model).fit(A, ya)
    T = pre.transform(Xte)
    pred, proba = m.predict(T), m.predict_proba(T)
    classes = list(m.classes_)
    lab = [str(c.item() if hasattr(c, "item") else c) for c in classes]
    cm = confusion_matrix(yte, pred, labels=classes).tolist()
    rep = {}
    for i, c in enumerate(classes):
        tp = cm[i][i]; fn = sum(cm[i]) - tp; fp = sum(r[i] for r in cm) - tp
        pr_ = tp / (tp + fp) if tp + fp else 0.0; rc_ = tp / (tp + fn) if tp + fn else 0.0
        rep[lab[i]] = {"precision": round(pr_, 4), "recall": round(rc_, 4),
                       "f1-score": round(2 * pr_ * rc_ / (pr_ + rc_), 4) if pr_ + rc_ else 0.0}
    roc, prc = {}, {}
    for i, c in enumerate(classes):
        if len(classes) == 2 and i == 0:
            continue  # 이진 분류는 양성(두 번째) 클래스 기준 곡선 1개
        yb = (np.asarray(yte) == c).astype(int)
        f, t, _ = roc_curve(yb, proba[:, i]); fx, tx = _thin(f, t)
        roc[lab[i]] = {"fpr": fx, "tpr": tx, "auc": round(float(roc_auc_score(yb, proba[:, i])), 4)}
        pr, rc, _ = precision_recall_curve(yb, proba[:, i]); rx, px = _thin(rc, pr)
        prc[lab[i]] = {"recall": rx, "precision": px, "ap": round(float(average_precision_score(yb, proba[:, i])), 4)}
    return {"labels": lab, "cm": cm, "report": rep, "roc": roc, "pr": prc}


# ---------------- DL ----------------
def run_dl(df, cfg, sims=()):
    xy = split_xy(df, cfg)
    if xy is None:
        return None
    X, y = xy
    task = "classification" if cfg["outType"] == "Category" else "regression"
    if task == "regression" and not pd.api.types.is_numeric_dtype(y):
        return None
    seed = SEED + sum(1 for v in cfg["encoders"].values() if v in ("dense",)) + int(round(float(cfg["outCfg"]["dropout"]) * 100))
    strat = y if task == "classification" else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=strat)
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.125, random_state=SEED,
                                          stratify=ytr if task == "classification" else None)
    pre, cat, num = preproc(Xtr, scale=True)
    A, V, T = pre.fit_transform(Xtr), pre.transform(Xva), pre.transform(Xte)
    o = cfg["outCfg"]
    hidden = tuple([int(o["fcSize"])] * int(o["fcLayers"])) or (8,)
    kw = dict(hidden_layer_sizes=hidden, learning_rate_init=float(cfg["lr"]), batch_size=int(cfg["batch"]),
              random_state=seed, solver="adam" if cfg["optimizer"] == "adam" else "sgd")
    m = MLPClassifier(**kw) if task == "classification" else MLPRegressor(**kw)
    classes = np.unique(y)
    if cfg.get("net"):  # C 타입 회차: 드롭아웃을 실제로 적용하는 작은 신경망(tools/nn.py)
        from nn import Net
        m = Net(hidden, float(cfg["lr"]), int(cfg["batch"]), float(o["dropout"]), task == "classification", SEED)
    curves = {k: {"train": [], "validation": [], "test": []} for k in (["loss", "accuracy"] if task == "classification" else ["loss", "r2"])}
    best, bad = np.inf, 0
    for ep in range(int(cfg["epochs"])):
        if task == "classification":
            m.partial_fit(A, ytr, classes=classes)
        else:
            m.partial_fit(A, ytr)
        for part, Xp, yp in (("train", A, ytr), ("validation", V, yva), ("test", T, yte)):
            if task == "classification":
                pr = m.predict_proba(Xp)
                loss = float(-np.mean(np.log(np.clip(pr[np.arange(len(yp)), np.searchsorted(classes, yp)], 1e-9, 1))))
                curves["loss"][part].append(round(loss, 5))
                curves["accuracy"][part].append(round(float(accuracy_score(yp, m.predict(Xp))), 5))
            else:
                pred = m.predict(Xp)
                curves["loss"][part].append(round(float(mean_squared_error(yp, pred)), 5))
                curves["r2"][part].append(round(float(r2_score(yp, pred)), 5))
        vl = curves["loss"]["validation"][-1]
        if vl < best - 1e-6:
            best, bad = vl, 0
        else:
            bad += 1
            if bad >= int(cfg["earlyStop"]):
                break
    pred = m.predict(T)
    target = cfg["out"]
    # 변수 영향도(AIDU '변수 영향도 확인'): 출력 변수별로 입력 컬럼 하나를 섞었을 때 예측이 얼마나 흔들리는지.
    # 분류는 클래스 k마다(<out>_k) 실제값이 k인 행에서 k 확률의 평균 변화량, 회귀는 예측값 변화량 / 타깃 표준편차.
    rng = np.random.default_rng(SEED)
    T0 = pre.transform(Xte)
    base_p = m.predict_proba(T0) if task == "classification" else m.predict(T0)
    perm = {}
    for c in cfg["inputs"]:
        ds = []
        for _ in range(3):
            Xp = Xte.copy()
            Xp[c] = rng.permutation(Xp[c].to_numpy())
            Tp = pre.transform(Xp)
            ds.append(np.abs((m.predict_proba(Tp) if task == "classification" else m.predict(Tp)) - base_p))
        perm[c] = np.mean(ds, axis=0)
    imp = {}
    if task == "classification":
        yv = np.asarray(yte)
        for k, cl in enumerate(classes):
            rows = yv == cl
            name = f"{target}_{cl.item() if hasattr(cl, 'item') else cl}"
            imp[name] = sorted([[c, round(float(perm[c][rows, k].mean()) if rows.any() else 0.0, 4)] for c in cfg["inputs"]], key=lambda kv: -kv[1])
    else:
        sd = float(np.std(np.asarray(y, dtype=float))) or 1.0
        imp[target] = sorted([[c, round(float(perm[c].mean()) / sd, 4)] for c in cfg["inputs"]], key=lambda kv: -kv[1])
    res = {"type": task, "curves": curves, "importance": imp, "epochs_run": len(curves["loss"]["train"])}
    res["sims"] = []
    for sv in sims:
        row = pd.DataFrame([{c: sv[c] for c in cfg["inputs"]}])
        for c in cfg["inputs"]:
            row[c] = row[c].astype(X[c].dtype)
        Z = pre.transform(row)
        if task == "classification":
            pr = m.predict_proba(Z)[0]
            k = int(np.argmax(pr))
            lab = classes[k]
            res["sims"].append({"inputs": {c: sv[c] for c in cfg["inputs"]}, "pred": lab.item() if hasattr(lab, "item") else lab, "proba": round(float(pr[k]), 4),
                                "probs": {str(cl.item() if hasattr(cl, "item") else cl): round(float(v), 6) for cl, v in zip(classes, pr)}})
        else:
            res["sims"].append({"inputs": {c: sv[c] for c in cfg["inputs"]}, "pred": round(float(m.predict(Z)[0]), 4)})
    if task == "classification":
        pr = m.predict_proba(T)
        loss = curves["loss"]["test"][-1]
        acc = float(accuracy_score(yte, pred))
        labels = [str(c) for c in classes]
        cm = confusion_matrix(yte, pred, labels=classes).tolist()
        overall = {
            "avg_f1_score_macro": f1_score(yte, pred, average="macro", zero_division=0),
            "avg_f1_score_micro": f1_score(yte, pred, average="micro", zero_division=0),
            "avg_f1_score_weighted": f1_score(yte, pred, average="weighted", zero_division=0),
            "avg_precision_macro": precision_score(yte, pred, average="macro", zero_division=0),
            "avg_precision_micro": precision_score(yte, pred, average="micro", zero_division=0),
            "avg_precision_weighted": precision_score(yte, pred, average="weighted", zero_division=0),
            "avg_recall_macro": recall_score(yte, pred, average="macro", zero_division=0),
            "avg_recall_micro": recall_score(yte, pred, average="micro", zero_division=0),
            "avg_recall_weighted": recall_score(yte, pred, average="weighted", zero_division=0),
            "kappa_score": cohen_kappa_score(yte, pred),
            "token_accuracy": acc,
        }
        per = {"<UNK>": {"accuracy": 1.0, "f1_score": 0.0, "precision": 0.0, "recall": 0.0, "support": 0}}
        for i, c in enumerate(classes):
            tp = cm[i][i]; fn = sum(cm[i]) - tp; fp = sum(r[i] for r in cm) - tp; tn = len(yte) - tp - fn - fp
            prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
            per[str(c)] = {"accuracy": (tp + tn) / len(yte), "f1_score": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                           "false_negatives": fn, "false_positives": fp, "precision": prec, "recall": rec,
                           "specificity": tn / (tn + fp) if tn + fp else 0.0, "true_negatives": tn, "true_positives": tp}
        text = (f"===== {target} =====\naccuracy: {acc}\nhits_at_k: 1.0\nloss: {loss}\n"
                f"overall_stats: {json.dumps(overall, indent=1)}\nper_class_stats: {json.dumps(per, indent=1, ensure_ascii=False)}\n\n"
                f"===== combined =====\nloss: {loss}\n")
        res.update({"metrics": {"accuracy": round(acc, 4), "loss": loss}, "confusion": cm, "labels": labels, "text": text})
    else:
        mae = float(mean_absolute_error(yte, pred)); mse = float(mean_squared_error(yte, pred))
        r2 = float(r2_score(yte, pred)); mape = float(mean_absolute_percentage_error(yte, pred))
        if cfg.get("znorm"):  # 회차 15: 오차를 표준화한 타깃 단위로 보여 준다
            _s = float(ytr.std()); mae /= _s; mse /= _s * _s
            curves["loss"] = {p: [round(v / _s / _s, 6) for v in q] for p, q in curves["loss"].items()}
        text = (f"===== {target} =====\nloss: {mse}\nmean_absolute_error: {mae}\nmean_absolute_percentage_error: {mape}\n"
                f"mean_squared_error: {mse}\nr2: {r2}\nroot_mean_squared_error: {float(np.sqrt(mse))}\n\n"
                f"===== combined =====\nloss: {mse}\n")
        res.update({"metrics": {"r2": round(r2, 4), "mean_absolute_error": round(mae, 4), "loss": round(mse, 4)}, "text": text})
    return res


# ---------------- variants ----------------
def ml_variants(base, task):
    out = [base]
    def v(**kw):
        c = dict(base); c.update(kw); out.append(c)
    v(ratio=0.7, folds=10)
    v(outlier="제외")
    if task == "classification":
        v(dtype="Numeric", cv="kfold")
        v(dtype="Numeric", cv="kfold", ratio=0.7, folds=10)
        v(cv="kfold")
        for im in ("RandomUnderSampler", "RandomOverSampler", "SMOTE"):
            v(imbalance=im)
    return out


def dl_variants(base, task):
    out = [base]
    def v(**kw):
        c = copy.deepcopy(base)
        for k, val in kw.items():
            if k == "outCfg":
                c["outCfg"].update(val)
            else:
                c[k] = val
        out.append(c)
    cat_dense = {k: ("dense" if val == "sparse" else val) for k, val in base["encoders"].items()}
    v(encoders=cat_dense)
    v(epochs=10)
    v(batch=128 if base["batch"] != 128 else 256)
    v(outCfg={"fcLayers": 0, "fcSize": 256, "dropout": 0})
    v(outCfg={"dropout": 0})
    if task == "classification":
        v(outType="Numerical", outCfg={"activation": "linear"})
    return out


def knn_table(proc, cfg, ks):
    from sklearn.neighbors import KNeighborsClassifier
    X, y = split_xy(proc, cfg)
    a, _, ya, _ = train_test_split(X, y, train_size=float(cfg["ratio"]), random_state=SEED, stratify=y)
    out = {}
    for k in ks:
        s = []
        for tr, va in StratifiedKFold(int(cfg["folds"]), shuffle=True, random_state=SEED).split(a, ya):
            q = KNeighborsClassifier(k).fit(a.iloc[tr], ya.iloc[tr])
            s.append(cls_metrics(ya.iloc[va], q.predict(a.iloc[va]), q.predict_proba(a.iloc[va])))
        out[k] = {"type": "classification", "rows": [{"index": "knn", "model": "K Nearest Neighbor", "tt": TT["knn"],
                  "metrics": {z: round(float(np.mean([i[z] for i in s])), 4) for z in s[0]},
                  "std": {z: round(float(np.std([i[z] for i in s])), 4) for z in s[0]},
                  "folds": [{z: round(float(v), 4) for z, v in i.items()} for i in s]}]}
    return out


def build(n):
    df, train = load_round(n)
    proc = pyops.apply_ops(df, train["process_ops"])
    ml_out, dl_out, keys = {}, {}, []
    extra_ml = train.get("ml_extra", [])
    extra_dl = train.get("dl_extra", [])
    if train.get("ml"):
        task = "classification" if train["ml"]["dtype"] == "Categorical" else "regression"
        cfgs = ml_variants(train["ml"], task) + [dict(train["ml"], **e) for e in extra_ml]
        for cfg in cfgs:
            cfg = dict(cfg, sig=pyops.relevant_sig(train["process_ops"], cfg["inputs"] + [cfg["out"]]))
            k = ml_key(cfg)
            if k in ml_out:
                continue
            r = run_ml(proc, cfg)
            if r:
                ml_out[k] = r
                keys.append({"kind": "ml", "cfg": cfg, "key": k})
    if train.get("dl"):
        task = "classification" if train["dl"]["outType"] == "Category" else "regression"
        cfgs = dl_variants(train["dl"], task)
        for e in extra_dl:
            c = copy.deepcopy(train["dl"])
            for kk, vv in e.items():
                if kk == "outCfg":
                    c["outCfg"].update(vv)
                else:
                    c[kk] = vv
            cfgs.append(c)
        for cfg in cfgs:
            cfg = dict(cfg, sig=pyops.relevant_sig(train["process_ops"], cfg["inputs"] + [cfg["out"]]))
            k = dl_key(cfg)
            if k in dl_out:
                continue
            r = run_dl(proc, cfg, train.get("sims", []))
            if r:
                dl_out[k] = r
                keys.append({"kind": "dl", "cfg": cfg, "key": k})
    if train.get("knn"):  # 이웃 수를 바꾼 K Nearest Neighbor 결과
        base = dict(train["ml"], sig=pyops.relevant_sig(train["process_ops"], train["ml"]["inputs"] + [train["ml"]["out"]]))
        tbl = {k: dict(v, key=ml_key(base)) for k, v in knn_table(proc, train["ml"], train["knn"]).items()}  # key: 이 설정일 때만 화면에 보여 준다
        (ROOT / "rounds" / f"round{n}" / "knn.json").write_text(_dumps(tbl), encoding="utf-8")
    d = ROOT / "rounds" / f"round{n}"
    (d / "ml.json").write_text(_dumps(ml_out), encoding="utf-8")
    (d / "dl.json").write_text(_dumps(dl_out), encoding="utf-8")
    (ROOT / "tests" / "fixtures" / f"keys_r{n}.json").write_text(json.dumps(keys, ensure_ascii=False), encoding="utf-8")
    return keys


def main(only=None):
    rounds = json.loads((ROOT / "rounds" / "index.json").read_text(encoding="utf-8"))
    for r in rounds:
        n = r["r"]
        if only and n not in only:
            continue
        keys = build(n)
        print("round", n, "done", len(keys), "keys")


if __name__ == "__main__":
    main({int(a) for a in sys.argv[1:]} or None)
