// 머신러닝 설정 규칙 (순수 함수, 테스트 대상)
import { relevantSig } from '../../core/ops.js';

export const CLS_METRICS = ['Accuracy', 'AUC', 'Recall', 'Prec.', 'F1', 'Kappa', 'MCC'];
export const REG_METRICS = ['MAE', 'MSE', 'RMSE', 'R2', 'RMSLE', 'MAPE'];
export const LOWER_BETTER = new Set(['MAE', 'MSE', 'RMSE', 'RMSLE', 'MAPE']);

// AIDU: 수치형(int/float) 출력 → Numeric(회귀)·kfold, 문자형 → Categorical(분류)·stratifiedkfold
export function mlDefaults(dtype) {
  const numeric = dtype !== 'object';
  return { dtype: numeric ? 'Numeric' : 'Categorical', cv: numeric ? 'kfold' : 'stratifiedkfold', sort: numeric ? 'R2' : 'Accuracy' };
}

export function buildMlCfg(ds, f) {
  return {
    sig: relevantSig(ds.ops || [], [...f.inputs, f.out]), out: f.out, dtype: f.dtype, inputs: f.inputs,
    ratio: f.ratioPct / 100, cv: f.cv, folds: Number(f.folds), imbalance: f.dtype === 'Categorical' ? f.imbalance : '없음', outlier: f.outlier, outlierPct: f.outlierPct ?? 0.01,
  };
}

export function sortRows(rows, metric) {
  const asc = LOWER_BETTER.has(metric);
  return rows.slice().sort((a, b) => (asc ? a.metrics[metric] - b.metrics[metric] : b.metrics[metric] - a.metrics[metric]));
}

export function hasMissing(ds, cols) {
  return cols.some(c => ds.data[c].some(v => v === null || v === undefined || Number.isNaN(v)));
}

// 저장된 lr 모델로 예측 (one-hot: coef["col_값"], 수치형: coef[col])
export function predictLinear(row, values, task) {
  let z = row.intercept;
  for (const [k, v] of Object.entries(values)) {
    if (row.cat && row.cat[k]) z += row.coef[`${k}_${v}`] ?? 0;
    else z += (row.coef[k] ?? 0) * Number(v);
  }
  if (task === 'classification') {
    const p = 1 / (1 + Math.exp(-z));
    return { label: p >= 0.5 ? row.classes[1] : row.classes[0], proba: p };
  }
  return { value: z };
}

// AIDU: ML 모델을 1개만 고르면 [모델 Parameter 설정]에 그 모델 전용 파라미터가 나온다 (이패스 교재 화면 기준)
// t: 'dd' 드롭다운, 'sl' 슬라이더. v = 기본값(사전계산 결과는 모두 기본값으로 학습)
const TREE_CLS = [{ k: 'max_depth', t: 'sl', min: 0, max: 10, v: 0 }, { k: 'min_impurity_decrease', t: 'dd', opts: ['0.0', '0.0001', '0.0002', '0.0003', '0.0004', '0.0005'], v: '0.0' }];
const COMMON = {
  knn: [{ k: 'n_neighbors', t: 'sl', min: 1, max: 51, v: 5 }, { k: 'weights', t: 'dd', opts: ['uniform', 'distance'], v: 'uniform' }],
  rf: [{ k: 'n_estimators', t: 'sl', min: 0, max: 1000, v: 100 }, { k: 'max_features', t: 'dd', opts: ['sqrt', 'log2'], v: 'sqrt' }],
  lightgbm: [{ k: 'max_depth', t: 'sl', min: -1, max: 99, v: -1 }, { k: 'num_leaves', t: 'sl', min: 0, max: 127, v: 31 }, { k: 'min_data_in_leaf', t: 'sl', min: 0, max: 1000, v: 20 }],
};
export const ML_PARAMS = {
  Categorical: {
    lr: [{ k: 'penalty', t: 'dd', opts: ['l2', 'l1'], v: 'l2' }, { k: 'C', t: 'sl', min: 0, max: 10, step: 0.1, dec: 1, v: 1 }],
    ...COMMON,
    dt: [...TREE_CLS, { k: 'criterion', t: 'dd', opts: ['gini', 'entropy'], v: 'gini' }],
  },
  Numeric: {
    lr: [{ k: 'fit_intercept', t: 'dd', opts: ['true', 'false'], v: 'true' }, { k: 'normalize', t: 'dd', opts: ['false', 'true'], v: 'false' }],
    ...COMMON,
    dt: [...TREE_CLS, { k: 'criterion', t: 'dd', opts: ['squared_error', 'absolute_error'], v: 'squared_error' }],
  },
};
export const paramDefaults = (dtype, id) => Object.fromEntries((ML_PARAMS[dtype]?.[id] || []).map(d => [d.k, d.v]));
export const isDefaultParams = (dtype, id, p) => Object.entries(paramDefaults(dtype, id)).every(([k, v]) => String(p?.[k] ?? v) === String(v));
// AI 모델 활용 > 모델 정보 > Training (AIDU 화면: Logistic Regression은 C, penalty, solver, max_iter, random_state)
export function trainingParams(dtype, id, p) {
  const base = { ...paramDefaults(dtype, id), ...(p || {}) };
  if (dtype === 'Categorical' && id === 'lr') return [['C', base.C], ['penalty', base.penalty], ['solver', 'liblinear'], ['max_iter', 1000], ['random_state', 123]];
  if (id === 'lr') return Object.entries(base); // Linear Regression은 random_state 없음
  return [...Object.entries(base), ['random_state', 123]];
}
